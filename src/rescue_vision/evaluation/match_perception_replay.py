"""Timed image replay through the formal match perception workers."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from math import isfinite
from pathlib import Path
from time import monotonic_ns, sleep
from typing import Any

import cv2
import numpy as np

from rescue_vision.app.cluster_breakup import CameraPerceptionPump
from rescue_vision.app.manual_capture import build_camera_pipeline
from rescue_vision.camera.frame import CameraFrame, FrameSource
from rescue_vision.config.near_camera_detection import (
    load_near_camera_detector_config,
    load_near_camera_empty_reference,
)
from rescue_vision.config.runtime import AppConfig
from rescue_vision.data.near_camera_capture import NearCameraCapture
from rescue_vision.evaluation.match_perception_profile import MatchPerceptionProfiler
from rescue_vision.perception.near_camera import NearCameraDetector
from rescue_vision.perception.near_camera_worker import NearCameraWorker
from rescue_vision.perception.visualization import PerceptionFrameRenderer


class PacedImageSource:
    """Loop preloaded BGR images on a monotonic schedule, reading the latest due frame."""

    def __init__(self, images: Sequence[np.ndarray], *, fps: float, delivery_delay_ms: float = 0) -> None:
        if not images:
            raise ValueError("Replay requires at least one image")
        if not isfinite(fps) or not 0 < fps <= 1e9:
            raise ValueError(f"Invalid replay FPS {fps}")
        if not isfinite(delivery_delay_ms) or delivery_delay_ms < 0:
            raise ValueError(f"Invalid replay delivery delay {delivery_delay_ms} ms")
        self._images = tuple(images)
        self._period_ns = round(1e9 / fps)
        self._delivery_delay_ns = round(delivery_delay_ms * 1e6)
        self._origin_ns: int | None = None
        self._next_sequence = 0

    @classmethod
    def from_files(cls, paths: Sequence[Path], *, image_size: tuple[int, int], fps: float,
                   delivery_delay_ms: float = 0) -> PacedImageSource:
        images = []
        for path in paths:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot read replay image {path}")
            if image.shape[:2] != image_size[::-1]:
                raise ValueError(f"{path}: image size {image.shape[:2][::-1]} != configured {image_size}")
            images.append(image)
        return cls(images, fps=fps, delivery_delay_ms=delivery_delay_ms)

    @property
    def image_size(self) -> tuple[int, int]:
        height, width = self._images[0].shape[:2]
        return width, height

    def start(self) -> None:
        self._origin_ns = monotonic_ns()
        self._next_sequence = 0

    def stop(self) -> None:
        self._origin_ns = None

    def read(self, timeout: float = 1.0) -> CameraFrame:
        if self._origin_ns is None:
            raise RuntimeError("Replay source is not started")
        first_delivery_ns = self._origin_ns + self._delivery_delay_ns
        due_ns = first_delivery_ns + self._next_sequence * self._period_ns
        wait_s = (due_ns - monotonic_ns()) / 1e9
        if wait_s > timeout:
            sleep(timeout)
            raise TimeoutError("No replay frame due before read timeout")
        if wait_s > 0:
            sleep(wait_s)
        sequence = max(self._next_sequence, (monotonic_ns() - first_delivery_ns) // self._period_ns)
        self._next_sequence = sequence + 1
        return CameraFrame(
            sequence, self._origin_ns + sequence * self._period_ns,
            self._images[sequence % len(self._images)],
            {"image_coordinate_system": "raw_pixel", "timestamp_source": "replay_schedule"},
        )


def run_replay(
    config: AppConfig,
    main_source: FrameSource,
    near_source: FrameSource,
    emit: Callable[[dict[str, Any]], None],
    *,
    near_profile: Path,
    near_empty_reference: Path | None = None,
    duration_s: float,
    warmup_s: float = 1.0,
    control_period_ms: float = 5.0,
    render: bool = False,
) -> None:
    """Replay with real detectors and a polling reader at the control input boundary."""
    if not isfinite(duration_s) or duration_s <= 0:
        raise ValueError(f"Invalid replay duration {duration_s} s")
    if not isfinite(control_period_ms) or control_period_ms < 1e-6:
        raise ValueError(f"Invalid control polling period {control_period_ms} ms")
    if not isfinite(warmup_s) or warmup_s < 0:
        raise ValueError(f"Invalid warmup duration {warmup_s} s")
    pipeline = build_camera_pipeline(config, source=main_source)
    if not config.inference_enabled:
        raise ValueError("Replay requires the configured match inference backend")
    raw_camera_model = pipeline.camera_model if config.match.raw_inference_enabled else None
    profile = load_near_camera_detector_config(near_profile)
    if profile.image_size != near_source.image_size:
        raise ValueError(f"Near profile size {profile.image_size} != replay size {near_source.image_size}")

    previous_threads = cv2.getNumThreads()
    with ExitStack() as stack:
        stack.callback(cv2.setNumThreads, previous_threads)
        cv2.setNumThreads(min(previous_threads, 2))
        reference = load_near_camera_empty_reference(near_empty_reference or profile.empty_reference_path)
        capture = NearCameraCapture(near_source)
        near_worker = NearCameraWorker(capture.latest_frame, NearCameraDetector(profile, empty_reference=reference))
        renderer = PerceptionFrameRenderer(
            lambda: config.build_target_pose_detector(
                ground_projector=pipeline.ground_projector, raw_camera_model=raw_camera_model,
            ),
            raw_camera_model=raw_camera_model, render_enabled=render, report_timing=False,
        )
        end_ns: int | None = None

        def emit_frame(record: dict[str, Any]) -> None:
            if end_ns is None or record["capture_timestamp_ns"] < end_ns:
                emit(record)

        profiler = MatchPerceptionProfiler(emit_frame)
        stack.enter_context(profiler.installed(extra_source_types=(type(main_source),)))
        pump = CameraPerceptionPump(
            main_source, pipeline.prepare if raw_camera_model is None else lambda frame: frame,
            renderer, report_timing=False,
            prepare_context=lambda: pipeline.prepare_context(
                config.match.full_frame_undistort_backend if raw_camera_model is None else "opencv"
            ),
        )
        pump.start()
        stack.callback(pump.stop)
        capture.start()
        stack.callback(capture.stop)
        near_worker.start()
        stack.callback(near_worker.stop)

        profiler.started_ns = monotonic_ns() + round(warmup_s * 1e9)
        end_ns = profiler.started_ns + round(duration_s * 1e9)
        period_ns = round(control_period_ms * 1e6)
        next_poll_ns = monotonic_ns()
        previous_poll_ns = None
        main_result_seen = near_result_seen = False
        while next_poll_ns < end_ns:
            sleep(max(0.0, (next_poll_ns - monotonic_ns()) / 1e9))
            pump.check_health()
            snapshot = renderer.latest_snapshot()
            near_sample = near_worker.latest()
            now_ns = monotonic_ns()
            if now_ns >= end_ns:
                break
            near_observation = None if near_sample is None else near_sample[1]
            profiler.record_control_input(now_ns, snapshot=snapshot, near_observation=near_observation, state="replay")
            if now_ns >= profiler.started_ns:
                main_result_seen |= snapshot is not None
                near_result_seen |= near_observation is not None
                durations = {}
                if previous_poll_ns is not None:
                    durations["period"] = (now_ns - previous_poll_ns) / 1e6
                if snapshot is not None and snapshot.is_fresh(now_ns, config.processing.max_observation_age_ms):
                    durations["main_capture_age"] = (now_ns - snapshot.capture_timestamp_ns) / 1e6
                if near_observation is not None:
                    durations["near_capture_age"] = (now_ns - near_observation.captured_timestamp_ns) / 1e6
                emit({"event": "control_poll", "phase": "match", "control_timestamp_ns": now_ns,
                      "durations_ms": durations})
            previous_poll_ns = now_ns
            # Skip missed deadlines rather than polling repeatedly to catch up.
            next_poll_ns += period_ns * (1 + max(0, (now_ns - next_poll_ns) // period_ns))

        emit({"event": "replay_status", "status": {
            "main_result_seen": main_result_seen,
            "near_result_seen": near_result_seen,
            "near_capture_error": capture.worker_error,
            "near_detection_error": near_worker.worker_error,
        }})
