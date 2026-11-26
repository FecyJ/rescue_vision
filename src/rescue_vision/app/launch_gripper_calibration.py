"""Prepare a match-local gripper envelope from confirmed stationary near frames."""
from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor

from rescue_vision.app.near_gripper import near_cargo_presence_targets, usable_half_clamped_targets
from rescue_vision.calibration.near_gripper_envelope import extract_gripper_envelope, median_near_image
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.perception.near_camera import NearCameraDetector, NearCameraObservation


class LaunchGripperCalibration:
    FRAME_COUNT = 3
    # Allow three 400 ms capture periods, up to 600 ms delivery and processing
    # headroom. The normal Jetson near stream is 20 FPS; the deadline only
    # bounds an early start request, never the standby period.
    START_WAIT_NS = 2_000_000_000

    def __init__(self, detector: NearCameraDetector, *, closed_after_ns: int, max_frame_age_ns: int) -> None:
        self._detector = detector
        self._closed_after_ns = closed_after_ns
        self._max_frame_age_ns = max_frame_age_ns
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="match-gripper-envelope")
        self._frames: list[CameraFrame] = []
        self._future: Future[tuple[NearCameraDetector, float, int]] | None = None
        self._stationary_since_ns: int | None = None
        self._stationary_confirmed = False
        self._batch_stationary_since_ns: int | None = None
        self._batch_last_capture_ns: int | None = None
        self._last_capture_ns: int | None = None
        self._prepared_ns: int | None = None
        self.finished = False
        self.reason = "waiting_for_gripper_travel"

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def poll(
        self, now_ns: int, *, stationary_since_ns: int | None, telemetry_ns: int,
        frame: CameraFrame | None, observation: NearCameraObservation | None,
    ) -> NearCameraDetector | None:
        self._last_capture_ns = None if frame is None else frame.timestamp_ns
        self._stationary_confirmed = stationary_since_ns is not None
        if stationary_since_ns is None:
            self._frames.clear()
            if not self.finished:
                self.reason = "waiting_for_stationary_feedback"
            return None
        if stationary_since_ns != self._stationary_since_ns:
            self._stationary_since_ns = stationary_since_ns
            self._frames.clear()
            self._prepared_ns = None
            self.finished = False

        floor_ns = max(stationary_since_ns, self._closed_after_ns)
        if self._future is not None:
            if not self._future.done():
                self.reason = "processing_median_and_inner_edges"
                return None
            future, self._future = self._future, None
            if self._batch_stationary_since_ns == stationary_since_ns:
                self.finished = True
                try:
                    detector, hue, self._prepared_ns = future.result()
                except Exception as error:
                    self.reason = f"calibration_rejected:{error}"
                    return None
                assert self._batch_last_capture_ns is not None
                if now_ns - self._batch_last_capture_ns > self._max_frame_age_ns:
                    self.reason = "calibration_rejected:latest_batch_frame_expired"
                    return None
                if (observation is not None
                        and max(floor_ns, now_ns - self._max_frame_age_ns)
                        <= observation.captured_timestamp_ns <= telemetry_ns):
                    cargo = near_cargo_presence_targets(observation) + usable_half_clamped_targets(observation)
                    if cargo:
                        classes = sorted({target.appearance_class.value for target in cargo})
                        self.reason = f"calibration_rejected:occupied_gripper={','.join(classes)}"
                        return None
                self.reason = f"inner_edges_updated:purple_hue={hue:.1f}"
                return detector

        if self.finished:
            return None
        if now_ns < self._closed_after_ns:
            self.reason = "waiting_for_gripper_travel"
        elif frame is None:
            self.reason = "waiting_for_near_frame"
        elif frame.timestamp_ns < floor_ns or now_ns - frame.timestamp_ns > self._max_frame_age_ns:
            self.reason = "waiting_for_fresh_closed_frame"
        elif frame.timestamp_ns > min(now_ns, telemetry_ns):
            self.reason = "waiting_for_telemetry_after_capture"
        else:
            self.reason = "collecting_distinct_closed_frames"
            if self._frames:
                last = self._frames[-1]
                if frame.sequence == last.sequence or frame.timestamp_ns <= last.timestamp_ns:
                    return None
                if frame.timestamp_ns - last.timestamp_ns > self._max_frame_age_ns:
                    self._frames.clear()
            self._frames.append(frame)
            if len(self._frames) == self.FRAME_COUNT:
                self._batch_stationary_since_ns = stationary_since_ns
                self._batch_last_capture_ns = frame.timestamp_ns
                frames, self._frames = self._frames, []
                try:
                    self._future = self._executor.submit(self._prepare, frames)
                except RuntimeError as error:
                    self.finished = True
                    self.reason = f"calibration_worker_unavailable:{error}"
                else:
                    self.reason = "processing_median_and_inner_edges"
        return None

    def _prepare(self, frames: list[CameraFrame]) -> tuple[NearCameraDetector, float, int]:
        config = self._detector.config
        median = median_near_image([frame.image_bgr for frame in frames], config.image_size)
        envelope = extract_gripper_envelope(median, config)
        hue = envelope.purple_hue
        start_zone = config.start_zone_hsv_range
        if not start_zone.lower[0] <= hue <= start_zone.upper[0]:
            raise ValueError(f"紫色色相 {hue:g} 超出出发区色相范围")
        detector = self._detector.with_gripper_envelope(*envelope.normalized_edges(config.image_size))
        return detector, hue, time.monotonic_ns()

    def diagnostic(self, now_ns: int, deadline_ns: int | None) -> str:
        capture_ns = self._batch_last_capture_ns if self._future or self.finished else self._last_capture_ns
        count = self.FRAME_COUNT if self._future or self.finished else len(self._frames)
        stationary_since_ns = self._stationary_since_ns if self._stationary_confirmed else None
        return (
            f"reason={self.reason!r} frames={count}/{self.FRAME_COUNT} capture_ns={capture_ns} "
            f"capture_age_ms={None if capture_ns is None else (now_ns - capture_ns) / 1e6} "
            f"stationary_since_ns={stationary_since_ns} closed_after_ns={self._closed_after_ns} "
            f"prepared_ns={self._prepared_ns} "
            f"prepared_age_ms={None if self._prepared_ns is None else (now_ns - self._prepared_ns) / 1e6} "
            f"deadline_ns={deadline_ns}"
        )
