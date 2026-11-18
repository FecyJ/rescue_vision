from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from threading import get_ident

import numpy as np
import pytest

from rescue_vision.config import load_runtime_config
from rescue_vision.config.runtime import AppConfig, RuntimeGeometry
from rescue_vision.evaluation import match_perception_replay as replay
from rescue_vision.geometry.camera_model import CameraCalibration, CameraModel, CameraModelType
from rescue_vision.geometry.types import UndistortedPixel
from rescue_vision.perception.types import ModelDetection, PoseKeypoint, UndistortedBoundingBox


def test_replay_reads_latest_due_frame_without_retimestamping(monkeypatch) -> None:
    now_ns = 0

    def advance(seconds: float) -> None:
        nonlocal now_ns
        now_ns += round(seconds * 1e9)

    monkeypatch.setattr(replay, "monotonic_ns", lambda: now_ns)
    monkeypatch.setattr(replay, "sleep", advance)
    images = [np.full((4, 6, 3), value, np.uint8) for value in (0, 1)]
    source = replay.PacedImageSource(images, fps=4, delivery_delay_ms=300)
    source.start()
    with pytest.raises(TimeoutError):
        source.read(timeout=0.05)
    first = source.read()
    assert (first.sequence, first.timestamp_ns, now_ns) == (0, 0, 300_000_000)
    advance(0.82)
    latest = source.read()
    assert (latest.sequence, latest.timestamp_ns) == (3, 750_000_000)
    assert latest.image_bgr is images[1]


@pytest.mark.parametrize(("poll_ms", "fps", "delay_ms"), [(5, 4, 300), (10, 2.5, 600)])
def test_dual_replay_preserves_stage_times_and_reads_async_results_once(
    monkeypatch, poll_ms, fps, delay_ms,
) -> None:
    from rescue_vision.app import manual_capture

    def fail_hardware(*args):
        pytest.fail("Offline replay attempted to build a hardware camera")

    monkeypatch.setattr(manual_capture, "build_camera_source", fail_hardware)
    config = load_runtime_config("configs/runtime.match.yaml")
    intrinsic = np.array([[35.0, 0.0, 20.0], [0.0, 35.0, 20.0], [0.0, 0.0, 1.0]])
    camera_model = CameraModel(CameraCalibration(
        "replay-test", CameraModelType.PINHOLE, (40, 40), intrinsic, np.zeros(5), intrinsic,
    ))
    monkeypatch.setattr(AppConfig, "build_geometry", lambda self: RuntimeGeometry(camera_model, None))
    assert config.match.full_frame_undistort_backend == "vpi_cuda"
    caller_thread = get_ident()
    worker_events = []

    @contextmanager
    def prepare_scope():
        worker_events.append(("entered", get_ident()))
        try:
            yield
        finally:
            worker_events.append(("closed", get_ident()))

    monkeypatch.setattr(camera_model, "vpi_cuda", prepare_scope)

    blue = ModelDetection(3, 0.99, UndistortedBoundingBox(5, 5, 30, 30), (
        PoseKeypoint(UndistortedPixel(18, 26), 0.99), PoseKeypoint(None, 0), PoseKeypoint(None, 0),
    ))

    class Backend:
        def __init__(self) -> None:
            self.inferred = 0
            self.closed = False

        def infer(self, image):
            self.inferred += 1
            return [blue] if self.inferred % 2 else []

        def close(self) -> None:
            self.closed = True

    backend = Backend()
    monkeypatch.setattr(AppConfig, "build_inference_backend", lambda self: backend)
    main = replay.PacedImageSource([np.full((40, 40, 3), (255, 0, 0), dtype=np.uint8)],
                                   fps=fps, delivery_delay_ms=delay_ms)
    near = replay.PacedImageSource([np.full((616, 820, 3), 255, dtype=np.uint8)],
                                   fps=fps, delivery_delay_ms=delay_ms)
    rows = []
    replay.run_replay(config, main, near, rows.append, near_profile=Path("configs/near_camera.white_board.yaml"),
                      duration_s=1.55, warmup_s=0, control_period_ms=poll_ms)

    assert backend.closed
    assert [event for event, _ in worker_events] == ["entered", "closed"]
    assert worker_events[0][1] == worker_events[1][1] != caller_thread
    status = next(row["status"] for row in rows if row["event"] == "replay_status")
    assert status == {
        "main_result_seen": True, "near_result_seen": True,
        "near_capture_error": None, "near_detection_error": None,
    }
    detections = [row for row in rows if row["event"] == "main"]
    assert any(row["blue_danger_count"] == 1 for row in detections)
    assert any(row["blue_danger_count"] == 0 for row in detections)
    for row in detections:
        durations = row["durations_ms"]
        assert durations["capture_to_read_end"] >= delay_ms
        assert durations["prepare"] > 0
        assert durations["capture_to_result"] == pytest.approx(sum(durations[key] for key in (
            "capture_to_read_end", "read_to_prepare", "prepare", "prepare_to_submit",
            "queue_wait", "inference", "postprocess",
        )))
    for event in ("control_first_seen", "near_control_first_seen"):
        consumed = [row for row in rows if row["event"] == event]
        assert len(consumed) >= 2
        assert len({row["frame_sequence"] for row in consumed}) == len(consumed)
        for row in consumed:
            assert row["capture_timestamp_ns"] < row["result_timestamp_ns"] <= row["control_timestamp_ns"]
            assert row["durations_ms"]["capture_age"] >= delay_ms
