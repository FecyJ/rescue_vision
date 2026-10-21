from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from rescue_vision.app import match, match_observers, match_runtime
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.perception import near_camera


@pytest.mark.parametrize("enabled", [False, True])
def test_match_near_preview_cli_is_opt_in(monkeypatch, enabled):
    run = Mock()
    monkeypatch.setattr(match_runtime, "_run_hardware", run)
    argv = ["match", "--config", "configs/runtime.match.yaml"]
    if enabled:
        argv += ["--near-preview", "--near-empty-reference", "1_100.jpg"]
    monkeypatch.setattr(sys, "argv", argv)
    match.main()
    assert run.call_args.kwargs["near_preview"] is enabled
    assert run.call_args.kwargs["near_preview_profile"] == Path("configs/near_camera.white_board.yaml")
    assert run.call_args.kwargs["near_empty_reference"] == (Path("1_100.jpg") if enabled else None)
    assert not run.call_args.kwargs["local_preview"]


def wait_for(predicate):
    deadline = time.monotonic() + 2
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert predicate()


def test_near_detection_delay_keeps_control_nonblocking_and_latest_frame(monkeypatch):
    from rescue_vision.perception.near_camera_worker import NearCameraWorker
    viewers = []
    thread_ids = []
    class Viewer:
        def __init__(self, title):
            self.shown = []
            self.closed = False
            viewers.append(self)
        def show(self, image):
            thread_ids.append(threading.get_ident())
            self.shown.append(image)
            return True
        def close(self): self.closed = True
    entered = threading.Event()
    sequences = []
    class Detector:
        def detect(self, frame):
            sequences.append(frame.sequence)
            entered.set()
            time.sleep(0.4)
            return frame
    monkeypatch.setattr(match_observers, "OpenCvFrameViewer", Viewer)
    monkeypatch.setattr(near_camera, "render_near_camera_observation", lambda image, result: image.copy())
    frames = [CameraFrame(i, i*300_000_000, np.full((24,32,3),i,np.uint8)) for i in (1,2,3)]
    current = [frames[0]]
    worker = NearCameraWorker(lambda: current[0], Detector())
    preview = match_observers._LocalPreview(near_preview=True)
    worker.start()
    preview.start()
    try:
        assert entered.wait(1)
        started = time.monotonic()
        for i in range(20):
            current[0] = frames[1] if i == 0 else frames[2]
            preview.submit(frames[2])
            worker.latest()
            time.sleep(0.005)
        assert time.monotonic()-started < .3
        wait_for(lambda: worker.latest() is not None and worker.latest()[0] is frames[2])
        raw, observation = worker.latest()
        assert sequences == [1,3]
        for _ in range(5): preview.submit(frames[2], near_frame=raw, near_observation=observation)
        wait_for(lambda: viewers[1].shown)
        assert sequences == [1,3]
        assert len(set(thread_ids)) == 1 and thread_ids[0] != threading.get_ident()
        assert not raw.image_bgr.flags.writeable
    finally:
        preview.stop()
        worker.stop()
    assert all(viewer.closed for viewer in viewers)


def test_near_only_window_q_requests_stop_and_closes_viewer(monkeypatch):
    shown = []
    closed = []

    class Viewer:
        def __init__(self, title): self.title = title
        def show(self, image):
            shown.append(self.title)
            return False
        def close(self): closed.append(self.title)

    monkeypatch.setattr(match_observers, "OpenCvFrameViewer", Viewer)
    monkeypatch.setattr(near_camera, "render_near_camera_observation", lambda image, result: image.copy())
    preview = match_observers._LocalPreview(near_preview=True)
    preview.start()
    try:
        raw = CameraFrame(1, 300_000_000, np.zeros((24, 32, 3), np.uint8))
        preview.submit(None, near_frame=raw, near_observation=raw)
        wait_for(lambda: preview.user_requested_stop)
        assert shown == ["Match near detections"]
    finally:
        preview.stop()
    assert "Match near detections" in closed
