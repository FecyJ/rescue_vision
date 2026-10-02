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

        def close(self):
            self.closed = True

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
    preview = match_observers._LocalPreview(near_detector=Detector())
    frames = [CameraFrame(i, i * 300_000_000, np.full((24, 32, 3), i, np.uint8)) for i in (1, 2, 3)]
    preview.start()
    try:
        preview.submit(frames[0], near_frame=frames[0])
        assert entered.wait(1)
        started = time.monotonic()
        for i in range(20):
            preview.submit(frames[-1], near_frame=frames[1] if i == 0 else frames[-1])
            time.sleep(0.005)
        assert time.monotonic() - started < 0.3  # 5 ms polls do not wait for 400 ms detection.
        wait_for(lambda: len(viewers[1].shown) >= 2)
        assert sequences == [1, 3]  # Middle frame overwritten; input identity retained.
        shown_count = len(viewers[1].shown)
        preview.submit(None, near_frame=frames[-1])
        wait_for(lambda: len(viewers[1].shown) > shown_count)
        assert sequences == [1, 3]  # Repeated control poll must not repeat detection.
        assert len(set(thread_ids)) == 1 and thread_ids[0] != threading.get_ident()
        assert not frames[0].image_bgr.flags.writeable
    finally:
        preview.stop()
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
    preview = match_observers._LocalPreview(near_detector=Mock())
    preview.start()
    try:
        preview.submit(None, near_frame=CameraFrame(1, 300_000_000, np.zeros((24, 32, 3), np.uint8)))
        wait_for(lambda: preview.user_requested_stop)
        assert shown == ["Match near detections"]
    finally:
        preview.stop()
    assert "Match near detections" in closed
