from __future__ import annotations

import rescue_vision.camera.picamera2_source as pi_source_module
import rescue_vision.camera.rpicam_source as rpi_source_module

from dataclasses import replace
from time import monotonic_ns

import cv2
import numpy as np
import pytest

from manual_tests import near_camera_capture as capture
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config


class FakeSource:
    def __init__(self):
        self.started = False
        self.stopped = False
        self.delivered = False
        self.frame = CameraFrame(42, monotonic_ns(), np.full((616, 820, 3), 120, np.uint8))

    def start(self):
        self.started = True

    def read(self, timeout):
        assert timeout == 0
        if self.delivered:
            raise TimeoutError
        self.delivered = True
        return self.frame

    def stop(self):
        self.stopped = True


@pytest.fixture
def gui(monkeypatch):
    shown = []
    monkeypatch.setattr(cv2, "namedWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(cv2, "imshow", lambda title, image: shown.append(image.copy()))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    closed = []
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: closed.append(True))
    return shown, closed


def test_enter_saves_displayed_native_frame_without_overwrite(tmp_path, monkeypatch, gui):
    source = FakeSource()
    keys = iter((13, 10, ord("q")))
    monkeypatch.setattr(cv2, "waitKey", lambda _: next(keys))
    output = tmp_path / "photos"

    capture.run_capture(source, output, title="near")

    photos = sorted(output.glob("*.jpg"))
    assert len(photos) == 2
    assert photos[0].name == f"000001_42_{source.frame.timestamp_ns}.jpg"
    assert photos[1].name == f"000002_42_{source.frame.timestamp_ns}.jpg"
    for path in photos:
        np.testing.assert_array_equal(cv2.imread(str(path)), source.frame.image_bgr)
    assert len(gui[0]) == 1
    np.testing.assert_array_equal(gui[0][0], source.frame.image_bgr)
    assert source.started and source.stopped and gui[1] == [True]


@pytest.mark.parametrize("failure", ["write", "read", "start"])
def test_failure_releases_camera_and_window(tmp_path, monkeypatch, gui, failure):
    source = FakeSource()
    monkeypatch.setattr(cv2, "waitKey", lambda _: 13)
    if failure == "write":
        monkeypatch.setattr(cv2, "imwrite", lambda *_: False)
    else:
        def fail(*args, **kwargs):
            raise OSError(failure)
        monkeypatch.setattr(source, failure, fail)

    with pytest.raises(OSError):
        capture.run_capture(source, tmp_path / "photos", title="near")

    assert source.stopped and gui[1] == [True]


@pytest.mark.parametrize("key, visible", [(27, 1), (ord("Q"), 1), (-1, 0)])
def test_exit_without_capture(tmp_path, monkeypatch, gui, key, visible):
    source = FakeSource()
    monkeypatch.setattr(cv2, "waitKey", lambda _: key)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: visible)

    capture.run_capture(source, tmp_path / "photos", title="near")

    assert not list((tmp_path / "photos").iterdir())
    assert source.stopped and gui[1] == [True]


def test_gtk_visible_unknown_keeps_open_window_previewing(tmp_path, monkeypatch, gui):
    """GTK3 的 WND_PROP_VISIBLE 恒为 -1；窗口仍存在时不能当成已关闭退出。"""
    source = FakeSource()
    keys = iter((13, ord("q")))
    monkeypatch.setattr(cv2, "waitKey", lambda _: next(keys))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: -1)
    monkeypatch.setattr(cv2, "getWindowImageRect", lambda *_: (0, 0, 820, 616))
    output = tmp_path / "photos"

    capture.run_capture(source, output, title="near")

    assert [path.name for path in output.glob("*.jpg")] == [
        f"000001_42_{source.frame.timestamp_ns}.jpg"]
    assert source.stopped and gui[1] == [True]


def test_gtk_visible_unknown_and_destroyed_window_exits(tmp_path, monkeypatch, gui):
    source = FakeSource()
    monkeypatch.setattr(cv2, "waitKey", lambda _: -1)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: -1)
    monkeypatch.setattr(cv2, "getWindowImageRect", lambda *_: (-1, -1, -1, -1))
    output = tmp_path / "photos"

    capture.run_capture(source, output, title="near")

    assert not list(output.iterdir())
    assert source.stopped and gui[1] == [True]


def test_missing_window_property_query_exits(tmp_path, monkeypatch, gui):
    source = FakeSource()
    monkeypatch.setattr(cv2, "waitKey", lambda _: -1)

    def missing_window(*_):
        error = cv2.error("window was destroyed")
        error.code = cv2.Error.StsNullPtr
        raise error

    monkeypatch.setattr(cv2, "getWindowProperty", missing_window)

    capture.run_capture(source, tmp_path / "photos", title="near")

    assert not list((tmp_path / "photos").iterdir())
    assert source.stopped and gui[1] == [True]


def test_no_display_fails_before_starting_camera(tmp_path, monkeypatch, gui):
    source = FakeSource()

    def no_backend(*_):
        raise cv2.error("Can't initialize GTK backend in function 'cvInitSystem'")

    monkeypatch.setattr(cv2, "namedWindow", no_backend)
    monkeypatch.delenv("DISPLAY", raising=False)

    with pytest.raises(RuntimeError, match="DISPLAY=None"):
        capture.run_capture(source, tmp_path / "photos", title="near")

    assert not source.started and source.stopped and gui[1] == [True]


@pytest.mark.parametrize("backend", ["picamera2", "rpicam_vid"])
@pytest.mark.parametrize("port_override", [False, True])
def test_main_opens_only_configured_near_camera(tmp_path, monkeypatch, backend, port_override):
    config = load_runtime_config("configs/runtime.match.yaml")
    settings = replace(config.near_camera, backend=backend, csi_port=1)
    config = replace(config, near_camera=settings)
    monkeypatch.setattr(capture, "load_runtime_config", lambda _: config)
    created = []
    source = FakeSource()

    def create(**kwargs):
        created.append(kwargs)
        return source

    def unexpected(**kwargs):
        pytest.fail("opened wrong backend")

    monkeypatch.setattr(pi_source_module, "Picamera2Source", create if backend == "picamera2" else unexpected)
    monkeypatch.setattr(rpi_source_module, "RpicamSource", create if backend == "rpicam_vid" else unexpected)
    calls = []
    monkeypatch.setattr(capture, "run_capture", lambda *args, **kwargs: calls.append((args, kwargs)))
    output = tmp_path / "photos"
    argv = ["near_camera_capture.py", "--output", str(output)]
    if port_override:
        argv += ["--near-csi-port", "0"]
    monkeypatch.setattr("sys.argv", argv)

    capture.main()

    assert created == [dict(image_size=settings.image_size, fps=settings.fps,
                            exposure_time_us=settings.exposure_time_us,
                            lens_position=settings.lens_position,
                            csi_port=0 if port_override else settings.csi_port)]
    assert calls[0][0] == (source, output)
