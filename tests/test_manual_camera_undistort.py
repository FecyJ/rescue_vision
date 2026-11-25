from __future__ import annotations

import rescue_vision.camera.picamera2_source as pi_source_module
import rescue_vision.camera.rpicam_source as rpi_source_module

from dataclasses import replace
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from manual_tests import camera_undistort as preview
from rescue_vision.config import load_runtime_config


@pytest.fixture
def setup_preview(tmp_path, monkeypatch):
    intrinsics = tmp_path / "intrinsics.json"
    intrinsics.write_text(json.dumps({
        "calibration_id": "preview-test",
        "model_type": "pinhole",
        "image_size": [8, 6],
        "camera_matrix": np.eye(3).tolist(),
        "distortion": [0.0] * 5,
        "new_camera_matrix": np.eye(3).tolist(),
        "quality": {"usable": True},
    }), encoding="utf-8")
    base = load_runtime_config("configs/runtime.match.yaml")
    config = replace(base,
        camera=replace(base.camera, backend="rpicam_vid", image_size=(8, 6), fps=13,
            lens_position=0.8, exposure_time_us=3000, csi_port=1),
        geometry=replace(base.geometry, intrinsics_enabled=True,
            intrinsics_path=intrinsics, ground_mapping_enabled=False))
    image = np.arange(8 * 6 * 3, dtype=np.uint8).reshape(6, 8, 3)
    events = []
    source = SimpleNamespace(
        start=lambda: events.append("start"),
        read=lambda: SimpleNamespace(image_bgr=image),
        stop=lambda: events.append("stop"),
    )
    shown = []
    monkeypatch.setattr(preview.cv2, "imshow", lambda title, image: shown.append(image.copy()))
    monkeypatch.setattr(preview.cv2, "waitKey", lambda delay: ord("q"))
    monkeypatch.setattr(preview.cv2, "destroyAllWindows", lambda: events.append("windows"))
    monkeypatch.setattr(preview, "perf_counter", lambda: 0.0)
    created = []

    def create(**kwargs):
        created.append(kwargs)
        return source

    monkeypatch.setattr(rpi_source_module, "RpicamSource", create)
    monkeypatch.setattr(pi_source_module, "Picamera2Source", create)
    return config, source, image, events, shown, created


@pytest.mark.parametrize("backend", ["rpicam_vid", "picamera2"])
@pytest.mark.parametrize("config_arg", [None, "configs/custom-camera.yaml"])
def test_preview_uses_perception_intrinsics_and_capture_settings(monkeypatch, setup_preview, backend, config_arg):
    config, _, image, events, shown, created = setup_preview
    config = replace(config, camera=replace(config.camera, backend=backend))
    loaded = []

    def load(path):
        loaded.append(path)
        return config

    def wrong_backend(**kwargs):
        pytest.fail("opened a backend different from the runtime configuration")

    monkeypatch.setattr(preview, "load_runtime_config", load)
    monkeypatch.setattr(pi_source_module if backend == "rpicam_vid" else rpi_source_module,
                        "Picamera2Source" if backend == "rpicam_vid" else "RpicamSource", wrong_backend)
    argv = ["camera_undistort.py"]
    if config_arg is not None:
        argv += ["--config", config_arg]
    monkeypatch.setattr("sys.argv", argv)
    preview.main()

    expected = config.build_geometry().camera_model.undistort_image(image)
    np.testing.assert_array_equal(shown[0], cv2.resize(expected, (1152, 648)))
    assert loaded == [config_arg or "configs/runtime.match.yaml"]
    assert created == [dict(image_size=(8, 6), fps=13, lens_position=0.8,
        exposure_time_us=3000, csi_port=1)]
    assert events == ["start", "stop", "windows"]


def test_explicit_intrinsics_override_uses_same_calibration_validation(monkeypatch, setup_preview, tmp_path):
    config, _, image, events, shown, _ = setup_preview
    override = tmp_path / "override.json"
    data = json.loads(config.geometry.intrinsics_path.read_text())
    data["new_camera_matrix"][0][2] = 1.0
    override.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(preview, "load_runtime_config", lambda path: config)
    monkeypatch.setattr("sys.argv", ["camera_undistort.py", "--intrinsics", str(override)])
    preview.main()

    expected_config = replace(config, geometry=replace(config.geometry, intrinsics_path=override))
    expected = cv2.resize(expected_config.build_camera_model().undistort_image(image), (1152, 648))
    np.testing.assert_array_equal(shown[0], expected)
    original = cv2.resize(config.build_camera_model().undistort_image(image), (1152, 648))
    assert not np.array_equal(shown[0], original)
    assert events == ["start", "stop", "windows"]


@pytest.mark.parametrize("failure", ["disabled", "unusable", "size_mismatch"])
def test_invalid_calibration_does_not_open_camera(monkeypatch, setup_preview, failure):
    config, _, _, events, _, created = setup_preview
    if failure == "disabled":
        config = replace(config, geometry=replace(config.geometry, intrinsics_enabled=False))
        error, message = RuntimeError, "intrinsics_enabled"
    else:
        path = config.geometry.intrinsics_path
        data = json.loads(path.read_text())
        if failure == "unusable":
            data["quality"]["usable"] = False
            message = "unusable"
        else:
            data["image_size"] = [16, 12]
            message = "does not match intrinsics"
        path.write_text(json.dumps(data), encoding="utf-8")
        error = ValueError
    monkeypatch.setattr(preview, "load_runtime_config", lambda path: config)
    monkeypatch.setattr("sys.argv", ["camera_undistort.py"])
    with pytest.raises(error, match=message):
        preview.main()
    assert created == [] and events == []
