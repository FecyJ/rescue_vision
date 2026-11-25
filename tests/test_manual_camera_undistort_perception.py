from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from manual_tests import camera_undistort_perception as preview
from rescue_vision.camera.csi import resolve_csi_camera_index
from rescue_vision.camera import picamera2_source
from rescue_vision.config import load_runtime_config

from manual_tests.camera_undistort_perception import (
    _format_field_feature_coordinates,
)
from rescue_vision.geometry.types import GroundPoint, UndistortedPixel
from rescue_vision.perception import (
    CenterCrossConfirmation,
    CenterCrossObservation,
    FieldFeatureDetectionResult,
    FieldPoseKeypoint,
    SafeZoneColor,
    SafeZoneObservation,
    UndistortedBoundingBox,
)


def keypoint(u: float, v: float, x: float, y: float) -> FieldPoseKeypoint:
    return FieldPoseKeypoint(
        UndistortedPixel(u, v),
        GroundPoint(x, y),
        0.9,
    )


def test_field_feature_coordinates_include_center_and_safe_zone_keypoints() -> None:
    center = CenterCrossObservation(
        box=UndistortedBoundingBox(0.0, 0.0, 100.0, 100.0),
        intersection=keypoint(50.0, 60.0, 300.0, -40.0),
        axes=(),
        confidence=0.9,
        quality=frozenset(),
        confirmation=CenterCrossConfirmation.CANDIDATE,
    )
    safe_zone = SafeZoneObservation(
        box=UndistortedBoundingBox(100.0, 0.0, 200.0, 100.0),
        ground_anchor=keypoint(120.0, 20.0, 400.0, 10.0),
        image_left_landmark=keypoint(110.0, 80.0, 350.0, 120.0),
        image_right_landmark=keypoint(190.0, 80.0, 350.0, -120.0),
        physical_color=SafeZoneColor.RED,
        confidence=0.9,
        quality=frozenset(),
    )
    result = FieldFeatureDetectionResult(
        frame_sequence=1,
        capture_timestamp_ns=100,
        result_timestamp_ns=200,
        image_size=(640, 480),
        safe_zones=(safe_zone,),
        center_cross=center,
    )

    text = _format_field_feature_coordinates(result)

    assert "center_cross_k0[pixel=(u=50.0,v=60.0) ground=(x=300.0,y=-40.0)mm]" in text
    assert "red:K0[pixel=(u=120.0,v=20.0) ground=(x=400.0,y=10.0)mm]" in text
    assert "K1[pixel=(u=110.0,v=80.0) ground=(x=350.0,y=120.0)mm]" in text
    assert "K2[pixel=(u=190.0,v=80.0) ground=(x=350.0,y=-120.0)mm]" in text


def test_field_feature_coordinates_show_missing_features_as_dash() -> None:
    assert _format_field_feature_coordinates(None) == (
        "center_cross_k0=- safe_zone_keypoints=-"
    )


def test_camera_port_startup_failure_closes_inference_backend(monkeypatch) -> None:
    settings = load_runtime_config("configs/runtime.match.yaml")
    closed = []
    backend = SimpleNamespace(close=lambda: closed.append("backend"))
    config = SimpleNamespace(
        camera=replace(settings.camera, backend="picamera2", csi_port=0),
        perception=settings.perception,
        processing=settings.processing,
        build_inference_backend=lambda: backend,
        build_geometry=lambda: SimpleNamespace(ground_projector=None),
    )
    cameras = [{"Num": 0, "Model": "imx708_wide",
        "Id": "/base/axi/pcie@1000120000/rp1/i2c@80000/imx708@1a"}]
    monkeypatch.setattr(preview, "load_runtime_config", lambda path: config)
    monkeypatch.setattr(picamera2_source, "resolve_csi_camera_index",
        lambda port: resolve_csi_camera_index(port, camera_info=cameras))
    monkeypatch.setattr("sys.argv", ["camera_undistort_perception.py"])
    with pytest.raises(RuntimeError, match="No camera found on CAM/DISP0"):
        preview.main()
    assert closed == ["backend"]
