from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from rescue_vision.perception.types import TargetClass


PROFILE = Path(__file__).resolve().parents[1] / "configs/near_camera.white_board.yaml"


@pytest.mark.parametrize(
    "top_left,bottom_right,inside",
    [
        ((320, 185), (385, 250), True),  # Newly traced front interior.
        ((165, 185), (230, 250), False),  # Beyond the left wall.
        ((450, 220), (485, 250), False),  # Beyond the right wall.
        ((350, 370), (450, 470), True),  # Rear cargo region remains usable.
    ],
)
def test_retraced_closed_envelope_assigns_cargo_by_visible_walls(top_left, bottom_right, inside):
    config = load_near_camera_detector_config(PROFILE)
    image = np.full((616, 820, 3), 245, dtype=np.uint8)
    cv2.rectangle(image, top_left, bottom_right, (0, 245, 0), -1)
    result = NearCameraDetector(config).detect(CameraFrame(21, 1_000_000, image))
    targets = [t for t in result.targets if t.appearance_class is TargetClass.GREEN_SUPPLY]
    assert len(targets) == 1
    assert targets[0].inside_closed_gripper is inside
    assert result.coordinate_system == "raw_pixel"
    assert result.captured_timestamp_ns == 1_000_000


def test_retraced_envelope_retains_closed_geometry_when_tips_are_hidden():
    config = load_near_camera_detector_config(PROFILE)
    result = NearCameraDetector(config).detect(
        CameraFrame(21, 1_000_000, np.full((616, 820, 3), 245, dtype=np.uint8))
    )
    assert result.left_tip is None and result.right_tip is None
    assert result.gripper_polygon == ()
    # The visible closed cap is near v=110, rather than the old v=192/200.
    assert result.closure_polygon[0].v == pytest.approx(110, abs=2)
    assert result.closure_polygon[-1].v == pytest.approx(111, abs=2)
    assert max(p.v for p in result.closure_polygon) == pytest.approx(615, abs=1)
