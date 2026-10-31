from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from rescue_vision.perception.types import TargetClass


@pytest.fixture
def detector():
    profile = Path(__file__).resolve().parents[1] / "configs/near_camera.white_board.yaml"
    return NearCameraDetector(load_near_camera_detector_config(profile))


def hsv_color(hsv):
    return tuple(int(c) for c in cv2.cvtColor(np.array([[hsv]], np.uint8), cv2.COLOR_HSV2BGR)[0, 0])


@pytest.mark.parametrize("hsv,kind", [
    ((52, 220, 95), TargetClass.GREEN_SUPPLY),
    ((55, 95, 110), TargetClass.GREEN_SUPPLY),
    ((0, 255, 96), TargetClass.ORANGE_INJURED),
    ((3, 250, 105), TargetClass.ORANGE_INJURED),
    ((15, 95, 110), TargetClass.ORANGE_INJURED),
    ((3, 220, 65), TargetClass.ORANGE_INJURED),
    ((15, 95, 65), TargetClass.ORANGE_INJURED),
    ((104, 180, 85), TargetClass.BLUE_DANGER),
])
def test_broad_chromatic_ranges_keep_dark_or_color_shifted_faces(detector, hsv, kind):
    image = np.full((616, 820, 3), 180, np.uint8)
    cv2.rectangle(image, (300, 290), (465, 425), hsv_color(hsv), -1)
    result = detector.detect(CameraFrame(1, 1_000_000, image))
    assert [target.appearance_class for target in result.targets] == [kind]


@pytest.mark.parametrize("hsv", [(145, 255, 31), (60, 125, 30), (75, 15, 45)])
def test_dark_purple_and_arm_faces_do_not_become_black_cargo(detector, hsv):
    image = np.full((616, 820, 3), 180, np.uint8)
    cv2.rectangle(image, (300, 290), (465, 425), hsv_color(hsv), -1)
    result = detector.detect(CameraFrame(1, 1_000_000, image))
    assert not any(target.appearance_class is TargetClass.BLACK_CORE for target in result.targets)


@pytest.mark.parametrize("hsv", [(60, 255, 5), (165, 255, 15), (0, 0, 35), (0, 0, 45)])
def test_stricter_black_profile_preserves_dark_and_brighter_triangular_blocks(detector, hsv):
    image = np.full((616, 820, 3), 180, np.uint8)
    cv2.fillPoly(image, [np.array(((400, 225), (320, 375), (480, 375)))], hsv_color(hsv))
    result = detector.detect(CameraFrame(1, 1_000_000, image))
    assert [target.appearance_class for target in result.targets] == [TargetClass.BLACK_CORE]
