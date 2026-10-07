"""Broader chromatic HSV retains shaded faces; black remains strict."""
from __future__ import annotations

from dataclasses import replace

import cv2
import pytest

from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from rescue_vision.perception.types import HsvRange, TargetClass
from test_near_camera_detection import blank, color, observe

G, O, B, K = TargetClass.GREEN_SUPPLY, TargetClass.ORANGE_INJURED, TargetClass.BLUE_DANGER, TargetClass.BLACK_CORE


@pytest.mark.parametrize('kind,hsv', [(G, (55, 110, 130)), (O, (12, 130, 125)), (B, (108, 130, 120))])
def test_shaded_low_saturation_face_is_one_complete_target(kind, hsv):
    config = load_near_camera_detector_config('configs/near_camera.white_board.yaml')
    old_colors = replace(config.colors,
        green_supply=(HsvRange((35, 125, 160), (90, 255, 255)),),
        orange_injured=(HsvRange((6, 150, 140), (25, 255, 255)),),
        blue_danger=(HsvRange((91, 160, 140), (114, 255, 255)),))
    image = blank()
    cv2.rectangle(image, (650, 650), (1000, 1000), color(*hsv), -1)
    assert not any(t.appearance_class is kind for t in observe(
        NearCameraDetector(replace(config, colors=old_colors)), image).targets)
    targets = observe(NearCameraDetector(config), image).targets
    assert len(targets) == 1 and targets[0].appearance_class is kind
    assert targets[0].instances_resolved and targets[0].inside_closed_gripper


@pytest.mark.parametrize('kind,hue', [(G, 33), (O, 27), (B, 115)])
def test_hue_margin_does_not_reclassify_separated_chromatic_targets(kind, hue):
    detector = NearCameraDetector(load_near_camera_detector_config('configs/near_camera.white_board.yaml'))
    image = blank()
    cv2.rectangle(image, (650, 650), (1000, 1000), color(hue), -1)
    assert [t.appearance_class for t in observe(detector, image).targets] == [kind]


@pytest.mark.parametrize('hsv', [(0, 230, 200), (128, 230, 200), (55, 25, 170), (105, 35, 170)])
def test_red_purple_and_neutral_backgrounds_do_not_become_cargo(hsv):
    detector = NearCameraDetector(load_near_camera_detector_config('configs/near_camera.white_board.yaml'))
    image = blank()
    cv2.rectangle(image, (650, 650), (1000, 1000), color(*hsv), -1)
    assert not observe(detector, image).targets


def test_black_hsv_ranges_remain_strict_despite_chromatic_relaxation():
    config = load_near_camera_detector_config('configs/near_camera.white_board.yaml')
    assert config.colors.black_core == (
        HsvRange((0, 0, 0), (179, 255, 35)),
        HsvRange((0, 0, 0), (179, 80, 90)),
    )
    image = blank()
    # Bright tinted triangle exceeds the unchanged S/V limits; shape cannot
    # restore it as a black object after widening the other three classes.
    import numpy as np
    cv2.fillPoly(image, [np.array(((820, 600), (620, 1000), (1020, 1000)))], color(150, 110, 100))
    assert not any(t.appearance_class is K for t in observe(NearCameraDetector(config), image).targets)
