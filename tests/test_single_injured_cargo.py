"""Touching orange silhouettes cannot establish a legal single-injured load."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from rescue_vision.app.near_gripper import closure_ready, near_cargo_violation, observe_near_cargo
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from test_near_camera_detection import blank, color, observe
from test_near_gripper_control import O, G, near


def test_touching_orange_rectangles_split_at_real_seam():
    detector = NearCameraDetector(load_near_camera_detector_config('configs/near_camera.white_board.yaml'))
    image = blank()
    cv2.rectangle(image, (400, 600), (700, 850), color(15), -1)
    cv2.rectangle(image, (700, 620), (1000, 870), color(15, 230, 180), -1)
    oranges = [t for t in observe(detector, image).targets if t.appearance_class is O]
    assert len(oranges) == 2 and all(t.instances_resolved for t in oranges)


def test_orange_contact_without_separable_seam_is_not_one_resolved_injured():
    detector = NearCameraDetector(load_near_camera_detector_config('configs/near_camera.white_board.yaml'))
    image = blank()
    # Overlapping rectangles retain a deep contact notch but share one color.
    cv2.fillPoly(image, [np.array(((400, 600), (700, 600), (700, 500),
        (1000, 500), (1000, 750), (800, 750), (800, 850), (400, 850)))], color(15))
    oranges = [t for t in observe(detector, image).targets if t.appearance_class is O]
    assert len(oranges) == 1
    assert not oranges[0].instances_resolved
    assert 'unresolved_contact' in oranges[0].quality


def test_single_orange_top_and_narrow_side_remain_one_instance():
    detector = NearCameraDetector(load_near_camera_detector_config('configs/near_camera.white_board.yaml'))
    image = blank()
    cv2.fillPoly(image, [np.array(((450, 600), (800, 550), (950, 670),
        (950, 820), (600, 900), (450, 780)))], color(15))
    cv2.fillPoly(image, [np.array(((600, 740), (950, 670), (950, 820), (600, 900)))], color(15, 230, 175))
    oranges = [t for t in observe(detector, image).targets if t.appearance_class is O]
    assert len(oranges) == 1 and oranges[0].instances_resolved


@pytest.mark.parametrize('checked', [False, True])
@pytest.mark.parametrize('classes', [(O, O), (O, G)])
def test_orange_entry_requires_exactly_one_enclosed_object(checked, classes):
    assert not closure_ready(near(100, classes), (O,), at_checked_limit=checked)
    assert closure_ready(near(100, (O,)), (O,), at_checked_limit=checked)


def test_unresolved_orange_is_a_rule_conflict_after_mechanical_close():
    observation = near(100, (O,))
    observation = replace(observation, targets=(replace(observation.targets[0],
        instances_resolved=False, quality=('unresolved_contact',)),))
    assert not closure_ready(observation, (O,))
    assert near_cargo_violation(observe_near_cargo(observation), first_delivery=False,
        capacity=3, expected_classes=(O,)) == 'near_cargo_injured_count_unresolved'
