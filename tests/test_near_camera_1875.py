"""Current claw screenshot measurements; synthetic scenes do not establish accuracy."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.geometry.types import RawPixel
from rescue_vision.perception.near_camera import NearCameraDetector, _gripper_tip


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / 'manual_tests/fixtures/near_camera_1875.json').read_text())


def claw_scene():
    image = np.full((616, 820, 3), 160, np.uint8)
    gray = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[110, 25, 100]]]), cv2.COLOR_HSV2BGR)[0, 0])
    for side in ('left', 'right'):
        cv2.fillPoly(image, [np.int32(FIXTURE['geometry'][f'{side}_arm_outline_raw'])], gray)
    return image


def test_current_claw_boundary_and_tips_match_the_screenshot_measurements():
    profile = load_near_camera_detector_config(ROOT / 'configs/near_camera.white_board.yaml')
    observation = NearCameraDetector(profile).detect(CameraFrame(1875, 123456, claw_scene()))
    assert not observation.targets
    assert observation.left_tip is not None and observation.right_tip is not None
    for side, tip in (('left', observation.left_tip), ('right', observation.right_tip)):
        expected = FIXTURE['geometry'][f'{side}_inner_edge_raw'][0]
        assert np.linalg.norm(np.array((tip.point.u, tip.point.v)) - expected) < 10
    expected = (FIXTURE['geometry']['left_inner_edge_raw']
                + FIXTURE['geometry']['right_inner_edge_raw'][::-1])
    assert [(p.u, p.v) for p in observation.closure_polygon] == pytest.approx(np.asarray(expected), abs=.001)
    assert observation.captured_timestamp_ns == 123456


def test_cap_corner_selection_cannot_walk_twice_down_the_curved_arm(monkeypatch):
    profile = load_near_camera_detector_config(ROOT / 'configs/near_camera.white_board.yaml')
    # Both vertices neighbor the top. Only the first belongs to its 40px cap;
    # recomputing the band from that vertex incorrectly admits the v=215 wall.
    contour = np.int32(((500, 160), (506, 185), (530, 400), (700, 550),
                        (680, 540), (520, 390), (501, 215))).reshape(-1, 1, 2)
    monkeypatch.setattr(cv2, 'approxPolyDP', lambda *args: contour)
    image = np.full((616, 820, 3), 245, np.uint8)
    arm = np.zeros((616, 820), np.uint8)
    cv2.fillPoly(arm, [contour], 255)
    image[arm != 0] = 80
    tip, reason, contact = _gripper_tip(image, arm, np.zeros_like(arm), left=False, config=profile)
    assert tip is not None and reason is None and contact is None
    assert tip.point == RawPixel(506., 185.)
