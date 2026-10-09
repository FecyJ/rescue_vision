"""Compact three-cube clusters need real seams, without losing visible area."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from rescue_vision.perception.types import TargetClass


def bgr(hue, value):
    return tuple(map(int, cv2.cvtColor(np.array([[[hue, 230, value]]], np.uint8), cv2.COLOR_HSV2BGR)[0, 0]))


@pytest.mark.parametrize("kind,hue", [(TargetClass.GREEN_SUPPLY, 55), (TargetClass.BLUE_DANGER, 105)])
def test_compact_three_faces_split_without_discarding_color_area(kind, hue):
    profile = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    image = np.full((1232, 1640, 3), 245, np.uint8)
    for box, value in (((700, 400, 940, 650), 245), ((580, 650, 820, 900), 210), ((820, 650, 1060, 900), 180)):
        cv2.rectangle(image, box[:2], box[2:], bgr(hue, value), -1)
    frame = CameraFrame(1, 100, image)
    old = NearCameraDetector(replace(profile, cube_contact_min_concavity_fraction=.99)).detect(frame)
    old_targets = [t for t in old.targets if t.appearance_class is kind]
    assert len(old_targets) == 1
    observed = NearCameraDetector(profile).detect(frame)
    targets = [t for t in observed.targets if t.appearance_class is kind]
    assert len(targets) == 3
    assert all(t.instances_resolved for t in targets)
    assert sum(t.visible_area_px for t in targets) == pytest.approx(
        old_targets[0].visible_area_px, rel=.03)


@pytest.mark.parametrize("kind,hue", [(TargetClass.GREEN_SUPPLY, 55), (TargetClass.BLUE_DANGER, 105)])
def test_compact_single_notch_without_seams_does_not_invent_members(kind, hue):
    profile = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    image = np.full((1232, 1640, 3), 245, np.uint8)
    outline = np.array(((600, 500), (1000, 500), (1000, 900), (600, 900),
                        (600, 750), (710, 700), (600, 650)))
    cv2.fillPoly(image, [outline], bgr(hue, 245))
    observed = NearCameraDetector(profile).detect(CameraFrame(1, 100, image))
    targets = [t for t in observed.targets if t.appearance_class is kind]
    assert len(targets) == 1
    assert targets[0].instances_resolved


@pytest.mark.parametrize("value", [0., 1., float("nan"), True])
def test_contact_notch_profile_rejects_invalid_fraction(tmp_path, value):
    raw = yaml.safe_load(Path("configs/near_camera.white_board.yaml").read_text())
    raw["cube_contact_min_concavity_fraction"] = value
    profile = tmp_path / "near.yaml"
    profile.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="cube_contact_min_concavity_fraction"):
        load_near_camera_detector_config(profile)
