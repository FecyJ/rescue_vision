from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.geometry.types import RawPixel
from rescue_vision.perception.near_camera import NearCameraDetector, NearGripperTip, _tip_partition_masks
from test_near_gripper_control import G


def tip(u, v):
    return NearGripperTip(RawPixel(u, v), .9, ())


@pytest.mark.parametrize('row,expected', [(9, False), (10, False), (11, True), (89, False), (90, False)])
def test_same_visible_contour_requires_strictly_more_than_ten_percent_per_side(row, expected):
    front, rear, segment = _tip_partition_masks((100, 100), tip(10, row), tip(90, row), 1)
    component = np.zeros((100, 100), np.uint8)
    component[:, 40:61] = 255
    total = cv2.countNonZero(component)
    front_fraction = cv2.countNonZero(component & front) / total
    rear_fraction = cv2.countNonZero(component & rear) / total
    assert front_fraction == row / 100
    assert rear_fraction == (99 - row) / 100
    assert (front_fraction > .1 and rear_fraction > .1 and bool(cv2.countNonZero(component & segment))) is expected


@pytest.mark.parametrize('missing', ['left', 'right', 'weak', 'coincident'])
def test_missing_or_unusable_measured_tips_never_invent_half_clamp_geometry(missing):
    left, right = tip(10, 50), tip(90, 50)
    if missing == 'left': left = None
    elif missing == 'right': right = None
    elif missing == 'weak': left = replace(left, quality=('weak_edge',))
    else: right = left
    assert _tip_partition_masks((100, 100), left, right, 1) is None


def detect_with_tips(monkeypatch, rectangles, left=tip(700, 600), right=tip(950, 620)):
    def measured(*args, left=False, **kwargs):
        return tips[0 if left else 1], None
    tips = (left, right)
    monkeypatch.setattr('rescue_vision.perception.near_camera._gripper_tip', measured)
    image = np.full((1232, 1640, 3), 245, np.uint8)
    for a, b in rectangles:
        cv2.rectangle(image, a, b, (0, 245, 0), -1)
    detector = NearCameraDetector(load_near_camera_detector_config('configs/near_camera.white_board.yaml'))
    return detector.detect(CameraFrame(1, 0, image))


@pytest.mark.parametrize('rectangles,expected', [
    ([((700, 480), (950, 730))], [True]),
    ([((700, 610), (950, 860))], [False]),
    ([((350, 480), (600, 730))], [False]),  # Crosses the infinite extension, outside actual tips.
    ([((700, 280), (950, 530)), ((700, 690), (950, 940))], [False, False]),
    ([((170, 620), (420, 870))], [False]),  # Old ~49% closure/wall case must stop triggering.
])
def test_raw_detector_uses_actual_tip_segment_and_never_combines_different_objects(monkeypatch, rectangles, expected):
    result = detect_with_tips(monkeypatch, rectangles)
    greens = sorted((t for t in result.targets if t.appearance_class is G), key=lambda t: t.center.v)
    assert [t.half_clamped for t in greens] == expected
    assert all(t.tip_front_fraction is not None and t.tip_rear_fraction is not None for t in greens)


def test_tilted_tip_line_uses_front_and_rear_half_planes(monkeypatch):
    result = detect_with_tips(monkeypatch, [((700, 480), (950, 730))], tip(700, 500), tip(950, 700))
    target = result.targets[0]
    assert target.half_clamped and .3 < target.tip_front_fraction < .6
    assert .4 < target.tip_rear_fraction < .7


def test_closed_region_overlap_without_measured_tips_is_not_half_clamp(monkeypatch):
    result = detect_with_tips(monkeypatch, [((170, 620), (420, 870))], None, None)
    target = result.targets[0]
    assert .4 <= target.closed_overlap_fraction <= .6
    assert not target.half_clamped
    assert target.tip_front_fraction is target.tip_rear_fraction is None


def test_half_fraction_profile_is_the_only_threshold_source(tmp_path):
    profile = load_near_camera_detector_config('configs/near_camera.white_board.yaml')
    assert profile.half_clamped_min_side_fraction == .1
    data = yaml.safe_load(Path('configs/near_camera.white_board.yaml').read_text())
    data['half_clamped_min_side_fraction'] = .5
    path = tmp_path / 'profile.yaml'
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match='half_clamped_min_side_fraction'):
        load_near_camera_detector_config(path)
