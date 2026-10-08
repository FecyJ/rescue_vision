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


@pytest.mark.parametrize('row,expected', [(4, False), (5, False), (6, True), (93, True), (94, False), (95, False)])
def test_same_visible_contour_requires_strictly_more_than_five_percent_per_side(row, expected):
    front, rear, segment = _tip_partition_masks((100, 100), tip(10, row), tip(90, row), 1, 0)
    component = np.zeros((100, 100), np.uint8)
    component[:, 40:61] = 255
    total = cv2.countNonZero(component)
    front_fraction = cv2.countNonZero(component & front) / total
    rear_fraction = cv2.countNonZero(component & rear) / total
    assert front_fraction == row / 100
    assert rear_fraction == (99 - row) / 100
    assert (front_fraction > .05 and rear_fraction > .05 and bool(cv2.countNonZero(component & segment))) is expected


@pytest.mark.parametrize('missing', ['left', 'right', 'weak', 'coincident'])
def test_missing_or_unusable_measured_tips_never_invent_half_clamp_geometry(missing):
    left, right = tip(10, 50), tip(90, 50)
    if missing == 'left': left = None
    elif missing == 'right': right = None
    elif missing == 'weak': left = replace(left, quality=('weak_edge',))
    else: right = left
    assert _tip_partition_masks((100, 100), left, right, 1, 16) is None


def detect_with_tips(monkeypatch, rectangles, left=tip(700, 600), right=tip(950, 620), *, inner_offset_px=None):
    def measured(*args, left=False, **kwargs):
        return tips[0 if left else 1], None
    tips = (left, right)
    monkeypatch.setattr('rescue_vision.perception.near_camera._gripper_tip', measured)
    image = np.full((1232, 1640, 3), 245, np.uint8)
    for a, b in rectangles:
        cv2.rectangle(image, a, b, (0, 245, 0), -1)
    config = load_near_camera_detector_config('configs/near_camera.white_board.yaml')
    if inner_offset_px is not None:
        config = replace(config, half_clamped_inner_offset_px=inner_offset_px)
    detector = NearCameraDetector(config)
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


@pytest.mark.parametrize('bottom,expected', [(610, False), (616, True), (626, True)])
def test_shallow_entry_uses_five_percent_profile_threshold(monkeypatch, bottom, expected):
    result = detect_with_tips(monkeypatch, [((700, bottom - 250), (950, bottom))],
                              tip(700, 600), tip(950, 600))
    target = result.targets[0]
    assert target.instances_resolved and not target.quality
    assert target.tip_front_fraction > .8
    assert target.half_clamped is expected
    if bottom == 610:
        assert target.tip_rear_fraction < .05
    elif bottom == 616:
        assert .05 < target.tip_rear_fraction < .1


def test_tilted_tip_line_uses_front_and_rear_half_planes(monkeypatch):
    result = detect_with_tips(monkeypatch, [((700, 480), (950, 730))], tip(700, 500), tip(950, 700))
    target = result.targets[0]
    assert target.half_clamped and .3 < target.tip_front_fraction < .6
    assert .4 < target.tip_rear_fraction < .7


@pytest.mark.parametrize('scale', [1, .5])
@pytest.mark.parametrize('right', [tip(90, 50), tip(90, 70)])
def test_inner_edge_moves_outward_in_raw_pixels_without_changing_outer_extent_or_rear(scale, right):
    shape = (round(100 * scale),) * 2
    original = _tip_partition_masks(shape, tip(10, 50), right, scale, 0)
    shifted = _tip_partition_masks(shape, tip(10, 50), right, scale, 16)
    front, rear, segment = shifted
    assert np.array_equal(rear, original[1])
    assert np.array_equal(segment, original[2])
    assert np.all(front <= original[0])
    assert front[0, round(50 * scale)] == original[0][0, round(50 * scale)] == 255
    assert front[round(40 * scale), round(10 * scale)] == 0
    assert front[round(30 * scale), round(10 * scale)] == 255


@pytest.mark.parametrize('source', ['measured_tips', 'closed_profile_occluded'])
def test_inner_offset_reduces_overhang_area_at_five_percent_threshold(monkeypatch, source):
    if source == 'measured_tips':
        rectangles = [((700, 572), (950, 822))]
        before = detect_with_tips(monkeypatch, rectangles, inner_offset_px=0)
        after = detect_with_tips(monkeypatch, rectangles)
    else:
        monkeypatch.setattr('rescue_vision.perception.near_camera._gripper_tip',
                            lambda *args, **kwargs: (None, 'target_occluded'))
        image = np.full((1232, 1640, 3), 245, np.uint8)
        cv2.rectangle(image, (700, 350), (980, 510), (0, 245, 0), -1)
        config = load_near_camera_detector_config('configs/near_camera.white_board.yaml')
        frame = CameraFrame(1, 0, image)
        before = NearCameraDetector(replace(config, half_clamped_inner_offset_px=0)).detect(frame)
        after = NearCameraDetector(config).detect(frame)
    old, new = before.targets[0], after.targets[0]
    assert old.half_clamped and old.tip_front_fraction > .1
    assert new.half_clamped and .05 < new.tip_front_fraction <= .1
    assert new.tip_front_fraction < old.tip_front_fraction
    assert new.half_clamp_boundary_source == source
    assert new.tip_rear_fraction == old.tip_rear_fraction
    assert new.closed_overlap_fraction == old.closed_overlap_fraction
    assert new.inside_closed_gripper == old.inside_closed_gripper


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_slow_full_entry_images_keep_transport_moving_without_false_regrip(
        monkeypatch, poll_ms, delay_ms, period_ms):
    from rescue_vision.app.match import MatchState
    from test_half_clamp_before_transport import pending_close
    from test_gripper_width_sequence import motion_sample
    from test_near_gripper_control import B, near

    template = detect_with_tips(monkeypatch, [((700, 588), (950, 838))])
    assert not template.targets[0].half_clamped
    flow = pending_close(G)
    latest = None
    moved = confirmed = False
    for ms in range(450, 2200, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            latest = replace(template, frame_sequence=capture // period_ms + 1,
                             captured_timestamp_ns=capture * 1_000_000,
                             published_timestamp_ns=ms * 1_000_000)
            if capture // period_ms % 2:
                outside = near(ms, (B,), inside=False, enclosed=False, capture_ms=capture)
                latest = replace(latest, targets=latest.targets + outside.targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0., cumulative_distance_m=0.,
                             left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.state not in {MatchState.NEAR_CARGO_ADJUST, MatchState.MISGRASP_OPEN}
        moved |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
        confirmed |= flow.near_field_result.capture_confirmed
    assert moved and confirmed
    assert flow._transport_target_classes == (G,)
    assert not flow._near_adjust_used


def test_closed_region_overlap_without_measured_tips_is_not_half_clamp(monkeypatch):
    result = detect_with_tips(monkeypatch, [((170, 620), (420, 870))], None, None)
    target = result.targets[0]
    assert .4 <= target.closed_overlap_fraction <= .6
    assert not target.half_clamped
    assert target.tip_front_fraction is target.tip_rear_fraction is None


@pytest.mark.parametrize('reason,expected', [('target_occluded', True), ('not_visible', False),
                                           ('weak_edge', False)])
def test_tip_occlusion_uses_existing_closed_boundary_without_inventing_measured_tips(monkeypatch, reason, expected):
    monkeypatch.setattr('rescue_vision.perception.near_camera._gripper_tip',
                        lambda *args, **kwargs: (None, reason))
    image = np.full((1232, 1640, 3), 245, np.uint8)
    cv2.rectangle(image, (610, 120), (950, 490), (0, 245, 0), -1)
    detector = NearCameraDetector(load_near_camera_detector_config('configs/near_camera.white_board.yaml'))
    result = detector.detect(CameraFrame(1, 0, image))
    target = result.targets[0]
    assert result.left_tip is result.right_tip is None
    assert target.half_clamped is expected
    if expected:
        assert target.half_clamp_boundary_source == 'closed_profile_occluded'
        assert target.tip_front_fraction > .1 and target.tip_rear_fraction > .1
        assert 'half_clamp_closed_profile_used' in result.quality
    else:
        assert target.half_clamp_boundary_source is None


def test_real_arm_occlusion_enters_half_regrip_after_close_but_complete_entry_does_not():
    from test_half_clamped_cargo import flow_with_half
    from test_gripper_width_sequence import motion_sample
    from rescue_vision.app.match import MatchState
    config = load_near_camera_detector_config('configs/near_camera.white_board.yaml')
    detector = NearCameraDetector(config)
    for location, expected in [(((610, 120), (950, 490)), True), (((700, 600), (980, 880)), False)]:
        image = np.full((1232, 1640, 3), 245, np.uint8)
        for side in range(2):
            outline = np.asarray(config.left_arm_outline_normalized) * (1640, 1232)
            if side:
                outline[:, 0] = 1640 - outline[:, 0]
            cv2.fillPoly(image, [np.rint(outline).astype(np.int32)], (140, 140, 140))
        cv2.rectangle(image, *location, (0, 245, 0), -1)
        result = detector.detect(CameraFrame(1, 300_000_000, image))
        target = next(t for t in result.targets if t.appearance_class is G)
        assert target.half_clamped is expected
        if not expected:
            assert target.inside_closed_gripper
            continue
        assert target.half_clamp_boundary_source == 'closed_profile_occluded'
        assert result.left_tip is None or result.right_tip is None
        flow = flow_with_half()
        flow._near_gripper_closed_floor_ns = 100_000_000
        for ms in range(550, 701, 10):
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        result = replace(result, published_timestamp_ns=650_000_000)
        # A template candidate in the open preview must not drive a regrip.
        flow._near_gripper_closed_floor_ns = None
        flow._latest_near_observation = result
        assert flow._maybe_adjust_half_clamped(700_000_000) is None
        flow._near_gripper_closed_floor_ns = 100_000_000
        decision = flow.step(700_000_000, perception=None, near_observation=result,
                             heading_rad=0., cumulative_distance_m=0.)
        assert decision.state is MatchState.NEAR_CARGO_ADJUST
        assert decision.gripper_angles_deg == (45., 135.)


def test_half_fraction_profile_is_the_only_threshold_source(tmp_path):
    profile = load_near_camera_detector_config('configs/near_camera.white_board.yaml')
    assert profile.half_clamped_min_side_fraction == .05
    assert profile.half_clamped_inner_offset_px == 16
    data = yaml.safe_load(Path('configs/near_camera.white_board.yaml').read_text())
    data['half_clamped_min_side_fraction'] = .5
    path = tmp_path / 'profile.yaml'
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match='half_clamped_min_side_fraction'):
        load_near_camera_detector_config(path)


@pytest.mark.parametrize('offset', [-1, float('nan'), True])
def test_half_inner_offset_profile_rejects_invalid_values(tmp_path, offset):
    data = yaml.safe_load(Path('configs/near_camera.white_board.yaml').read_text())
    assert data['half_clamped_inner_offset_px'] == 16
    data['half_clamped_inner_offset_px'] = offset
    path = tmp_path / 'profile.yaml'
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match='half_clamped_inner_offset_px'):
        load_near_camera_detector_config(path)


@pytest.mark.parametrize('rectangles', [
    [((700, 610), (950, 860))],  # Fully behind the actual tip line.
    [((350, 480), (600, 730))],  # Crosses only the line's extension.
    [((700, 280), (950, 530)), ((700, 690), (950, 940))],  # Two distinct bodies.
])
def test_near_image_without_one_real_tip_straddling_contour_never_requests_adjustment(monkeypatch, rectangles):
    from test_half_clamped_cargo import flow_with_half
    result = detect_with_tips(monkeypatch, rectangles)
    result = replace(result, captured_timestamp_ns=300_000_000, published_timestamp_ns=650_000_000)
    assert result.targets and not any(t.half_clamped for t in result.targets)
    flow = flow_with_half()
    flow._latest_near_observation = result
    # A close-looking main-camera detection is not half-clamp evidence.
    from rescue_vision.geometry.types import GroundPoint
    from test_match import observation, snapshot
    flow._latest_perception = snapshot(1, 700_000_000,
        observation(1, 700_000_000, GroundPoint(155, 0), target_class=G))
    assert flow._maybe_adjust_half_clamped(700_000_000) is None
    assert not flow._near_adjust_used
