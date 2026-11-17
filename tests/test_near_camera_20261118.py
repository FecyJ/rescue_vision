"""Reconstruct measured silhouettes; full photo replay stays local, not in CI."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from rescue_vision.app.near_gripper import has_usable_blue_half, observe_near_cargo
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from rescue_vision.perception.types import TargetClass


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / 'manual_tests/fixtures/near_camera_20261118.json').read_text())
SCENES = FIXTURE['scenes']


def historical_profile():
    profile = load_near_camera_detector_config(ROOT / 'configs/near_camera.white_board.yaml')
    return replace(profile, **{
        key: tuple(tuple(point) for point in points)
        for key, points in FIXTURE['installation_geometry'].items()
    })


def reconstruct(scene):
    hsv = np.full((616, 820, 3), (73, 20, 145), np.uint8)
    for side, polygons in enumerate(scene['arms']):
        for polygon in polygons:
            cv2.fillPoly(hsv, [np.int32(polygon)], (110, 15, 80 if side == 0 else 110))
    for shape in scene['shapes']:
        cv2.fillPoly(hsv, [np.int32(shape['contour'])], tuple(shape['hsv']))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


@pytest.mark.parametrize('scene', SCENES, ids=lambda scene: scene['filename'].split('_')[0])
def test_measured_single_load_contact_and_half_clamp_silhouettes(scene):
    profile = historical_profile()
    result = NearCameraDetector(profile).detect(CameraFrame(7, 123456, reconstruct(scene)))
    counted = Counter(t.appearance_class.value for t in result.targets)
    assert [counted[kind.value] for kind in TargetClass] == scene['counts']
    assert {t.appearance_class.value for t in result.targets if t.half_clamped} == set(scene['half_clamped_classes'])
    assert all(t.instances_resolved for t in result.targets)
    assert all(not (set(t.quality) - {'roi_clipped'}) for t in result.targets)
    assert result.captured_timestamp_ns == 123456
    if scene['filename'].startswith('000030_'):
        assert Counter(observe_near_cargo(result).classes)[TargetClass.BLACK_CORE] == 2
    if scene['filename'].startswith('000036_'):
        assert result.left_tip is None  # Arm/object contact is not a visible tip.
        assert result.right_tip is not None
        assert result.half_clamp_boundary is not None
        assert result.half_clamp_boundary[1] == result.right_tip.point
        blue, = result.targets
        assert blue.half_clamp_boundary_source == 'occluded_arm_ends'
        assert has_usable_blue_half(result)


def test_current_installation_does_not_load_a_mismatched_empty_reference():
    profile = load_near_camera_detector_config(ROOT / 'configs/near_camera.white_board.yaml')
    assert profile.empty_reference_path is None
    result = NearCameraDetector(profile).detect(CameraFrame(1, 100, np.full((616, 820, 3), 145, np.uint8)))
    assert not result.targets
    assert result.reference_frame_sequence is None
    assert result.half_clamp_boundary is None


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_occluded_blue_photo_geometry_causes_bounded_retreat_with_slow_perception(
        poll_ms, delay_ms, period_ms):
    from rescue_vision.app.match import GripperPosture, MatchState
    from test_gripper_width_sequence import motion_sample
    from test_half_clamped_cargo import flow_with_half
    from test_near_gripper_control import G, O, near

    scene = next(s for s in SCENES if s['filename'].startswith('000036_'))
    detector = NearCameraDetector(historical_profile())
    template = detector.detect(CameraFrame(1, 0, reconstruct(scene)))
    flow = flow_with_half()
    latest = None
    speed = distance = 0.
    started_ms = closed_ms = deadline_ns = None
    retreat_ms = 0
    for ms in range(poll_ms, 6000, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000, count=10000 + round(distance * 10000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            latest = (near(ms, (G,), capture_ms=capture)
                      if closed_ms is not None and capture >= closed_ms + 50 else
                      replace(template, frame_sequence=capture // period_ms + 1,
                              captured_timestamp_ns=capture * 1_000_000,
                              published_timestamp_ns=ms * 1_000_000))
            if capture // period_ms % 2:
                outside = near(ms, (O,), inside=False, enclosed=False, capture_ms=capture)
                latest = replace(latest, targets=latest.targets + outside.targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        if decision.state is MatchState.NEAR_CARGO_ADJUST:
            started_ms = started_ms or ms
            deadline_ns = deadline_ns or flow._near_adjust_deadline_ns
            assert flow._near_adjust_deadline_ns == deadline_ns
            if flow._near_adjust_phase == 'close':
                closed_ms = closed_ms or ms
            if decision.linear_velocity_m_s:
                assert decision.linear_velocity_m_s == -.1
                assert decision.gripper_posture is GripperPosture.OPEN
                retreat_ms += poll_ms
        elif started_ms is not None:
            assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE, decision.reason
            assert decision.gripper_posture is GripperPosture.CLOSED
            assert ms * 1_000_000 < deadline_ns
            assert retreat_ms == pytest.approx(600, abs=poll_ms)
            assert flow._transport_target_classes == (G,)
            break
        speed = decision.linear_velocity_m_s
    else:
        pytest.fail('Occluded blue did not retreat and resume within the attempt deadline')
