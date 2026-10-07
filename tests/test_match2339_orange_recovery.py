"""2339: hue holes and unresolved regrip evidence must not release one orange."""
from __future__ import annotations

from dataclasses import replace

import cv2
import pytest

from rescue_vision.app import GripperPosture, MatchState
from rescue_vision.app.near_gripper import near_cargo_violation, observe_near_cargo
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from test_gripper_width_sequence import motion_sample
from test_half_clamped_cargo import flow_with_half
from test_near_camera_detection import blank, color, observe
from test_near_gripper_control import B, G, O, near


@pytest.mark.parametrize('hue', [6, 7])
def test_saturated_orange_body_does_not_split_into_two_color_islands(hue):
    detector = NearCameraDetector(load_near_camera_detector_config('configs/near_camera.white_board.yaml'))
    image = blank()
    cv2.rectangle(image, (550, 600), (1100, 1100), color(hue), -1)
    # The 2339 body has H=6/7 with H=8/9 patches. The old H>=8
    # mask removes the middle of one object and invents two complete islands.
    cv2.rectangle(image, (550, 600), (750, 1100), color(9), -1)
    cv2.rectangle(image, (900, 600), (1100, 1100), color(9), -1)
    cargo = observe_near_cargo(observe(detector, image))
    assert cargo.classes == (O,) and cargo.count_resolved
    assert near_cargo_violation(cargo, first_delivery=False, capacity=3) is None


def test_red_background_does_not_become_orange():
    detector = NearCameraDetector(load_near_camera_detector_config('configs/near_camera.white_board.yaml'))
    image = blank()
    cv2.rectangle(image, (550, 600), (1100, 1100), color(0), -1)
    assert not any(t.appearance_class is O for t in observe(detector, image).targets)


def verifying_orange():
    flow = flow_with_half()
    flow._transport_target_classes = (O,)
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_used = True
    flow._near_adjust_phase = 'verify'
    flow._near_adjust_phase_ns = flow._cargo_capture_floor_ns = 500_000_000
    flow._near_gripper_closed_floor_ns = 500_000_000
    flow._near_adjust_deadline_ns = 2_000_000_000
    return flow


def uncertain_orange(now_ms, capture_ms):
    observation = near(now_ms, (O,), capture_ms=capture_ms)
    return replace(observation, targets=(replace(observation.targets[0],
        instances_resolved=False, quality=('roi_clipped', 'unresolved_contact')),))


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_regripped_known_orange_advances_with_delayed_uncertain_frames(poll_ms, delay_ms, period_ms):
    flow = verifying_orange()
    latest = near(500, (O,), capture_ms=450)  # Before reclosure, never usable.
    verified_ms = None
    for ms in range(500, 2501, poll_ms):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
        if ms >= 500 + delay_ms and (ms-500-delay_ms) % period_ms == 0:
            latest = uncertain_orange(ms, ms-delay_ms)
            if ms // period_ms % 2:
                outside = near(ms, (B,), inside=False, enclosed=False, capture_ms=ms-delay_ms)
                latest = replace(latest, targets=latest.targets+outside.targets)
        decision = flow.step(ms*1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=0.,
            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.state is not MatchState.MISGRASP_OPEN
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert flow._transport_target_classes == (O,)
        if ms < 500+delay_ms:
            assert decision.state is MatchState.NEAR_CARGO_ADJUST
        if decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE and verified_ms is None:
            verified_ms = ms
            assert 'known_orange_count_uncertain' in decision.reason
            assert flow._near_cargo_count_uncertain
        if decision.linear_velocity_m_s or decision.angular_velocity_rad_s:
            assert verified_ms is not None
            break
    else:
        pytest.fail('Regripped orange did not make bounded transport progress')
    assert verified_ms <= 500+delay_ms+poll_ms
    assert ms < 2000


@pytest.mark.parametrize('at_deadline', [False, True])
def test_fresh_known_orange_is_consumed_before_verify_deadline(at_deadline):
    flow = verifying_orange()
    now = 2000 if at_deadline else 1000
    flow.observe_grasp_motion(motion_sample(now*1_000_000))
    decision = flow.step(now*1_000_000, perception=None,
        near_observation=uncertain_orange(now, now-300),
        heading_rad=0., cumulative_distance_m=0.,
        left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert flow._near_cargo_count_uncertain


@pytest.mark.parametrize('case', ['old', 'missing', 'multiple', 'mixed', 'danger', 'pinched'])
def test_uncertain_regrip_does_not_bypass_actual_rejection(case):
    flow = verifying_orange()
    now = 2000
    observation = uncertain_orange(now, now-300)
    if case == 'old':
        observation = uncertain_orange(now, 450)
    elif case == 'missing':
        observation = None
    elif case in {'multiple', 'mixed', 'danger'}:
        observation = near(now, (O, {'multiple': O, 'mixed': G, 'danger': B}[case]), capture_ms=now-300)
    else:
        observation = near(now, (O,), capture_ms=now-300)
        observation = replace(observation, targets=(replace(observation.targets[0], half_clamped=True),))
    flow.observe_grasp_motion(motion_sample(now*1_000_000))
    decision = flow.step(now*1_000_000, perception=None, near_observation=observation,
        heading_rad=0., cumulative_distance_m=0.,
        left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert decision.gripper_posture is GripperPosture.OPEN


def test_irregular_red_floor_gap_is_not_orange_cargo():
    import numpy as np

    detector = NearCameraDetector(load_near_camera_detector_config('configs/near_camera.white_board.yaml'))
    image = blank()
    # H=6 red-floor gap has no compact cuboid face, despite enough color area.
    gap = np.array(((650, 700), (750, 700), (750, 715),
                    (680, 715), (680, 800), (650, 800)))
    cv2.fillPoly(image, [gap], color(6))
    assert not any(t.appearance_class is O for t in observe(detector, image).targets)
