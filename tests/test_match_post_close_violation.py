"""D2 前检查机械合爪后新图，越过 D1 不豁免，D2 后暂停。"""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint
from test_gripper_width_sequence import motion_sample
from test_match_d2_cargo import delivery_sequence
from test_near_gripper_control import B, G, K, O, near


def close_after_grasp(*, beyond_d1=False):
    seq = delivery_sequence()
    seq._transport_target_classes = (O,)
    seq._fallback_field_position = FieldPoint(-130, 590 if beyond_d1 else -600)
    seq._latest_heading_rad = math.pi / 2
    seq._latest_cumulative_distance_m = 0.0
    seq._decision(0, 0, 0, 'grasp_open', posture=GripperPosture.OPEN)
    decision = seq._start_safe_zone_transport(100_000_000,
        transport_opened=False, posture=GripperPosture.CLOSED, reason='grasp_complete')
    assert decision.reason == ('gripper_closed_already_beyond_d1_start_calibration' if beyond_d1 else 'grasp_complete')
    assert seq._safe_zone_phase == ('stopping_before_calibration' if beyond_d1 else 'align_d1_line')
    assert seq._near_gripper_closed_floor_ns == 100_000_000 + seq._gripper_full_travel_time_ns
    return seq


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250), (10,600,400)])
@pytest.mark.parametrize('beyond_d1', [False, True])
@pytest.mark.parametrize('classes,reason', [
    ((O,G), 'near_cargo_injured_mixed_or_multiple'),
    ((O,K), 'near_cargo_injured_mixed_or_multiple'),
    ((O,B), 'near_cargo_blue_danger'),
])
def test_delayed_post_close_violation_before_d2_interrupts_transport(
        poll_ms, delay_ms, period_ms, classes, reason, beyond_d1):
    seq = close_after_grasp(beyond_d1=beyond_d1)
    latest = near(100, classes, capture_ms=0)
    distance = speed = angular = 0.0
    heading = math.pi / 2
    pending = []
    floor_ms = seq._near_gripper_closed_floor_ns / 1_000_000
    bound_ms = math.ceil(floor_ms / period_ms) * period_ms + delay_ms + poll_ms
    for ms in range(100, bound_ms + poll_ms, poll_ms):
        now = ms * 1_000_000
        distance += speed * poll_ms / 1000
        heading += angular * poll_ms / 1000
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now,
                count=10000 + round(distance * 10000), gyro=round(angular * 1e6)))
        if ms % period_ms == 0:
            ready_ms = ms + delay_ms
            observation = near(ready_ms, classes, capture_ms=ms)
            # Peripheral flicker cannot clear or become closed cargo.
            if ms // period_ms % 2:
                outside = near(ready_ms, (B,K), inside=False, enclosed=False, capture_ms=ms)
                observation = replace(observation, targets=observation.targets + outside.targets)
            pending.append((ready_ms, observation))
        while pending and pending[0][0] <= ms:
            _, latest = pending.pop(0)
        decision = seq.step(now, perception=None, near_observation=latest,
            heading_rad=heading, cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        if decision.state is MatchState.MISGRASP_OPEN:
            assert reason in decision.reason
            assert latest.captured_timestamp_ns >= floor_ms * 1_000_000
            assert ms <= bound_ms
            assert decision.gripper_posture is GripperPosture.OPEN
            assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
            return
        assert latest.captured_timestamp_ns < floor_ms * 1_000_000
        assert seq._transport_target_classes == (O,)
        diagnostic = seq.near_cargo_diagnostic(now)
        assert 'check_phase=post_close' in diagnostic
        assert 'capture_age_ms=' in diagnostic and 'result_age_ms=' in diagnostic
        assert 'gripper_closed_floor_ns=' in diagnostic
        speed, angular = decision.linear_velocity_m_s, decision.angular_velocity_rad_s
    pytest.fail(f'Post-close violation was skipped: {decision.reason}')


def test_legal_post_close_frame_does_not_disable_later_mixed_cargo_check():
    seq = close_after_grasp()
    seq._latest_near_observation = near(500, (O,))
    assert seq._near_cargo_conflict(500_000_000) is None
    # A delayed green component is still checked after an earlier legal frame.
    seq._latest_near_observation = near(900, (O,G), capture_ms=550)
    assert seq._near_cargo_conflict(900_000_000) == 'near_cargo_injured_mixed_or_multiple'


@pytest.mark.parametrize('capture_ms', [0,199])
def test_pre_close_capture_published_after_close_cannot_trigger_violation(capture_ms):
    seq = close_after_grasp()
    seq._latest_near_observation = near(800, (O,G), capture_ms=capture_ms)
    assert seq._near_cargo_conflict(800_000_000) is None
    assert seq._transport_target_classes == (O,)


def test_stale_post_close_frame_cannot_trigger_violation():
    seq = close_after_grasp()
    now_ms = 200 + seq.config.green_max_age_ms + 1
    seq._latest_near_observation = near(now_ms, (O,G), capture_ms=200)
    assert seq._near_cargo_conflict(round(now_ms * 1_000_000)) is None


def test_delivery_reclose_stays_paused_until_cargo_checks_resume():
    seq = close_after_grasp()
    seq._safe_zone_phase = 'closing_before_final_forward'
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._decision(400_000_000, 0, 0, 'd2_open', posture=GripperPosture.OPEN)
    seq._latest_near_observation = near(450, (O,G))
    assert seq._near_cargo_conflict(450_000_000) is None
    seq._decision(500_000_000, 0, 0, 'd2_reclose', posture=GripperPosture.CLOSED)
    floor = seq._near_gripper_closed_floor_ns
    seq._latest_near_observation = near(1000, (O,G), capture_ms=599)
    assert seq._near_cargo_conflict(1_000_000_000) is None
    # Repeated CLOSED commands do not rewrite the sampling floor.
    seq._decision(1_000_000_000, 0, 0, 'closed_forward', posture=GripperPosture.CLOSED)
    assert seq._near_gripper_closed_floor_ns == floor
    seq._latest_near_observation = near(1010, (O,G), capture_ms=600)
    assert seq._near_cargo_conflict(1_010_000_000) is None
    assert 'check_phase=disabled_after_d2' in seq.near_cargo_diagnostic(1_010_000_000)
    seq._safe_zone_phase = 'align_d1_line'
    assert seq._near_cargo_conflict(1_010_000_000) == 'near_cargo_injured_mixed_or_multiple'


@pytest.mark.parametrize('checks_enabled,classes,expected', [
    (True,(O,G),'near_cargo_injured_mixed_or_multiple'),
    (False,(O,G),None),
    (False,(O,B),'near_cargo_blue_danger'),
])
def test_before_d1_violation_uses_load_switch_and_checks_blue(checks_enabled, classes, expected):
    seq = close_after_grasp()
    seq.config = replace(seq.config, grasp_load_violation_checks_enabled=checks_enabled)
    seq._latest_near_observation = near(500, classes)
    assert seq._near_cargo_conflict(500_000_000) == expected
    assert seq._transport_target_classes == ((O,) if expected else classes)


def test_before_d1_mixed_cargo_recovery_advances_to_nonzero_retreat():
    seq = close_after_grasp()
    distance = speed = 0.0
    for ms in range(200, 1501, 10):
        now = ms * 1_000_000
        distance += speed * .01
        seq.observe_grasp_motion(motion_sample(now, count=10000 + round(distance * 10000)))
        observation = near(ms, (O,G), capture_ms=200)
        decision = seq.step(now, perception=None, near_observation=observation,
            heading_rad=math.pi/2, cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        speed = decision.linear_velocity_m_s
        if speed < 0:
            assert decision.state is MatchState.MISGRASP_OPEN
            assert seq._misgrasp_recheck_phase == "move"
            assert decision.gripper_posture is GripperPosture.OPEN
            assert decision.gripper_angles_deg == seq._near_adjust_half_open_angles_deg
            assert seq._transport_target_classes == (O,)
            assert ms <= 500
            return
    pytest.fail(f'Mixed cargo recovery did not retreat: {decision.reason}')


@pytest.mark.parametrize('classes,reason', [
    ((O,G), 'near_cargo_injured_mixed_or_multiple'),
    ((O,B), 'near_cargo_blue_danger'),
    ((O,O), 'near_cargo_injured_mixed_or_multiple'),
])
def test_grasp_beyond_d1_checks_post_close_cargo(classes, reason):
    seq = close_after_grasp(beyond_d1=True)
    seq._latest_near_observation = near(500, classes)
    assert seq._near_cargo_conflict(500_000_000) == reason
    assert seq._transport_target_classes == (O,)
    assert 'check_phase=post_close' in seq.near_cargo_diagnostic(500_000_000)
