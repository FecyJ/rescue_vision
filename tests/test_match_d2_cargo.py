"""D2 后安全区地毯误检不能打断投放及退出。"""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchSequence, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.mission import SafetySignals
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample
from test_half_clamped_cargo import half_observation
from test_near_gripper_control import G, K, O, B, near


def delivery_sequence(*, checks_enabled: bool = True) -> MatchSequence:
    seq = MatchSequence.from_app_config(load_runtime_config('configs/runtime.match.yaml'))
    seq.config = replace(seq.config, grasp_load_violation_checks_enabled=checks_enabled)
    seq._started = True
    seq._transport_count = 1
    seq._transport_target_classes = (G,)
    seq._cargo_capture_floor_ns = 0
    seq._fallback_field_position = FieldPoint(-130, 815)
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = 'stopping_before_d2_opening'
    return seq


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
def test_delayed_carpet_and_half_cargo_cannot_interrupt_delivery_or_exit(poll_ms, delay_ms, period_ms):
    seq = delivery_sequence()
    distance = speed = angular = 0.0
    heading = math.pi / 2
    latest = None
    forward_ms = reverse_ms = None
    for ms in range(0, 8001, poll_ms):
        now = ms * 1_000_000
        distance += speed * poll_ms / 1000
        heading += angular * poll_ms / 1000
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now,
                count=10000 + round(distance * 10000), gyro=round(angular * 1e6)))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            capture = ms-delay_ms
            # Red carpet produces a false orange component; it flickers with
            # half-clamp evidence and apparently legal extra cargo.
            variant = (capture // period_ms) % 3
            latest = (near(ms, (G,O), capture_ms=capture) if variant == 0 else
                      half_observation(ms, (G,), K, capture_ms=capture) if variant == 1 else
                      near(ms, (G,K), capture_ms=capture))
        decision = seq.step(now, perception=None, near_observation=latest,
            heading_rad=heading, cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.MISGRASP_BACKUP,
                                      MatchState.NEAR_CARGO_ADJUST}
        speed, angular = decision.linear_velocity_m_s, decision.angular_velocity_rad_s
        if speed > 0:
            forward_ms = forward_ms or ms
        if speed < 0:
            reverse_ms = reverse_ms or ms
            assert decision.state is MatchState.RETURN_BACKUP
            assert decision.gripper_posture is GripperPosture.OPEN
        if decision.state is MatchState.SEARCH_CLUSTER:
            assert forward_ms is not None and reverse_ms is not None
            assert seq._transport_count == 2
            assert seq.carried_target_count == 0
            assert seq._near_cargo_checks_enabled()
            return
        assert seq._transport_target_classes == (G,)
        assert seq.near_cargo_diagnostic(now) == 'check_phase=disabled_after_d2'
    pytest.fail(f'Delivery did not finish: {decision.reason}; {seq.safe_zone_diagnostic(None)}')


@pytest.mark.parametrize('phase', ['align_d1_line', 'stopping_before_calibration', 'align_d2_line', 'forward_d2_line'])
@pytest.mark.parametrize('colors', [(G,O), (G,B)])
@pytest.mark.parametrize('checks_enabled', [True, False])
def test_before_d2_rejects_cargo_according_to_load_switch(phase, colors, checks_enabled):
    seq = delivery_sequence(checks_enabled=checks_enabled)
    seq._safe_zone_phase = phase
    seq.state = MatchState.TRANSPORT_FORWARD
    decision = seq.step(500_000_000, perception=None, near_observation=near(500, colors),
        heading_rad=math.pi/2, cumulative_distance_m=0)
    if checks_enabled or B in colors:
        assert decision.state is MatchState.MISGRASP_OPEN
        assert 'near_cargo_' in decision.reason
    else:
        assert decision.state is MatchState.TRANSPORT_FORWARD
        assert seq._transport_target_classes == colors


@pytest.mark.parametrize('flag', ['external_stop_requested', 'safety_accident', 'lost_control'])
def test_direct_safety_still_stops_after_d2(flag):
    seq = delivery_sequence()
    now = 500_000_000
    decision = seq.step(now, perception=None, near_observation=near(500, (G,O)),
        heading_rad=math.pi/2, cumulative_distance_m=0,
        safety=replace(SafetySignals.nominal(now), **{flag: True}))
    assert decision.state is MatchState.TERMINAL_STOP
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0


@pytest.mark.parametrize('invalid', ['moving', 'invalid_telemetry', 'telemetry_gap'])
def test_after_d2_still_requires_real_stop_and_valid_control_state(invalid):
    seq = delivery_sequence()
    for ms in range(0, 301, 10):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000,
            gyro=300000 if invalid == 'moving' else 0,
            flags=SensorFlags(0) if invalid == 'invalid_telemetry' else None))
    now_ms = 700 if invalid == 'telemetry_gap' else 300
    decision = seq.step(now_ms * 1_000_000, perception=None,
        near_observation=near(now_ms, (G,O)), heading_rad=math.pi/2,
        cumulative_distance_m=0)
    assert decision.state is MatchState.TRANSPORT_RELEASE
    assert seq._safe_zone_phase == 'stopping_before_d2_opening'
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert decision.gripper_posture is GripperPosture.CLOSED


def test_before_d2_old_capture_cannot_trigger_recovery():
    seq = delivery_sequence()
    seq._safe_zone_phase = 'forward_d2_line'
    seq._cargo_capture_floor_ns = 500_000_000
    seq._latest_near_observation = near(800, (G,O), capture_ms=400)
    assert seq._near_cargo_conflict(800_000_000) is None


@pytest.mark.parametrize('checks_enabled', [True, False])
def test_new_grasp_restores_half_clamp_and_respects_mixed_cargo_switch(checks_enabled):
    seq = delivery_sequence(checks_enabled=checks_enabled)
    seq.state = MatchState.RETURN_BACKUP
    seq._safe_zone_phase = 'idle'
    seq._latest_near_observation = half_observation(500)
    assert seq._maybe_adjust_half_clamped(500_000_000) is None
    seq._finish_safe_zone_exit(500_000_000)
    seq._decision(600_000_000, 0, 0, 'new_close', posture=GripperPosture.CLOSED)
    seq._latest_near_observation = near(800, (G,O))
    assert seq._near_cargo_conflict(800_000_000) == (
        'near_cargo_injured_mixed_or_multiple' if checks_enabled else None)
    seq._latest_near_observation = half_observation(800)
    assert seq._maybe_adjust_half_clamped(800_000_000).state is MatchState.NEAR_CARGO_ADJUST
