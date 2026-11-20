"""All near detection and consumers share measured wheel-speed admission."""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import (
    near_cargo_violation, observe_near_cargo,
)
from rescue_vision.config import load_runtime_config
from rescue_vision.perception.near_camera_worker import near_detection_allowed
from test_gripper_width_sequence import motion_sample, sequence, start
from test_match_d2_cargo import delivery_sequence, PRE_D2_PHASES
from test_near_field_grasp import selector, target
from test_near_gripper_control import near, G, K, O, B, State


def interrupt(observation, speeds, threshold=.02, *, first=False):
    if not near_detection_allowed(speeds, threshold):
        return None
    return near_cargo_violation(
        observe_near_cargo(observation), first_delivery=first, capacity=3,
        load_violation_checks_enabled=True,
    )


@pytest.mark.parametrize('speeds,allowed', [
    ((0., 0.), True), ((.019, -.019), True), ((.02, 0.), False),
    ((-.02, -.02), False), ((.03, -.03), False), ((0., .6), False),
    ((None, 0.), False), ((None, None), False), ((math.nan, 0.), False),
])
def test_capacity_interrupt_uses_both_absolute_measured_wheel_speeds(speeds, allowed):
    obs = near(500, (G,K,K,K))
    assert interrupt(obs, speeds) == ('near_cargo_capacity_exceeded:4>3' if allowed else None)
    # Planning/load legality must not accept excess cargo merely because it is moving.
    assert near_cargo_violation(observe_near_cargo(obs), first_delivery=False,
                               capacity=3) == 'near_cargo_capacity_exceeded:4>3'


@pytest.mark.parametrize('phase', PRE_D2_PHASES + ['new_detection_phase'])
def test_capacity_speed_limit_is_independent_of_detection_phase(phase):
    seq = delivery_sequence()
    seq.config = replace(seq.config, near_detection_max_wheel_speed_m_s=.02)
    seq._safe_zone_phase = phase
    seq._latest_near_observation = near(500, (G,K,K,K))
    seq._latest_speed_feedback = (.03, -.03)
    seq.near_detection_gate.observe_speed(500_000_000, (.03,-.03), .02)
    assert seq._near_cargo_conflict(500_000_000) is None
    assert seq._transport_target_classes == (G,)
    seq.config = replace(seq.config, near_detection_max_wheel_speed_m_s=.04)
    seq.near_detection_gate.observe_speed(505_000_000, (.03,-.03), .04)
    assert seq._near_cargo_conflict(505_000_000) is None
    seq._latest_near_observation = near(505, (G,K,K,K))
    assert seq._near_cargo_conflict(505_000_000) == 'near_cargo_capacity_exceeded:4>3'
    assert 'near_detection_max_wheel_speed_m_s=0.04' in seq.near_cargo_diagnostic(505_000_000)


@pytest.mark.parametrize('colors,first,reason', [
    ((G,K,K,B), False, 'near_cargo_blue_danger'),
    ((G,O), False, 'near_cargo_injured_mixed_or_multiple'),
    ((G,G), True, 'near_cargo_first_delivery_requires_single_green'),
])
def test_all_violation_reasons_pause_at_high_speed_and_resume_at_low_speed(colors, first, reason):
    assert interrupt(near(500, colors), (.6, .6), first=first) is None
    assert interrupt(near(500, colors), (.01, -.01), first=first) == reason


def incident_observation(now_ms, capture_ms):
    obs = near(now_ms, (G,K,K), capture_ms=capture_ms)
    return replace(obs, single_supply_area_px=(210000.,40792.), targets=tuple(
        replace(t, visible_area_px=191570. if t.appearance_class is G else 108156./2,
                quality=('roi_clipped',) if t.appearance_class is G
                else ('roi_clipped','occluded_or_irregular')) for t in obs.targets))


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
def test_delayed_incident_area_keeps_transport_closed_after_braking(
    poll_ms, delay_ms, period_ms,
):
    seq = delivery_sequence()
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = 'forward_d2_line'
    seq._transport_target_classes = (G,K,K)
    seq._transport_forward_base_distance_m = 0.
    seq._transport_forward_distance_m = 5.
    seq._d2_line_heading_rad = math.pi/2
    seq.config = replace(seq.config, green_max_age_ms=1200, near_detection_max_wheel_speed_m_s=.02)
    obs = None
    progressed = False
    for ms in range(0, 1801, poll_ms):
        now = ms * 1_000_000
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now, count=10000+ms*4))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            obs = incident_observation(ms, ms-delay_ms)
            # Unrelated outside objects blink without becoming carried cargo.
            if (ms-delay_ms)//period_ms % 2:
                outside = near(ms, (O,B), inside=False, capture_ms=ms-delay_ms)
                obs = replace(obs, targets=obs.targets+outside.targets)
        decision = seq.step(now, perception=None, near_observation=obs,
            heading_rad=math.pi/2, cumulative_distance_m=ms*.0004,
            left_speed_feedback_m_s=.4, right_speed_feedback_m_s=.4)
        assert decision.state is MatchState.TRANSPORT_FORWARD
        assert decision.gripper_posture is GripperPosture.CLOSED
        progressed |= decision.linear_velocity_m_s > 0 and obs is not None
        assert seq._transport_target_classes == (G,K,K)
    assert progressed
    assert 'check_phase=disabled_by_speed' in seq.near_cargo_diagnostic(now)
    # Falling speed must not release on the last high-speed image.
    decision = seq.step(now+poll_ms*1_000_000, perception=None, near_observation=obs,
        heading_rad=math.pi/2, cumulative_distance_m=.72,
        left_speed_feedback_m_s=.01, right_speed_feedback_m_s=-.01)
    assert decision.state is MatchState.TRANSPORT_FORWARD
    assert decision.gripper_posture is GripperPosture.CLOSED
    capture_ms = 1800+2*poll_ms
    for ms in range(capture_ms, capture_ms+delay_ms+poll_ms, poll_ms):
        seq.observe_grasp_motion(motion_sample(ms*1_000_000))
        new_obs = incident_observation(ms, capture_ms) if ms >= capture_ms+delay_ms else obs
        decision = seq.step(ms*1_000_000, perception=None, near_observation=new_obs,
            heading_rad=math.pi/2, cumulative_distance_m=.72,
            left_speed_feedback_m_s=.01, right_speed_feedback_m_s=-.01)
        if ms < capture_ms+delay_ms:
            assert decision.state is MatchState.TRANSPORT_FORWARD
    # Historical black ratio 2.651 is below the new three-black boundary 2.8.
    assert decision.state is MatchState.TRANSPORT_FORWARD
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert seq._transport_target_classes == (G,K,K)


def test_stale_overcount_does_not_become_interrupt_at_low_speed():
    seq = delivery_sequence()
    seq._safe_zone_phase = 'forward_d2_line'
    seq._latest_speed_feedback = (0., 0.)
    seq._latest_near_observation = incident_observation(500, 0)
    seq._cargo_capture_floor_ns = 100_000_000
    assert seq._near_cargo_conflict(500_000_000) is None


def test_pickup_post_close_uses_same_speed_limit():
    seq = sequence(near_camera_control=True)
    plan = selector().select((target(),)).plan
    start(seq, plan)
    distance = plan.forward_distance_mm / 1000
    seq.step(190_000_000, None, cumulative_distance_m=distance)
    seq.step(200_000_000, None, cumulative_distance_m=distance, near_observation=near(200))
    for ms in range(210,401,10):
        seq.observe_motion(motion_sample(ms*1_000_000))
    seq.step(400_000_000, None, cumulative_distance_m=distance, near_observation=near(400))
    high = seq.step(600_000_000, None, cumulative_distance_m=distance,
        near_observation=near(600, (G,K,K,K)), wheel_speeds_m_s=(.03,-.03))
    assert 'capacity_exceeded' not in high.reason
    seq.state = State.VERIFY_CARGO
    low = seq.step(610_000_000, None, cumulative_distance_m=distance,
        near_observation=near(610, (G,K,K,K)), wheel_speeds_m_s=(.01,-.01))
    assert low.state is State.ABORTED
    assert 'capacity_exceeded' in low.reason


@pytest.mark.parametrize('filename', sorted(Path('configs').glob('runtime.*.yaml')))
def test_runtime_profiles_load_capacity_interrupt_speed(filename):
    expected = yaml.safe_load(filename.read_text())['match']['near_detection_max_wheel_speed_m_s']
    assert load_runtime_config(filename).match.near_detection_max_wheel_speed_m_s == expected


@pytest.mark.parametrize('value', [0., -.01, math.nan, math.inf, True])
def test_capacity_interrupt_speed_rejects_invalid_values(value):
    cfg = load_runtime_config('configs/runtime.match.yaml').match
    with pytest.raises(ValueError, match='near_detection_max_wheel_speed_m_s'):
        replace(cfg, near_detection_max_wheel_speed_m_s=value)


@pytest.mark.parametrize('value', [.075, None])
def test_yaml_loads_custom_speed_or_default_when_omitted(tmp_path, value):
    data = yaml.safe_load(Path('configs/runtime.example.yaml').read_text())
    key = 'near_detection_max_wheel_speed_m_s'
    if value is None:
        data['match'].pop(key)
    else:
        data['match'][key] = value
    path = tmp_path/'runtime.yaml'
    path.write_text(yaml.safe_dump(data))
    assert load_runtime_config(path).match.near_detection_max_wheel_speed_m_s == (
        .02 if value is None else value)


@pytest.mark.parametrize('filename', ['runtime.match.yaml', 'runtime.jetson.match.yaml'])
def test_formal_profiles_allow_near_cargo_recovery_en_route(filename):
    config = load_runtime_config(Path('configs') / filename)
    assert config.build_match_sequence().config.suspend_near_cargo_recovery_en_route is False


@pytest.mark.parametrize('value, expected', [(False, False), (True, True), (None, True)])
def test_yaml_loads_en_route_recovery_switch_or_defaults_to_suspension(tmp_path, value, expected):
    data = yaml.safe_load(Path('configs/runtime.match.yaml').read_text())
    key = 'suspend_near_cargo_recovery_en_route'
    if value is None:
        data['match'].pop(key)
    else:
        data['match'][key] = value
    path = tmp_path / 'runtime.yaml'
    path.write_text(yaml.safe_dump(data))
    assert load_runtime_config(path).match.suspend_near_cargo_recovery_en_route is expected
