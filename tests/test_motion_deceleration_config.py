"""Global/phase deceleration must drive both action planning and wheel ramps."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.match import MatchSequence, MatchState
from rescue_vision.app.match_nb import MatchNBSequence
from rescue_vision.config import load_runtime_config
from test_gripper_width_sequence import motion_sample
from test_motion import FakeCarChannel


@pytest.mark.parametrize('name', ['match', 'match_nb', 'cc', 'strategy', 'example'])
def test_shipped_profiles_inherit_global_deceleration(name):
    motion = load_runtime_config(f'configs/runtime.{name}.yaml').motion
    assert motion.action_profile.linear_deceleration_m_s2 == pytest.approx(motion.max_linear_deceleration_m_s2)
    assert motion.action_profile.angular_deceleration_rad_s2 == pytest.approx(motion.max_angular_deceleration_rad_s2)
    changed = replace(motion, max_linear_deceleration_m_s2=3.5,
                      max_angular_deceleration_rad_s2=12.0)
    assert changed.action_profile.linear_deceleration_m_s2 == 3.5
    assert changed.action_profile.angular_deceleration_rad_s2 == 12.0


@pytest.mark.parametrize('key', ['linear_deceleration_m_s2', 'angular_deceleration_rad_s2'])
def test_profile_rejects_duplicate_deceleration_configuration(tmp_path, key):
    data = yaml.safe_load(Path('configs/runtime.match.yaml').read_text())
    data['motion']['action_profile'][key] = 1.5
    path = tmp_path / 'obsolete.yaml'
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=key):
        load_runtime_config(path)


@pytest.mark.parametrize('phase,linear,angular', [
    ('opening', 6.0, 50.0), ('relocate', 4.0, 34.0425531915),
    ('delivery', 4.0, 34.0425531915),
    ('delivery_partial', 4.0, 50.0),
])
def test_action_prediction_and_applied_ramp_use_same_phase_limits(phase, linear, angular):
    config = load_runtime_config('configs/runtime.match.yaml')
    config = replace(config, motion=replace(config.motion,
        max_linear_deceleration_m_s2=6.0, max_angular_deceleration_rad_s2=50.0))
    if phase == 'delivery_partial':
        config = replace(config, match=replace(config.match,
            safe_zone_d2_to_final_max_angular_deceleration_rad_s2=None))
    flow = MatchSequence.from_app_config(config)
    flow.state = {'opening': MatchState.OPENING_SEQUENCE,
                  'relocate': MatchState.RELOCATE_FORWARD,
                  'delivery': MatchState.TRANSPORT_FORWARD,
                  'delivery_partial': MatchState.TRANSPORT_FORWARD}[phase]
    flow._safe_zone_phase = 'forward_final_closed' if phase.startswith('delivery') else 'idle'
    flow._latest_heading_rad = 0.0
    flow._latest_cumulative_distance_m = 0.0
    flow._latest_speed_feedback = (1.0, 1.0)
    flow.observe_grasp_motion(motion_sample(100_000_000, count=1000))
    command = flow._noncontact_motion(100_000_000, 'test_forward', target=0.5, speed=1.0)
    assert command.braking_distance == pytest.approx(0.08 + 1.0 / (2 * linear))
    profile = flow._noncontact_controller.profile
    assert profile.linear_deceleration_m_s2 == pytest.approx(linear)
    assert profile.angular_deceleration_rad_s2 == pytest.approx(angular)
    ramp = flow.motion_acceleration_limits
    controller = config.motion.build_controller(FakeCarChannel())
    controller.set_acceleration_limits(
        linear_acceleration_m_s2=ramp.linear_acceleration_m_s2,
        linear_deceleration_m_s2=ramp.linear_deceleration_m_s2,
        angular_acceleration_rad_s2=ramp.angular_acceleration_rad_s2,
        angular_deceleration_rad_s2=ramp.angular_deceleration_rad_s2)
    assert controller.acceleration_limits.linear_deceleration_m_s2 == pytest.approx(linear)
    assert controller.acceleration_limits.angular_deceleration_rad_s2 == pytest.approx(angular)
    flow._finish_noncontact()
    flow.state = MatchState.SEARCH_CLUSTER
    flow._safe_zone_phase = 'idle'
    assert flow.motion_acceleration_limits is None


def test_nb_and_near_pickup_share_resolved_runtime_profile():
    config = load_runtime_config('configs/runtime.match_nb.yaml')
    flow = MatchNBSequence.from_app_config(config)
    from test_match_nb import start_nb
    start_nb(flow)
    assert flow.motion_acceleration_limits.linear_deceleration_m_s2 == 6.0
    assert flow.motion_acceleration_limits.angular_deceleration_rad_s2 == 20.0
    assert flow._near_field_pickup.alignment_motion_profile == config.motion.action_profile


@pytest.mark.parametrize('poll_ms,frame_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
def test_d1_turn_uses_global_braking_and_advances_with_slow_perception(poll_ms, frame_ms, delay_ms):
    from collections import deque
    import math
    from rescue_vision.geometry.types import FieldPoint, GroundPoint
    from test_match import observation, snapshot

    config = load_runtime_config('configs/runtime.match.yaml')
    config = replace(config, motion=replace(config.motion,
        max_linear_deceleration_m_s2=6.0, max_angular_deceleration_rad_s2=50.0))
    flow = MatchSequence.from_app_config(config)
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    flow._safe_zone_phase = 'align_d1_line'
    flow._fallback_field_position = FieldPoint(-400, -400)
    flow._latest_cumulative_distance_m = 0.0
    flow._latest_heading_rad = 0.0
    heading, angular, applied = 0.0, 0.0, 0.0
    commands = deque()
    snapshots = deque()
    saw_brake = False
    for ms in range(0, 2500, poll_ms):
        now = ms * 1_000_000
        while commands and commands[0][0] <= ms:
            _, applied = commands.popleft()
        slope = (config.motion.max_angular_deceleration_rad_s2
                 if abs(applied) < abs(angular) else config.motion.max_angular_acceleration_rad_s2)
        angular += max(-slope * poll_ms / 1000, min(slope * poll_ms / 1000, applied - angular))
        heading += angular * poll_ms / 1000
        flow._latest_heading_rad = heading
        flow._latest_speed_feedback = (-angular * 0.235 / 2, angular * 0.235 / 2)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now, count=round(abs(heading) * 7000),
                                                   gyro=round(-angular * 1e6)))
        if ms % frame_ms == 0:
            members = ((observation(ms, now, GroundPoint(800, 300)),) if (ms // frame_ms) % 2 else ())
            snapshots.append((ms + delay_ms, snapshot(ms, now, *members)))
        while snapshots and snapshots[0][0] <= ms:
            _, flow._latest_perception = snapshots.popleft()
        decision = flow._step_align_red_zone(now, None, heading, 0.0)
        if flow._noncontact_controller is not None:
            assert flow._noncontact_controller.profile.angular_deceleration_rad_s2 == 50.0
            assert flow.motion_acceleration_limits.angular_deceleration_rad_s2 == 50.0
        commands.append((ms + 80, decision.angular_velocity_rad_s))
        saw_brake |= decision.angular_velocity_rad_s == 0 and abs(angular) > 0.1
        if flow.state is MatchState.TRANSPORT_FORWARD:
            assert ms < 2000
            forward = flow._step_transport_forward(now + 60_000_000, 0.0)
            assert forward.linear_velocity_m_s > 0
            assert saw_brake
            return
    pytest.fail(f'D1 did not advance: {decision.reason}')
