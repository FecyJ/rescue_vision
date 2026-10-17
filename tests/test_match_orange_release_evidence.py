"""Orange fragments and outside half-clamps must not invent an enclosed mixed load."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import near_cargo_violation, observe_near_cargo
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample
from test_half_clamped_cargo import flow_with_half, half_observation
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize('resolved_count,fragment_count,illegal',
    [(0, 2, False), (0, 4, False), (1, 2, False), (2, 0, True), (2, 2, True)])
def test_only_usable_orange_instances_establish_multiple_injured(resolved_count, fragment_count, illegal):
    observation = near(600, (O,)*(resolved_count+fragment_count))
    observation = replace(observation, targets=tuple(
        t if i < resolved_count else replace(t, instances_resolved=False,
            quality=('unresolved_contact',), component_id=i)
        for i, t in enumerate(observation.targets)))
    reason = near_cargo_violation(observe_near_cargo(observation), first_delivery=False,
                                  capacity=3, expected_classes=(O,))
    assert (reason is not None) is illegal
    if illegal:
        assert 'injured' in reason


@pytest.mark.parametrize('kind', [G, K, B])
def test_unresolved_orange_does_not_hide_a_counted_mixed_class(kind):
    observation = near(600, (O, kind))
    observation = replace(observation, targets=(replace(observation.targets[0],
        instances_resolved=False, quality=('unresolved_contact',)), observation.targets[1]))
    assert near_cargo_violation(observe_near_cargo(observation), first_delivery=False,
                                capacity=3, expected_classes=(O,))


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_delayed_orange_fragments_keep_transport_moving(poll_ms, delay_ms, period_ms):
    flow = flow_with_half()
    flow._transport_target_classes = (O,)
    flow._near_gripper_closed_floor_ns = 0
    latest = None
    speed = distance = 0.
    moved = False
    for ms in range(0, 2700, poll_ms):
        distance += speed*poll_ms/1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000,
                count=10000+round(distance*10000)))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            latest = near(ms, (O, O), capture_ms=ms-delay_ms)
            latest = replace(latest, targets=tuple(replace(t, instances_resolved=False,
                quality=('unresolved_contact',), component_id=i+1) for i, t in enumerate(latest.targets)))
            if ms//period_ms % 2:
                latest = replace(latest, targets=latest.targets+near(ms, (G, B),
                    inside=False, enclosed=False, capture_ms=ms-delay_ms).targets)
        d = flow.step(ms*1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert d.state not in {MatchState.MISGRASP_OPEN, MatchState.NEAR_CARGO_ADJUST}
        assert flow._transport_target_classes == (O,)
        moved |= bool(d.linear_velocity_m_s or d.angular_velocity_rad_s)
        speed = d.linear_velocity_m_s
    assert moved


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_retreat_reclose_with_outside_green_resumes_orange_transport(poll_ms, delay_ms, period_ms):
    flow = flow_with_half()
    flow._transport_target_classes = (O,)
    flow._near_gripper_closed_floor_ns = 0
    latest = None
    speed = distance = 0.
    adjusted = backed = resumed = False
    deadline = None
    for ms in range(0, 6000, poll_ms):
        distance += speed*poll_ms/1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000,
                count=10000+round(distance*10000)))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            latest = half_observation(ms, (O,), G, capture_ms=ms-delay_ms)
            # 20:13 frame1905: orange is unresolved, tiny green is only at the mouth.
            latest = replace(latest, targets=(replace(latest.targets[0], instances_resolved=False,
                quality=('unresolved_contact',)), replace(latest.targets[1],
                    visible_area_px=latest.single_supply_area_px[0]*.074)))
            if ms//period_ms % 2:
                latest = replace(latest, targets=latest.targets+near(ms, (B,),
                    inside=False, enclosed=False, capture_ms=ms-delay_ms).targets)
        d = flow.step(ms*1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert d.state is not MatchState.MISGRASP_OPEN, d.reason
        if d.state is MatchState.NEAR_CARGO_ADJUST:
            adjusted = True
            deadline = deadline or flow._near_adjust_deadline_ns
            assert flow._near_adjust_deadline_ns == deadline
            backed |= d.linear_velocity_m_s < 0
        elif adjusted:
            assert d.gripper_posture is GripperPosture.CLOSED
            resumed |= bool(d.linear_velocity_m_s or d.angular_velocity_rad_s)
            if resumed:
                break
        speed = d.linear_velocity_m_s
    assert adjusted and backed and resumed
    assert flow._transport_target_classes == (O,)


@pytest.mark.parametrize('case', ['old', 'moving', 'invalid_telemetry', 'actual_green', 'actual_blue'])
def test_orange_release_fix_keeps_real_evidence_rejections(case):
    flow = flow_with_half()
    flow._transport_target_classes = (O,)
    flow._near_gripper_closed_floor_ns = 500_000_000
    for ms in range(500, 801, 10):
        sample = motion_sample(ms*1_000_000, count=ms*20 if case == 'moving' else 0,
                               gyro=500000 if case == 'moving' else 0)
        if case == 'invalid_telemetry':
            sample = replace(sample, sensor_flags=SensorFlags(0))
        flow.observe_grasp_motion(sample)
    if case in {'actual_green', 'actual_blue'}:
        observation = near(800, (O, G if case == 'actual_green' else B), capture_ms=650)
    else:
        observation = half_observation(800, (O,), G, capture_ms=450 if case == 'old' else 650)
    d = flow.step(800_000_000, perception=None, near_observation=observation,
        heading_rad=0., cumulative_distance_m=0., left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    if case.startswith('actual_'):
        assert d.state is MatchState.MISGRASP_OPEN
    elif case == 'old':
        assert d.state is not MatchState.NEAR_CARGO_ADJUST
    else:
        assert d.linear_velocity_m_s == 0
        assert d.gripper_posture is GripperPosture.CLOSED


def test_late_illegal_half_during_forward_stops_then_retreats_without_full_release():
    flow = flow_with_half()
    flow._latest_heading_rad = 0.
    flow._transport_target_classes = (O,)
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_used = True
    flow._near_adjust_phase = 'move'
    flow._near_adjust_phase_ns = 700_000_000  # half-open command capture boundary
    flow._near_adjust_distance_m = .03
    flow._near_adjust_heading_rad = 0.
    flow._near_adjust_move_until_ns = 1_200_000_000
    flow._near_adjust_deadline_ns = 3_000_000_000
    flow._near_adjust_observation = half_observation(650, (), O, capture_ms=350)
    # Captured while still closed, published after the forward pulse began.
    flow._latest_near_observation = half_observation(950, (O,), G, capture_ms=650)
    flow._latest_speed_feedback = (0., 0.)
    for ms in range(700, 951, 10):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
    d = flow._step_near_cargo_adjustment(950_000_000)
    assert d.state is MatchState.NEAR_CARGO_ADJUST
    assert d.linear_velocity_m_s == 0
    assert d.gripper_angles_deg == flow._near_adjust_half_open_angles_deg
    assert flow._near_adjust_distance_m < 0
    assert flow._near_adjust_deadline_ns == 3_000_000_000
    move_ns = 950_000_000 + flow._gripper_full_travel_time_ns // 2
    for ns in range(960_000_000, move_ns+10_000_000, 10_000_000):
        flow.observe_grasp_motion(motion_sample(ns))
    d = flow._step_near_cargo_adjustment(move_ns)
    assert d.linear_velocity_m_s < 0
    assert d.gripper_angles_deg == flow._near_adjust_half_open_angles_deg
