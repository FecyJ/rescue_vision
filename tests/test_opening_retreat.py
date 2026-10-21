from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.config.near_field_grasp import NearFieldGraspConfig
from rescue_vision.motion import GripperKinematics
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import sequence, prep, motion_sample, State
from test_near_field_grasp import target, selector, BLUE
from test_target_ground_geometry import config as physical_geometry_config


@pytest.mark.parametrize('side', [-1, 1])
def test_opening_sector_includes_arm_and_arc_but_excludes_far_objects(side):
    kinematics = GripperKinematics()
    tip = kinematics.left_tip_position(20) if side == 1 else kinematics.right_tip_position(20)
    assert kinematics.opening_sweep_distance_mm(tip,
        left_relative_angle_deg=40, right_relative_angle_deg=40) == pytest.approx(0, abs=1e-12)
    inside = replace(tip, x=(tip.x + kinematics.pivot_x_mm)/2,
                     y=(tip.y + side*kinematics.pivot_half_spacing_mm)/2)
    assert kinematics.opening_sweep_distance_mm(inside,
        left_relative_angle_deg=40, right_relative_angle_deg=40) == pytest.approx(0, abs=1e-12)
    assert kinematics.opening_sweep_distance_mm(replace(tip, x=350),
        left_relative_angle_deg=40, right_relative_angle_deg=40) > 150
    assert math.isinf(kinematics.opening_sweep_distance_mm(tip,
        left_relative_angle_deg=0, right_relative_angle_deg=0))


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('distance_m', [.08, .15])
def test_close_side_block_retracts_closed_gripper_by_configured_distance(side, distance_m):
    seq = sequence(opening_retreat_distance_m=distance_m,
                   target_geometry=physical_geometry_config())
    plan = selector().select((target(x=160, y=side*80),)).plan
    decision = seq.step(0, prep(plan), cumulative_distance_m=0)
    assert decision.state is State.OPENING_RETREAT
    assert decision.gripper_angles_deg == seq.closed_angles
    moving = seq.step(10_000_000, None, cumulative_distance_m=0)
    assert moving.linear_velocity_m_s < 0
    assert moving.min_wheel_velocity_m_s == 0
    assert moving.gripper_angles_deg == seq.closed_angles
    stopping = seq.step(200_000_000, None, cumulative_distance_m=-distance_m)
    assert stopping.state is State.OPENING_RETREAT_STOP
    assert stopping.soft_brake and stopping.gripper_angles_deg is None
    # A zero command without encoder/IMU stop evidence cannot open the claws.
    waiting = seq.step(300_000_000, None, cumulative_distance_m=-distance_m)
    assert waiting.state is State.OPENING_RETREAT_STOP
    assert waiting.gripper_angles_deg is None
    assert 'stationary_since_ns=None' in waiting.reason


@pytest.mark.parametrize('poll_ns', [5_000_000, 10_000_000])
@pytest.mark.parametrize('delay_ns,interval_ns', [(300_000_000,250_000_000),(600_000_000,400_000_000)])
@pytest.mark.parametrize('side', [-1, 1])
def test_delayed_side_scene_retreats_reobserves_and_opens_in_bounded_time(poll_ns, delay_ns, interval_ns, side):
    seq = sequence(target_geometry=physical_geometry_config(), max_observation_age_ms=1000,
                   alignment_timeout_ms=1800, forward_speed_m_s=.2)
    distance = 0.0
    pending = []
    prepared = None
    retreats = 0
    was_retreating = False
    stopped_at = None
    opened = None
    for now in range(0, 8_000_000_000, poll_ns):
        seq.observe_motion(motion_sample(now, count=10_000+round(distance*10_000)))
        if now % interval_ns == 0:
            core = target(x=160-distance*1000, y=side*80, timestamp=now, frame=now//interval_ns)
            plan = selector().select((core,)).plan
            assert plan is not None
            # Peripheral ID and visibility change independently of the action core.
            targets = (core, target(20+now//interval_ns, x=420, y=-side*300,
                                  timestamp=now, frame=now//interval_ns)) if now//interval_ns % 2 else (core,)
            pending.append(replace(prep(plan, now), targets=targets,
                prepared_timestamp_ns=now+delay_ns, result_timestamp_ns=now+delay_ns))
        if pending and pending[0].prepared_timestamp_ns <= now:
            prepared = pending.pop(0)
        decision = seq.step(now, prepared, cumulative_distance_m=distance, heading_rad=0)
        if decision.state is State.OPENING_RETREAT and not was_retreating:
            retreats += 1
        was_retreating = decision.state is State.OPENING_RETREAT
        if decision.state is State.OPENING_RETREAT_STOP:
            stopped_at = now if stopped_at is None else stopped_at
            assert decision.gripper_angles_deg is None
        if decision.state is State.OPENING:
            opened = now
            assert seq.active_plan.capture_timestamp_ns >= stopped_at
            # Async preparation arrives during a control poll with no new capture.
            assert now % interval_ns != 0
            break
        if decision.state in {State.OPENING_RETREAT, State.OPENING_RETREAT_STOP}:
            assert decision.gripper_angles_deg in (None, seq.closed_angles)
        distance += decision.linear_velocity_m_s * poll_ns/1e9
    assert opened is not None and opened < 8_000_000_000
    assert retreats == 1
    assert distance == pytest.approx(-.1, abs=.002)
    forward = seq.step(opened+seq.travel_ns, None, cumulative_distance_m=distance, heading_rad=0)
    assert forward.state is State.FORWARD and forward.linear_velocity_m_s > 0


@pytest.mark.parametrize('failure', ['blocked', 'missing_odometry', 'wrong_direction', 'stalled'])
def test_retreat_control_failure_never_opens(failure):
    seq = sequence()
    plan = selector().select((target(x=160, y=80),)).plan
    decision = seq.step(0, prep(plan), cumulative_distance_m=0,
                        opening_retreat_path_clear=failure != 'blocked')
    if failure != 'blocked':
        decision = seq.step(1_100_000_000 if failure == 'stalled' else 10_000_000,
            None, cumulative_distance_m=None if failure == 'missing_odometry' else
            (.01 if failure == 'wrong_direction' else 0))
    assert decision.state is State.ABORTED
    assert decision.soft_brake and decision.gripper_angles_deg is None


@pytest.mark.parametrize('failure', ['moving', 'invalid_telemetry', 'old_capture', 'danger'])
def test_retreat_start_preserves_stationary_and_current_scene_checks(failure):
    seq = sequence()
    plan = selector().select((target(x=160, y=80),)).plan
    seq.observe_motion(motion_sample(0))
    for now in range(10_000_000, 310_000_000, 10_000_000):
        seq.observe_motion(motion_sample(now,
            count=now//10_000_000 if failure == 'moving' else 0,
            flags=SensorFlags(0) if failure == 'invalid_telemetry' else None))
    prepared = prep(plan)
    if failure == 'danger':
        prepared = replace(prepared, targets=(target(x=160,y=80,cls=BLUE),))
    if failure == 'old_capture':
        seq.observe_motion(motion_sample(310_000_000,count=30))
        seq.observe_motion(motion_sample(320_000_000,count=30))
    decision = seq.step(320_000_000, prepared, cumulative_distance_m=0)
    assert decision.state not in {State.OPENING, State.OPENING_RETREAT}
    assert decision.gripper_angles_deg is None


def test_reobserve_timeout_and_unchanged_side_target_cannot_repeat_retreat():
    seq = sequence(alignment_timeout_ms=800)
    plan = selector().select((target(x=160,y=80),)).plan
    seq.step(0, prep(plan), cumulative_distance_m=0)
    seq.step(200_000_000, None, cumulative_distance_m=-.1)
    for now in range(200_000_000, 340_000_000, 10_000_000):
        seq.observe_motion(motion_sample(now,count=9_900))
        decision = seq.step(now, None, cumulative_distance_m=-.1)
    assert decision.reason == 'opening_retreat_settled_reobserve'
    # No fresh post-retreat frame: leave the confirmation wait within its budget.
    for now in range(340_000_000, 1_150_000_000, 10_000_000):
        seq.observe_motion(motion_sample(now,count=9_900))
        decision = seq.step(now, prep(plan), cumulative_distance_m=-.1)
        assert decision.state is not State.OPENING_RETREAT
    assert decision.state is State.SEARCH
    # A physically unchanged block at the same near geometry cannot restart the pulse.
    new_plan = selector().select((target(x=160,y=80,timestamp=1_150_000_000,frame=2),)).plan
    seq.observe_motion(motion_sample(1_150_000_000,count=9_900))
    decision = seq.step(1_150_000_000, prep(new_plan,1_150_000_000), cumulative_distance_m=-.1)
    assert decision.state is State.ABORTED
    assert decision.reason.startswith('opening_sweep_still_blocked:')


@pytest.mark.parametrize('value', [0, -.1, float('nan'), float('inf'), True])
def test_opening_retreat_distance_rejects_invalid_configuration(value):
    with pytest.raises(ValueError, match='opening_retreat_distance_m'):
        NearFieldGraspConfig(opening_retreat_distance_m=value)


@pytest.mark.parametrize('side', [-1, 1])
def test_automatic_distance_increases_for_closer_blocks_and_clears_sweep(side):
    seq = sequence(opening_retreat_distance_m=None, target_geometry=physical_geometry_config())
    required = []
    for x in (130, 160, 190):
        core = target(x=x,y=side*80)
        plan = selector().select((core,)).plan
        prepared = prep(plan)
        distance = seq.opening_retreat_required_distance_m(prepared)
        required.append(distance)
        moved = target(x=x+distance*1000,y=side*80)
        shifted_plan = selector().select((moved,)).plan
        assert seq.opening_sweep_target_ids(prep(shifted_plan)) == ()
        decision = seq.step(x, prepared, cumulative_distance_m=0)
        assert decision.state is State.OPENING_RETREAT
        assert seq.retreat_distance_m == distance
        seq.reset()
    assert 0 < required[2] < required[1] < required[0] < .15


def test_distant_target_opens_without_retreat():
    seq = sequence(opening_retreat_distance_m=None, target_geometry=physical_geometry_config())
    plan = selector().select((target(x=300,y=80),)).plan
    assert seq.opening_retreat_required_distance_m(prep(plan)) == 0
    decision = seq.step(0, prep(plan), cumulative_distance_m=0)
    assert decision.state is State.OPENING


@pytest.mark.parametrize('case', ['clear', 'boundary', 'rear_blue'])
def test_formal_match_checks_retreat_path_before_opening(case):
    from test_match_near_field import _sequence, _preparation
    from rescue_vision.geometry.types import FieldPoint
    seq = _sequence()
    seq._latest_heading_rad = 0
    if case == 'boundary':
        seq._fallback_field_position = FieldPoint(-1200,0)
    elif case == 'rear_blue':
        danger = target(2,x=-80,y=0,cls=BLUE).observation
        from test_match import snapshot
        seq._latest_perception = snapshot(0,0,target(x=160,y=80).observation,danger)
        # No pose history in this unit fixture; use the already current ground point.
        seq._ground_point_at_now = lambda point, capture, now: point
    plan = selector().select((target(x=160,y=80),)).plan
    decision = seq._step_near_field_grasp(0,cumulative_distance_m=0,
        preparation=_preparation(plan),path_clear=True)
    assert decision.gripper_angles_deg in (None, seq._near_field_pickup.closed_angles)
    if case == 'clear':
        assert seq._near_field_pickup.state is State.OPENING_RETREAT
        next_decision = seq._step_near_field_grasp(10_000_000,cumulative_distance_m=0,
            preparation=None,path_clear=None)
        assert next_decision.linear_velocity_m_s < 0
    else:
        assert seq._near_field_pickup.state is not State.OPENING_RETREAT
        assert "opening_retreat_path_blocked" in decision.reason
