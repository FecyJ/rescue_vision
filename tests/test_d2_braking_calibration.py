"""D2 brake calibration preserves one-shot stopping outside the entry ramp."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

from noncontact_support import MotionPlant
from rescue_vision.app import GripperPosture, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.motion import (
    RelativeActionController, RelativeActionKind, RelativeActionPhase,
    RelativeActionProfile,
)
from rescue_vision.perception import TargetClass
from rescue_vision.world import TeamColor
from test_match import make_sequence, observation, runtime_config, snapshot, start_sequence
from test_relative_action import feedback


@pytest.mark.parametrize("reduction_m,expected", [(0.0, 0.0), (0.02, 0.6)])
def test_reduction_moves_only_push_brake_point(reduction_m, expected):
    controller = RelativeActionController(RelativeActionProfile(linear_deceleration_m_s2=4.0))
    controller.set_tolerances(position_tolerance=0.02, heading_tolerance=0.02)
    controller.begin(RelativeActionKind.STRAIGHT, 0.3, start_heading_rad=0,
        timestamp_ns=0, cruise_speed=0.6, constant_speed_until_brake=True,
        braking_distance_reduction_m=reduction_m)
    before = controller.update(feedback(100_000_000, progress=0.22, left=0.6, right=0.6))
    assert before.braking_distance == pytest.approx(0.093 - reduction_m)
    assert before.linear_velocity_m_s == expected
    braking = controller.update(feedback(110_000_000, progress=0.23, left=0.6, right=0.6))
    assert braking.phase is RelativeActionPhase.SETTLE
    assert braking.linear_velocity_m_s == 0.0
    assert not braking.complete
    # Do not restart or creep closer to a one-sided ramp after the brake latch.
    short = controller.update(feedback(150_000_000, progress=0.26, left=0.02, right=0.02))
    assert short.linear_velocity_m_s == 0.0
    assert not short.complete
    stale = controller.update(feedback(160_000_000, progress=0.26, age_s=0.2))
    assert stale.phase is RelativeActionPhase.WAITING_FEEDBACK
    assert not stale.complete
    stopped = controller.update(feedback(200_000_000, progress=0.27,
        stationary_since_ns=160_000_000, stationary_latest_ns=200_000_000))
    assert stopped.complete
    assert stopped.linear_velocity_m_s == stopped.angular_velocity_rad_s == 0.0
    assert f"brake_reduction_m={reduction_m:.4f}" in before.reason
    # An ordinary action does not inherit the preceding delivery calibration.
    controller.begin(RelativeActionKind.STRAIGHT, 0.3, start_heading_rad=0,
        timestamp_ns=210_000_000, cruise_speed=0.6)
    ordinary = controller.update(feedback(220_000_000, progress=0.22, left=0.6, right=0.6))
    assert ordinary.braking_distance == pytest.approx(0.093)
    assert 0 < ordinary.linear_velocity_m_s < 0.6


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_slow_push_does_not_brake_at_position_tolerance(poll_ms):
    controller = RelativeActionController(RelativeActionProfile(linear_deceleration_m_s2=4.0))
    controller.set_tolerances(position_tolerance=0.02, heading_tolerance=0.02)
    controller.begin(RelativeActionKind.STRAIGHT, 0.3, start_heading_rad=0,
        timestamp_ns=0, cruise_speed=0.5, constant_speed_until_brake=True,
        braking_distance_reduction_m=0.03)
    pushing = controller.update(feedback(poll_ms*1_000_000, progress=0.281, left=0.1, right=0.1))
    assert pushing.braking_distance == 0.0
    assert pushing.linear_velocity_m_s == 0.5
    assert not pushing.complete
    unavailable = controller.update(feedback(50_000_000, progress=0.29, age_s=0.2))
    assert unavailable.phase is RelativeActionPhase.WAITING_FEEDBACK
    assert not unavailable.complete
    resumed = controller.update(feedback(60_000_000, progress=0.29, left=0.1, right=0.1))
    assert resumed.linear_velocity_m_s == 0.5
    zero = controller.update(feedback(90_000_000, progress=0.3, left=0.1, right=0.1))
    assert zero.braking_distance == 0.0
    assert zero.linear_velocity_m_s == 0.0
    assert not zero.complete
    unconfirmed = controller.update(feedback(100_000_000, progress=0.3))
    assert not unconfirmed.complete
    # After the one brake command, encoder noise cannot restart the push.
    noise = controller.update(feedback(110_000_000, progress=0.299, left=0.01, right=0.01))
    assert noise.linear_velocity_m_s == 0.0
    stopped = controller.update(feedback(200_000_000, progress=0.3,
        stationary_since_ns=160_000_000, stationary_latest_ns=200_000_000))
    assert stopped.complete


@pytest.mark.parametrize("dt,latency,interval", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("team,sign", [(TeamColor.RED, 1), (TeamColor.BLUE, -1)])
@pytest.mark.parametrize("phase", ["forward_final_closed", "forward_final_open"])
@pytest.mark.parametrize("target_class", [TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE, TargetClass.ORANGE_INJURED])
def test_calibrated_push_stops_once_and_exits_with_delayed_flickering_perception(
    dt, latency, interval, team, sign, phase, target_class,
):
    def run(reduction_mm):
        seq = make_sequence(config=runtime_config(
            safe_zone_d2_to_final_speed_m_s=.6,
            safe_zone_orange_d2_to_final_speed_m_s=.6,
            safe_zone_d2_to_final_braking_distance_reduction_mm=reduction_mm,
            safe_zone_d2_to_final_max_linear_deceleration_m_s2=1.0,
            safe_zone_exit_distance_m=.3,
        ), initial_field_position=FieldPoint(-130*sign, 815*sign), team_color=team)
        start_sequence(seq)
        seq._transport_target_classes = (target_class,)
        seq.state = MatchState.TRANSPORT_FORWARD
        seq._safe_zone_phase = phase
        seq._transport_forward_base_distance_m = 0.0
        seq._transport_forward_distance_m = .3

        def scene(frame, stamp, pose):
            return snapshot(frame, stamp, *(
                (observation(frame, stamp, GroundPoint(800, 600)),) if frame % 2 else ()
            ))

        plant = MotionPlant(seq, heading=sign*math.pi/2, dt=dt,
            latency_s=latency, frame_interval_s=interval, perception=scene)
        released = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=3)
        push = [d for d in plant.records if d.state is MatchState.TRANSPORT_FORWARD]
        assert all(d.linear_velocity_m_s in (0.0, .6) for d in push)
        first_brake = next(i for i, d in enumerate(push) if "constant_speed_push_braking" in d.reason)
        assert all(d.linear_velocity_m_s == 0 for d in push[first_brake:])
        expected_posture = GripperPosture.OPEN if phase == "forward_final_open" else GripperPosture.TRANSPORT
        assert all(d.gripper_posture is expected_posture for d in push)
        assert "capture_age_s=None" in push[0].reason
        assert abs(plant.linear) <= seq._motion_profile.stop_wheel_speed_m_s
        assert released.gripper_posture is GripperPosture.OPEN
        assert released.linear_velocity_m_s < 0
        assert seq._transport_count == 1
        assert plant.distance < .32
        return plant.distance

    original = run(0.0)
    calibrated = run(20.0)
    assert .015 <= calibrated - original <= .03


def test_runtime_loads_d2_brake_calibration_without_changing_ramp_limits(tmp_path):
    config = load_runtime_config('configs/runtime.match.yaml')
    assert config.match.safe_zone_d2_to_final_braking_distance_reduction_mm == 40.0
    data = yaml.safe_load(Path('configs/runtime.match.yaml').read_text())
    data['match']['safe_zone_d2_to_final_braking_distance_reduction_mm'] = 12.0
    path = tmp_path / 'runtime.yaml'
    path.write_text(yaml.safe_dump(data))
    custom = load_runtime_config(path)
    assert custom.match.safe_zone_d2_to_final_braking_distance_reduction_mm == 12.0
    assert custom.motion == config.motion
    del data['match']['safe_zone_d2_to_final_braking_distance_reduction_mm']
    path.write_text(yaml.safe_dump(data))
    assert load_runtime_config(path).match.safe_zone_d2_to_final_braking_distance_reduction_mm == 0.0


@pytest.mark.parametrize("phase", ["forward_final_closed", "forward_final_open"])
@pytest.mark.parametrize("target_class", [TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE, TargetClass.ORANGE_INJURED])
@pytest.mark.parametrize("orange_mm", [None, 0.0, 10.0, 20.0])
def test_orange_brake_override_changes_only_orange_brake_point(phase, target_class, orange_mm):
    from test_gripper_width_sequence import motion_sample

    seq = make_sequence(config=runtime_config(
        safe_zone_d2_to_final_speed_m_s=.6,
        safe_zone_orange_d2_to_final_speed_m_s=.6,
        safe_zone_d2_to_final_braking_distance_reduction_mm=20.0,
        safe_zone_orange_d2_to_final_braking_distance_reduction_mm=orange_mm,
        safe_zone_d2_to_final_max_linear_deceleration_m_s2=4.0,
    ), initial_field_position=FieldPoint(-130, 815))
    start_sequence(seq)
    seq._transport_target_classes = (target_class,)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = phase
    seq._transport_forward_base_distance_m = 0.0
    seq._transport_forward_distance_m = .3
    endpoint = seq._safe_zone_transport_endpoint()
    for now, distance in [(1, 0.0), (100_000_000, .222)]:
        seq.observe_grasp_motion(motion_sample(now, count=round(distance*10000)))
        decision = seq.step(now, perception=None, heading_rad=math.pi/2,
            cumulative_distance_m=distance,
            left_speed_feedback_m_s=.6, right_speed_feedback_m_s=.6)
    effective_mm = (orange_mm if target_class is TargetClass.ORANGE_INJURED
                    and orange_mm is not None else 20.0)
    # 78 mm remain: 20 mm reduction still cruises; 0/10 mm brake earlier.
    assert decision.linear_velocity_m_s == (0.0 if effective_mm < 20.0 else .6)
    assert f"brake_reduction_m={effective_mm/1000:.4f}" in decision.reason
    assert seq._safe_zone_transport_endpoint() == endpoint
    assert seq._transport_count == 0


@pytest.mark.parametrize("orange_mm", [None, 0.0, 10.0])
def test_runtime_loads_optional_orange_brake_override(tmp_path, orange_mm):
    config = load_runtime_config('configs/runtime.match.yaml')
    assert config.match.safe_zone_orange_d2_to_final_braking_distance_reduction_mm == 30.0
    data = yaml.safe_load(Path('configs/runtime.match.yaml').read_text())
    data['match']['safe_zone_orange_d2_to_final_braking_distance_reduction_mm'] = orange_mm
    path = tmp_path / 'orange.yaml'
    path.write_text(yaml.safe_dump(data))
    loaded = load_runtime_config(path)
    assert loaded.match.safe_zone_orange_d2_to_final_braking_distance_reduction_mm == orange_mm
    assert loaded.match.safe_zone_d2_to_final_braking_distance_reduction_mm == 40.0
    assert loaded.motion == config.motion
    del data['match']['safe_zone_orange_d2_to_final_braking_distance_reduction_mm']
    path.write_text(yaml.safe_dump(data))
    assert load_runtime_config(path).match.safe_zone_orange_d2_to_final_braking_distance_reduction_mm is None


@pytest.mark.parametrize("dt,latency,interval", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("team,sign", [(TeamColor.RED, 1), (TeamColor.BLUE, -1)])
@pytest.mark.parametrize("distance_m", [.2, .3])
def test_orange_half_metre_push_moves_brake_point_twenty_mm_and_exits_once(
    dt, latency, interval, team, sign, distance_m,
):
    """The confirmed 20 mm changes the brake point, never starts a second push."""
    config = load_runtime_config('configs/runtime.match.yaml').match
    assert config.safe_zone_orange_d2_to_final_speed_m_s == .5
    assert config.safe_zone_orange_d2_to_final_braking_distance_reduction_mm == 30.0

    def run(reduction_mm):
        seq = make_sequence(config=runtime_config(
            safe_zone_d2_to_final_speed_m_s=config.safe_zone_d2_to_final_speed_m_s,
            safe_zone_orange_d2_to_final_speed_m_s=config.safe_zone_orange_d2_to_final_speed_m_s,
            safe_zone_orange_d2_to_final_braking_distance_reduction_mm=reduction_mm,
            safe_zone_d2_to_final_max_linear_deceleration_m_s2=1.0,
            safe_zone_exit_distance_m=.3,
        ), initial_field_position=FieldPoint(170*sign, 915*sign), team_color=team)
        start_sequence(seq)
        seq._transport_target_classes = (TargetClass.ORANGE_INJURED,)
        seq.state = MatchState.TRANSPORT_FORWARD
        seq._safe_zone_phase = 'forward_final_closed'
        seq._transport_forward_base_distance_m = 0.0
        seq._transport_forward_distance_m = distance_m

        def scene(frame, stamp, pose):
            return snapshot(frame, stamp, *(
                (observation(frame, stamp, GroundPoint(800, 600)),) if frame % 2 else ()
            ))

        plant = MotionPlant(seq, heading=sign*math.pi/2, dt=dt,
            latency_s=latency, frame_interval_s=interval, perception=scene)
        released = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=3)
        push = [d for d in plant.records if d.state is MatchState.TRANSPORT_FORWARD]
        first_brake = next(i for i, d in enumerate(push) if 'constant_speed_push_braking' in d.reason)
        assert first_brake > 0
        assert all(d.linear_velocity_m_s == .5 and not d.soft_brake for d in push[:first_brake])
        assert all(d.linear_velocity_m_s == 0 and not d.soft_brake for d in push[first_brake:])
        assert all(d.gripper_posture is GripperPosture.TRANSPORT for d in push)
        assert released.gripper_posture is GripperPosture.OPEN
        assert released.linear_velocity_m_s < 0 and not released.soft_brake
        assert abs(plant.linear) <= seq._motion_profile.stop_wheel_speed_m_s
        assert seq._transport_count == 1
        return plant.distance

    original = run(10.0)
    calibrated = run(config.safe_zone_orange_d2_to_final_braking_distance_reduction_mm)
    assert .015 <= calibrated - original <= .03


def test_orange_delivery_uses_host_deceleration_without_firmware_brake():
    from dataclasses import replace
    from rescue_vision.app.match_runtime import _apply_match_motion
    from rescue_vision.motion import MessageType, MotionController
    from test_gripper_width_sequence import motion_sample
    from test_motion import FakeCarChannel, FakeClock, limits

    clock = FakeClock()
    channel = FakeCarChannel()
    controller = MotionController(channel, replace(limits(),
        max_linear_velocity_m_s=1.5, max_wheel_velocity_m_s=1.5,
        max_linear_acceleration_m_s2=10.0, max_linear_deceleration_m_s2=4.0),
        monotonic_ns=clock)
    seq = make_sequence(config=runtime_config(
        safe_zone_orange_d2_to_final_speed_m_s=.5,
        safe_zone_orange_d2_to_final_braking_distance_reduction_mm=30.0,
        safe_zone_d2_to_final_max_linear_deceleration_m_s2=4.0,
    ), initial_field_position=FieldPoint(170, 915))
    start_sequence(seq)
    seq._transport_target_classes = (TargetClass.ORANGE_INJURED,)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = 'forward_final_closed'
    seq._transport_forward_distance_m = .2

    def tick(now, distance, speed):
        seq.observe_grasp_motion(motion_sample(now, count=round(distance*10000)))
        return seq.step(now, perception=None, heading_rad=math.pi/2,
            cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)

    moving = tick(1, 0, .5)
    braking = _apply_match_motion(controller, moving, braking=False)
    clock.advance(.1)
    controller.update()
    assert controller.commanded_wheel_speeds_m_s == (.5, .5)
    stop = tick(100_000_000, .17, .5)
    assert not stop.soft_brake and stop.state is MatchState.TRANSPORT_FORWARD
    braking = _apply_match_motion(controller, stop, braking=braking)
    # Target becomes zero, but the actual host command still follows its ramp.
    assert controller.target_wheel_speeds_m_s == (0.0, 0.0)
    assert controller.commanded_wheel_speeds_m_s == (.5, .5)
    clock.advance(.05)
    controller.update()
    assert controller.commanded_wheel_speeds_m_s == pytest.approx((.3, .3))
    assert not controller.emergency_stop_latched
    still_moving = tick(110_000_000, .175, .1)
    assert not still_moving.soft_brake
    assert still_moving.linear_velocity_m_s == 0
    assert still_moving.gripper_posture is GripperPosture.TRANSPORT
    braking = _apply_match_motion(controller, still_moving, braking=braking)
    for ms in range(120, 521, 5):
        stopped = tick(ms*1_000_000, .175, 0.0)
        if stopped.state is MatchState.RETURN_BACKUP:
            break
    else:
        pytest.fail('Actual stopped samples did not release and exit in 400 ms')
    assert stopped.gripper_posture is GripperPosture.OPEN
    assert not stopped.soft_brake
    clock.advance(.1)
    controller.update()
    assert controller.commanded_wheel_speeds_m_s == (0, 0)
    _apply_match_motion(controller, stopped, braking=braking)
    assert controller.target_wheel_speeds_m_s[0] < 0
    assert not any(p[0] in (MessageType.SOFT_BRAKE, MessageType.EMERGENCY_STOP) for p in channel.sent)


@pytest.mark.parametrize('classes', [
    (TargetClass.GREEN_SUPPLY,), (TargetClass.BLACK_CORE,),
    (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE),
    (TargetClass.GREEN_SUPPLY, TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE),
])
@pytest.mark.parametrize('team,sign', [(TeamColor.RED, 1), (TeamColor.BLUE, -1)])
@pytest.mark.parametrize('dt,latency,interval', [(.005, .3, .25), (.01, .6, .4)])
def test_supply_delivery_calibration_advances_twenty_mm_without_second_push(classes, team, sign, dt, latency, interval):
    config = load_runtime_config('configs/runtime.match.yaml').match
    assert config.safe_zone_d2_to_final_braking_distance_reduction_mm == 40.0
    assert config.safe_zone_orange_d2_to_final_braking_distance_reduction_mm == 30.0

    def run(reduction_mm):
        seq = make_sequence(config=runtime_config(
            safe_zone_d2_to_final_speed_m_s=config.safe_zone_d2_to_final_speed_m_s,
            safe_zone_d2_to_final_braking_distance_reduction_mm=reduction_mm,
            safe_zone_orange_d2_to_final_braking_distance_reduction_mm=30.0,
            safe_zone_d2_to_final_max_linear_deceleration_m_s2=1.0,
        ), initial_field_position=FieldPoint(-130*sign, 915*sign), team_color=team)
        start_sequence(seq)
        seq._transport_target_classes = classes
        seq.state = MatchState.TRANSPORT_FORWARD
        seq._safe_zone_phase = 'forward_final_closed'
        seq._transport_forward_base_distance_m = 0.0
        seq._transport_forward_distance_m = .2
        endpoint = seq._safe_zone_transport_endpoint()

        def scene(frame, stamp, pose):
            return snapshot(frame, stamp, *(
                (observation(frame, stamp, GroundPoint(800, 600)),) if frame % 2 else ()
            ))

        plant = MotionPlant(seq, heading=sign*math.pi/2, dt=dt,
            latency_s=latency, frame_interval_s=interval, perception=scene)
        released = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=3)
        push = [d for d in plant.records if d.state is MatchState.TRANSPORT_FORWARD]
        first_brake = next(i for i, d in enumerate(push) if 'constant_speed_push_braking' in d.reason)
        assert all(d.linear_velocity_m_s == 0 and not d.soft_brake for d in push[first_brake:])
        assert released.gripper_posture is GripperPosture.OPEN and released.linear_velocity_m_s < 0
        assert abs(plant.linear) <= seq._motion_profile.stop_wheel_speed_m_s
        assert seq._safe_zone_transport_endpoint() == endpoint
        assert seq._transport_count == 1
        return plant.distance

    assert .015 <= run(config.safe_zone_d2_to_final_braking_distance_reduction_mm) - run(20.0) <= .03
