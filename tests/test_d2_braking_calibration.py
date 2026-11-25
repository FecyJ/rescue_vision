"""Relative-action braking and timed D2 host deceleration regressions."""
from __future__ import annotations

import math

import pytest

from rescue_vision.app import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.motion import (
    RelativeActionController, RelativeActionKind, RelativeActionPhase,
    RelativeActionProfile,
)
from rescue_vision.perception import TargetClass
from test_match import make_sequence, runtime_config, start_sequence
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
        safe_zone_d2_to_final_speed_m_s=.5,
        safe_zone_d2_to_final_duration_s=.1,
        safe_zone_d2_to_final_keep_closed=True,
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

    moving = tick(1_000_000, 0, .5)
    braking = _apply_match_motion(controller, moving, braking=False)
    clock.advance(.1)
    controller.update()
    assert controller.commanded_wheel_speeds_m_s == (.5, .5)
    stop = tick(101_000_000, .17, .5)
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
    assert still_moving.gripper_posture is GripperPosture.CLOSED
    braking = _apply_match_motion(controller, still_moving, braking=braking)
    for ms in range(120, 521, 5):
        stopped = tick(ms*1_000_000, .175, 0.0)
        if stopped.state is MatchState.RETURN_BACKUP:
            break
    else:
        pytest.fail('Actual stopped samples did not release and exit in 400 ms')
    assert stopped.gripper_posture is GripperPosture.PARALLEL
    assert not stopped.soft_brake
    clock.advance(.1)
    controller.update()
    assert controller.commanded_wheel_speeds_m_s == (0, 0)
    _apply_match_motion(controller, stopped, braking=braking)
    assert controller.target_wheel_speeds_m_s[0] < 0
    assert not any(p[0] in (MessageType.SOFT_BRAKE, MessageType.EMERGENCY_STOP) for p in channel.sent)
