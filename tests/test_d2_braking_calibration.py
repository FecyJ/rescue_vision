"""Relative-action braking and timed D2 host deceleration regressions."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import math
import struct

import pytest

from rescue_vision.app import GripperPosture, MatchState
from rescue_vision.app import match as match_module
from rescue_vision.app.match_runtime import _apply_match_motion
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.motion import (
    MessageType, MotionController,
    RelativeActionController, RelativeActionKind, RelativeActionPhase,
    RelativeActionProfile,
)
from rescue_vision.perception import TargetClass
from test_gripper_width_sequence import motion_sample
from test_match import make_sequence, runtime_config, start_sequence
from test_motion import FakeCarChannel, FakeClock, limits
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
    assert stopped.gripper_posture is GripperPosture.CLOSED
    assert not stopped.soft_brake
    clock.advance(.1)
    controller.update()
    assert controller.commanded_wheel_speeds_m_s == (0, 0)
    _apply_match_motion(controller, stopped, braking=braking)
    assert controller.target_wheel_speeds_m_s[0] == 0
    assert not any(p[0] in (MessageType.SOFT_BRAKE, MessageType.EMERGENCY_STOP) for p in channel.sent)


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_d2_feedback_brake_shortens_actual_tail_with_uart_and_motor_delay(poll_ms, monkeypatch):
    config = load_runtime_config("configs/runtime.match.yaml")
    cruise_m_s, duration_s = .5, 1.3
    poll_s = poll_ms / 1000

    def run():
        seq = make_sequence(config=replace(
            config.match, safe_zone_d2_to_final_speed_m_s=cruise_m_s,
            safe_zone_d2_to_final_duration_s=duration_s,
            safe_zone_d2_to_final_keep_closed=True,
        ), initial_field_position=FieldPoint(-170, 715))
        seq._motion_profile = config.motion.action_profile
        start_sequence(seq)
        seq.state = MatchState.TRANSPORT_FORWARD
        seq._safe_zone_phase = "forward_final_closed"
        seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
        clock, channel = FakeClock(1_000_000_000), FakeCarChannel()
        controller = MotionController(channel, replace(limits(),
            max_linear_velocity_m_s=1.5, max_wheel_velocity_m_s=1.5,
            max_linear_acceleration_m_s2=4.0, max_linear_deceleration_m_s2=4.0,
        ), monotonic_ns=clock)
        applied = measured = distance = speed_at_deadline = 0.0
        delayed = deque()
        deadline_ms = round(duration_s * 1000)
        first_taper_ms = None
        for ms in range(0, 2300, poll_ms):
            clock.advance(poll_s)
            now_ns = clock()
            while delayed and delayed[0][0] <= ms:
                _, applied = delayed.popleft()
            measured += min(4 * poll_s, max(-4 * poll_s, applied - measured))
            distance += measured * poll_s
            if ms % 10 == 0:
                counts = round(distance * 100_000)
                seq.observe_grasp_motion(motion_sample(now_ns, count=counts))
                wheel_speed = measured
                wheel_timestamp_ns = now_ns
            decision = seq.step(now_ns, perception=None, heading_rad=math.pi / 2,
                cumulative_distance_m=distance, left_speed_feedback_m_s=wheel_speed,
                right_speed_feedback_m_s=wheel_speed, wheel_feedback_timestamp_ns=wheel_timestamp_ns)
            if ms in (0, 400, 1200, deadline_ms):
                assert decision.state is MatchState.TRANSPORT_FORWARD, decision.reason
            if ms == 400:
                assert measured == pytest.approx(cruise_m_s)
            if ms == deadline_ms:
                speed_at_deadline = measured
            if decision.state is MatchState.RETURN_BACKUP:
                return ms, distance, first_taper_ms, speed_at_deadline
            if first_taper_ms is None and 0 < decision.linear_velocity_m_s < cruise_m_s:
                first_taper_ms = ms
            sent_before = len(channel.sent)
            _apply_match_motion(controller, decision, braking=False)
            controller.update(now_ns=now_ns)
            if len(channel.sent) > sent_before:
                assert channel.sent[-1][0] == MessageType.SET_WHEEL_SPEED
                left, right = struct.unpack_from("<hh", channel.sent[-1], 3)
                delayed.append((ms + 40, (left + right) / 2000))
        pytest.fail("Encoder/IMU feedback did not advance to release")

    stopped_ms, distance, taper_ms, speed_at_deadline = run()
    monkeypatch.setattr(match_module, "timed_push_speed_m_s",
                        lambda _remaining, _cruise, last, *_: last)
    old_stopped_ms, old_distance, _, old_speed_at_deadline = run()
    assert taper_ms is not None and 1140 <= taper_ms < 1300
    assert speed_at_deadline < old_speed_at_deadline
    assert stopped_ms <= old_stopped_ms - 40
    assert cruise_m_s * (duration_s - .15) <= distance <= old_distance
