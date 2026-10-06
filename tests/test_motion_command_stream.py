"""Wheel commands keep their cadence despite isolated lost or delayed ACKs."""
from __future__ import annotations

import pytest

from rescue_vision.motion import MessageType, MotionController, WheelAccelerationOverrides
from test_motion import FakeCarChannel, FakeClock, command_reply_frame, limits


@pytest.mark.parametrize("poll_ms", [5, 10])
@pytest.mark.parametrize("wheel_override", [False, True])
def test_wheel_stream_keeps_40ms_cadence_with_missing_alternate_replies(
    poll_ms, wheel_override,
):
    clock = FakeClock()
    channel = FakeCarChannel([command_reply_frame(
        0, 0, command_sequence=0, command_type=MessageType.SOFT_BRAKE)])
    controller = MotionController(channel, limits(), monotonic_ns=clock)
    controller.synchronize()
    if wheel_override:
        controller.set_wheel_acceleration_limits(
            WheelAccelerationOverrides(left_acceleration_m_s2=.5))
    controller.forward(.1)
    replies = []
    send_times = []
    for ms in range(poll_ms, 1001, poll_ms):
        clock.timestamp_ns = ms * 1_000_000
        due = [reply for deadline, reply in replies if deadline <= ms]
        replies = [(deadline, reply) for deadline, reply in replies if deadline > ms]
        channel.received.extend(due)
        controller.drain_messages()
        if controller.update():
            frame = channel.sent[-1]
            assert frame[0] == MessageType.SET_WHEEL_SPEED
            send_times.append(ms)
            sequence = int.from_bytes(frame[1:3], "little")
            if sequence % 2 == 0:
                replies.append((ms + 50, command_reply_frame(
                    sequence, (ms + 50) * 1_000_000,
                    command_sequence=sequence, command_type=MessageType.SET_WHEEL_SPEED)))
        assert controller.motion_synchronized
        assert len(controller._pending_wheel_commands) <= 3
    assert send_times == list(range(40, 1001, 40))
    assert controller.commanded_wheel_speeds_m_s == pytest.approx((.1, .1))
    assert sum(frame[0] == MessageType.SOFT_BRAKE for frame in channel.sent) == 1


def test_newer_ack_retires_old_commands_across_sequence_wrap_and_late_ack_is_ignored():
    clock = FakeClock()
    channel = FakeCarChannel([command_reply_frame(
        0, 0, command_sequence=65534, command_type=MessageType.SOFT_BRAKE)])
    controller = MotionController(channel, limits(), monotonic_ns=clock)
    controller._command_sequence = 65534
    controller.synchronize()
    controller.forward(.1)
    for ms in [40, 80]:
        clock.timestamp_ns = ms * 1_000_000
        assert controller.update()
    clock.timestamp_ns = 90_000_000
    channel.received.append(command_reply_frame(
        1, clock(), command_sequence=0, command_type=MessageType.SET_WHEEL_SPEED))
    controller.drain_messages()
    assert controller._pending_wheel_commands == {}
    for ms in [120, 160, 200]:
        clock.timestamp_ns = ms * 1_000_000
        assert controller.update()
    # This delayed ACK is for a target superseded by the accepted sequence 0.
    channel.received.append(command_reply_frame(
        2, clock(), command_sequence=65535, command_type=MessageType.SET_WHEEL_SPEED))
    controller.drain_messages()
    assert controller.last_wheel_ack_timestamp_ns == 90_000_000
    clock.timestamp_ns = 220_000_000
    assert controller.update()
    assert controller.needs_synchronization
    assert channel.sent[-1][0] == MessageType.SOFT_BRAKE
