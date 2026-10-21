"""Hardware emergency release resumes only after a fresh brake acknowledgement."""
from __future__ import annotations

from rescue_vision.motion import MessageType, MotionController, SystemFlags
from test_motion import (
    FakeCarChannel,
    FakeClock,
    command_reply_frame,
    limits,
    system_status_frame,
)


def test_hardware_emergency_release_requires_sync_then_resumes_motion():
    channel = FakeCarChannel()
    clock = FakeClock()
    controller = MotionController(channel, limits(), monotonic_ns=clock)
    controller.emergency_stop()
    assert controller.emergency_stop_latched

    # The MCU reports physical release; the host does not send an unlock command.
    channel.received.append(system_status_frame(1, clock()))
    controller.receive_message(timeout=0)
    assert not controller.emergency_stop_latched
    assert controller.needs_synchronization
    assert channel.sent[-1][0] == int(MessageType.SOFT_BRAKE)
    controller.forward(0.1)
    clock.advance(0.05)
    assert not controller.update()
    assert controller.commanded_wheel_speeds_m_s == (0.0, 0.0)

    channel.received.append(command_reply_frame(
        2, clock(), command_sequence=1, command_type=MessageType.SOFT_BRAKE,
    ))
    controller.receive_message(timeout=0)
    assert controller.motion_synchronized
    controller.forward(0.1)
    clock.advance(0.05)
    assert controller.update()
    assert all(speed > 0 for speed in controller.commanded_wheel_speeds_m_s)


def test_brake_ack_does_not_release_hardware_emergency_latch():
    channel = FakeCarChannel()
    clock = FakeClock()
    controller = MotionController(channel, limits(), monotonic_ns=clock)
    controller.emergency_stop()
    channel.received.append(command_reply_frame(
        1, clock(), command_sequence=1, command_type=MessageType.SOFT_BRAKE,
    ))
    controller.synchronize()
    assert controller.emergency_stop_latched
    controller.forward(0.1)
    clock.advance(0.05)
    assert not controller.update()
    assert all(payload[0] != int(MessageType.SET_WHEEL_SPEED) for payload in channel.sent)


def test_healthy_status_and_brake_ack_clear_link_hold_without_restart():
    channel = FakeCarChannel()
    clock = FakeClock()
    controller = MotionController(channel, limits(), monotonic_ns=clock)
    channel.received.append(system_status_frame(
        0, clock(), system_flags=SystemFlags.PROTOCOL_READY | SystemFlags.TX_DEGRADED,
    ))
    controller.receive_message(timeout=0)
    assert controller.link_degraded
    assert controller.needs_synchronization
    channel.received.extend([
        system_status_frame(1, clock()),
        command_reply_frame(2, clock(), command_sequence=0, command_type=MessageType.SOFT_BRAKE),
    ])
    controller.drain_messages()
    assert controller.motion_synchronized
    assert not controller.link_degraded
    controller.forward(0.1)
    clock.advance(0.05)
    assert controller.update()
    assert all(speed > 0 for speed in controller.commanded_wheel_speeds_m_s)
