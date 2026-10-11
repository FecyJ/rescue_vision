from __future__ import annotations

import struct
from unittest.mock import Mock

import pytest

from rescue_vision.app import match_runtime
from rescue_vision.communication import ReceivedUartFrame, UartFrameFramer, cobs_encode
from rescue_vision.motion import (
    CarStopReason, ControllerProtocolError, MessageType, MotionController,
    MotionLimits, StartRequest, SystemFlags, pack_protocol_frame, parse_controller_frame,
)


class FrameChannel:
    def __init__(self) -> None:
        self.frames: list[ReceivedUartFrame] = []
        self.sent: list[bytes] = []

    def send_frame(self, payload: bytes) -> None:
        self.sent.append(payload)

    def receive_frame(self, timeout: float | None = None) -> ReceivedUartFrame:
        if not self.frames:
            raise TimeoutError
        return self.frames.pop(0)


def request(sequence: int, *, timestamp_ns: int = 10) -> ReceivedUartFrame:
    return ReceivedUartFrame(
        7, timestamp_ns, pack_protocol_frame(MessageType.START_REQUEST, struct.pack("<H", sequence)),
    )


def status(timestamp_us: int, *, emergency: bool = False) -> ReceivedUartFrame:
    flags = SystemFlags.PROTOCOL_READY
    if emergency:
        flags |= SystemFlags.EMERGENCY_STOP_LATCHED
    return ReceivedUartFrame(8, 20, pack_protocol_frame(
        MessageType.SYSTEM_STATUS,
        struct.pack("<HQHIHBHH", 0, timestamp_us, 300, 25, flags, CarStopReason.RUNNING, 9000, 9000),
    ))


def controller(channel: FrameChannel) -> MotionController:
    limits = MotionLimits(
        wheel_track_m=0.235,
        max_linear_velocity_m_s=0.3,
        max_angular_velocity_rad_s=2.0,
        max_wheel_velocity_m_s=0.4,
        max_linear_acceleration_m_s2=0.5,
        max_linear_deceleration_m_s2=0.5,
        max_angular_acceleration_rad_s2=5.0,
        max_angular_deceleration_rad_s2=5.0,
        max_remote_command_valid_for_ms=500,
    )
    return MotionController(channel, limits, monotonic_ns=lambda: 0)


def test_start_request_matches_firmware_vector_and_fragmented_wire() -> None:
    frame = request(0)
    assert frame.payload == bytes.fromhex("83 00 00 96 AE")
    wire = cobs_encode(frame.payload) + b"\x00"
    assert wire == bytes.fromhex("02 83 01 03 96 AE 00")
    framer = UartFrameFramer(max_frame_bytes=64)
    for value in wire[:-1]:
        assert framer.feed(bytes((value,))) == ()
    assert framer.feed(wire[-1:]) == (frame.payload,)
    assert parse_controller_frame(frame) == StartRequest(7, 10, 0)


@pytest.mark.parametrize("payload", [b"", b"\x00", b"\x00\x00\x00"])
def test_start_request_requires_exact_length(payload: bytes) -> None:
    frame = ReceivedUartFrame(0, 0, pack_protocol_frame(MessageType.START_REQUEST, payload))
    with pytest.raises(ControllerProtocolError, match="expected 2"):
        parse_controller_frame(frame)


def test_corrupt_request_does_not_consume_sequence() -> None:
    channel = FrameChannel()
    car = controller(channel)
    corrupt = bytearray(request(0).payload)
    corrupt[-1] ^= 1
    channel.frames = [ReceivedUartFrame(0, 0, bytes(corrupt)), request(0), request(0)]
    assert car.drain_messages() == (StartRequest(7, 10, 0),)
    assert car.invalid_received_frames == 1
    assert channel.sent == []


def test_retries_are_deduplicated_across_telemetry_and_sequence_wrap() -> None:
    channel = FrameChannel()
    car = controller(channel)
    channel.frames = [request(65535), status(1000), request(65535), request(0), request(0), request(1)]
    messages = car.drain_messages()
    assert [message.request_sequence for message in messages if isinstance(message, StartRequest)] == [65535, 0, 1]
    assert channel.sent == []


def test_confirmed_reboot_rebuilds_deduplication_but_brake_does_not() -> None:
    channel = FrameChannel()
    car = controller(channel)
    channel.frames = [status(10000), request(0)]
    car.drain_messages()
    car.soft_brake()
    channel.frames = [request(0)]
    assert car.drain_messages() == ()
    channel.frames = [status(1000), request(0)]
    assert isinstance(car.drain_messages()[-1], StartRequest)
    car.reset_start_request_deduplication()
    channel.frames = [request(0)]
    assert car.drain_messages() == (StartRequest(7, 10, 0),)


def test_request_cannot_clear_emergency_or_change_motion_and_gripper() -> None:
    channel = FrameChannel()
    car = controller(channel)
    channel.frames = [status(1000, emergency=True)]
    car.drain_messages()
    before = (car.target_wheel_speeds_m_s, car.commanded_wheel_speeds_m_s, car.gripper_target_angles_deg)
    channel.frames = [request(0)]
    assert car.drain_messages() == (StartRequest(7, 10, 0),)
    assert car.emergency_stop_latched
    assert before == (car.target_wheel_speeds_m_s, car.commanded_wheel_speeds_m_s, car.gripper_target_angles_deg)
    assert channel.sent == []


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_pa11_gate_progresses_with_fast_poll_and_slow_perception(monkeypatch, capsys, poll_ms) -> None:
    now_ns = 0
    pending: int | None = None
    channel = FrameChannel()
    car = controller(channel)
    monkeypatch.setattr(match_runtime.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(match_runtime.time, "monotonic_ns", lambda: now_ns)

    def service() -> None:
        nonlocal now_ns, pending
        now_ns += poll_ms * 1_000_000
        # The next inference result will take 600 ms; no new image is needed
        # to receive the button once preflight has already passed.
        if now_ns == 300_000_000:
            channel.frames.extend([request(0), request(0)])
        for message in car.drain_messages():
            if isinstance(message, StartRequest):
                pending = message.request_sequence

    released = match_runtime._wait_for_start_request(
        service=service, should_stop=lambda: now_ns > 600_000_000,
        start_request=lambda: pending,
    )
    assert released == 300_000_000
    assert "source=pa11 sequence=0" in capsys.readouterr().out
    assert channel.sent == []


def test_cancel_wins_over_pending_request(monkeypatch) -> None:
    stop = False

    def service() -> None:
        nonlocal stop
        stop = True

    assert match_runtime._wait_for_start_request(
        service=service, should_stop=lambda: stop, start_request=lambda: 0,
    ) is None


def test_hardware_failure_wins_over_pending_button(monkeypatch) -> None:
    with pytest.raises(RuntimeError, match="emergency"):
        match_runtime._wait_for_start_request(
            service=Mock(side_effect=RuntimeError("emergency stop")),
            should_stop=lambda: False, start_request=lambda: 0,
        )


def test_manual_interrupt_while_waiting_is_preserved() -> None:
    with pytest.raises(KeyboardInterrupt):
        match_runtime._wait_for_start_request(
            service=Mock(side_effect=KeyboardInterrupt),
            should_stop=lambda: False, start_request=lambda: 0,
        )


def test_passive_monitor_accepts_button_without_starting_a_task() -> None:
    from manual_tests.stm32_monitor import MonitorStats, format_message

    message = StartRequest(7, 10, 0)
    stats = MonitorStats(started_timestamp_ns=0)
    stats.observe(message)
    assert format_message(message) == "START_REQUEST sequence=0"
    assert stats.odometry_count == stats.status_count == stats.reply_count == 0


def test_manual_motion_log_records_start_request(tmp_path) -> None:
    import json
    from rescue_vision.motion import ManualMotionLogWriter, inspect_manual_motion_log

    path = tmp_path / "motion.jsonl"
    writer = ManualMotionLogWriter(path)
    writer.start(timestamp_ns=0)
    try:
        writer.record_car_message(StartRequest(7, 10, 0))
    finally:
        writer.stop(timestamp_ns=20)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records[1] == {
        "log_sequence": 1, "event_type": "start_request", "timestamp_ns": 10,
        "uart_sequence": 7, "request_sequence": 0,
    }
    inspect_manual_motion_log(path)
