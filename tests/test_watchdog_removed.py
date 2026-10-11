"""零看门狗字段不能丢掉状态帧或阻止受监督 match 发车。"""
from __future__ import annotations

import json
import struct
from dataclasses import replace

import pytest

from rescue_vision.app.match import MatchPreflight, MatchState
from rescue_vision.communication import ReceivedUartFrame
from rescue_vision.motion import (
    CarCommandReply, CarSystemStatus, ControllerProtocolError, ManualMotionLogWriter,
    MessageType, CommandResult, CarStopReason, SystemFlags,
    inspect_manual_motion_log, pack_protocol_frame, parse_controller_frame,
)
from test_match import make_sequence
from test_start_request import FrameChannel, controller


def status_frame(timeout_ms: int = 0, age_ms: int = 0xFFFFFFFF) -> ReceivedUartFrame:
    # Current firmware retains SYSTEM_STATUS's complete 26-byte layout.
    payload = struct.pack(
        "<HQHIHBHH", 9, 300_000_000, timeout_ms, age_ms,
        int(SystemFlags.PROTOCOL_READY | SystemFlags.MOTOR_OUTPUT_ENABLED
            | SystemFlags.GRIPPER_OUTPUT_AVAILABLE),
        CarStopReason.SOFT_BRAKE, 8000, 10000,
    )
    return ReceivedUartFrame(10, 1_000_000_000, pack_protocol_frame(MessageType.SYSTEM_STATUS, payload))


@pytest.mark.parametrize("age_ms", [0xFFFFFFFF, 0, 384378])
def test_zero_watchdog_status_preserves_age_flags_and_angles(age_ms) -> None:
    frame = status_frame(age_ms=age_ms)
    assert len(frame.payload) == 26
    status = parse_controller_frame(frame)
    assert isinstance(status, CarSystemStatus)
    assert status.watchdog_timeout_ms == 0
    assert status.last_motion_command_age_ms == (None if age_ms == 0xFFFFFFFF else age_ms)
    assert not status.watchdog_armed
    assert status.protocol_ready and status.motor_output_enabled
    assert not status.emergency_stop_latched
    assert (status.servo_left_deg, status.servo_right_deg) == (80.0, 100.0)


def test_positive_watchdog_status_still_reports_real_command_age() -> None:
    status = parse_controller_frame(status_frame(300, 25))
    assert status.watchdog_armed
    assert not replace(status, last_motion_command_age_ms=None).watchdog_armed
    with pytest.raises(ValueError, match="got -1"):
        replace(status, watchdog_timeout_ms=-1)


@pytest.mark.parametrize("timeout_ms", [0, 300])
def test_preflight_uses_status_and_ack_without_requiring_watchdog(timeout_ms) -> None:
    channel = FrameChannel()
    car = controller(channel)
    channel.frames = [status_frame(timeout_ms), ReceivedUartFrame(
        11, 1_000_000_001,
        pack_protocol_frame(MessageType.COMMAND_REPLY,
                            struct.pack("<HBB", 0, MessageType.SOFT_BRAKE, CommandResult.ACCEPTED)),
    )]
    received = []
    car.synchronize(on_message=received.append)
    status, ack = received
    assert isinstance(status, CarSystemStatus) and isinstance(ack, CarCommandReply)
    assert not status.watchdog_armed
    assert car.invalid_received_frames == 0
    checks = MatchPreflight(
        telemetry_fresh=True, controller_status_received=True,
        emergency_stop_clear=not car.emergency_stop_latched,
        zero_speed_command_accepted=car.motion_synchronized,
        camera_observation_fresh=True, ground_mapping_enabled=True,
    )
    flow = make_sequence()
    assert flow.preflight(0, checks).state is MatchState.PREFLIGHT
    assert checks.ready and checks.failed_checks == ()
    assert channel.sent[0][0] == MessageType.SOFT_BRAKE


@pytest.mark.parametrize("missing", [
    "telemetry_fresh", "controller_status_received", "emergency_stop_clear",
    "zero_speed_command_accepted", "camera_observation_fresh", "ground_mapping_enabled",
])
def test_preflight_failure_names_actual_missing_evidence(missing) -> None:
    checks = replace(MatchPreflight(True, True, True, True, True, True), **{missing: False})
    flow = make_sequence()
    decision = flow.preflight(0, checks)
    assert not checks.ready and checks.failed_checks == (missing,)
    assert decision.state is MatchState.TERMINAL_STOP
    assert decision.reason == f"preflight_failed:{missing}"


def test_removed_watchdog_does_not_bypass_crc_or_emergency() -> None:
    corrupt = bytearray(status_frame().payload)
    corrupt[-1] ^= 1
    with pytest.raises(ControllerProtocolError, match="CRC"):
        parse_controller_frame(ReceivedUartFrame(0, 0, bytes(corrupt)))
    status = replace(parse_controller_frame(status_frame()),
                     system_flags=SystemFlags.PROTOCOL_READY | SystemFlags.EMERGENCY_STOP_LATCHED)
    channel = FrameChannel()
    car = controller(channel)
    payload = struct.pack(
        "<HQHIHBHH", status.status_sequence, status.controller_timestamp_us,
        0, 0xFFFFFFFF, int(status.system_flags), CarStopReason.EMERGENCY_STOP, 8000, 10000,
    )
    channel.frames = [ReceivedUartFrame(0, 0, pack_protocol_frame(MessageType.SYSTEM_STATUS, payload))]
    car.drain_messages()
    assert car.emergency_stop_latched
    assert car.target_wheel_speeds_m_s == (0, 0)
    assert channel.sent == []


def test_motion_recording_round_trip_accepts_disabled_watchdog(tmp_path) -> None:
    path = tmp_path / "motion.jsonl"
    writer = ManualMotionLogWriter(path)
    writer.start(timestamp_ns=0)
    try:
        writer.record_car_message(parse_controller_frame(status_frame()))
    finally:
        writer.stop(timestamp_ns=2_000_000_000)
    assert inspect_manual_motion_log(path)["event_counts"]["system_status"] == 1
    event = json.loads(path.read_text().splitlines()[1])
    assert event["watchdog_timeout_ms"] == 0
    assert event["last_motion_command_age_ms"] is None
