from __future__ import annotations

import struct
from dataclasses import replace
from datetime import datetime
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from manual_tests import near_motion_capture as capture_cli
from rescue_vision.data.near_motion_capture import (
    ShufflePulse,
    build_shuffle_pulses,
    run_shuffle_capture,
)
from rescue_vision.motion import GripperCalibration
from rescue_vision.motion.protocol import CarCommandReply, CommandResult, MessageType, SensorFlags
from rescue_vision.motion.stationary import StationaryMotionEvidence
from rescue_vision.motion.wheel_feedback import WheelFeedbackWindow
from test_manual_motion_smoke import ReplyChannel, controller_for
from test_match_capture import odometry
from test_motion import odometry_frame


def test_cli_reuses_existing_prefix_for_distinct_timestamped_runs(tmp_path, monkeypatch, capsys):
    prefix = tmp_path / "near_shuffle_trial"
    prefix.mkdir()
    existing = prefix / "sample.jpg"
    existing.touch()
    clock = Mock()
    clock.now.side_effect = [datetime(2026, 11, 20, 14, 30, 0, usec) for usec in (100, 200)]
    monkeypatch.setattr(capture_cli, "datetime", clock)
    args = ["--dry-run", "--rounds", "1", "--seed", "42", "--output", str(prefix),
            "--speed-m-s", "0.12", "--turn-rad-s", "0.8"]

    for suffix in ("000100", "000200"):
        assert capture_cli.main(args) == 0
        output = capsys.readouterr().out
        assert str(tmp_path / f"near_shuffle_trial_20261120_143000_{suffix}") in output
        assert "线速度上限 0.12 m/s，角速度上限 0.8 rad/s" in output
    assert list(tmp_path.iterdir()) == [prefix]
    assert existing.is_file()


def test_seeded_shuffle_samples_independent_straight_turn_and_arc_segments():
    def plan(seed):
        return build_shuffle_pulses(Random(seed), rounds=10, speed_m_s=0.20,
                                    turn_rad_s=1.4, max_pulse_s=0.8)

    pulses = plan(42)
    assert len(pulses) == 40
    assert pulses == plan(42)
    assert pulses != plan(43)
    assert {(bool(pulse.linear_m_s), bool(pulse.angular_rad_s)) for pulse in pulses} == {
        (True, False), (False, True), (True, True),
    }
    for pulse in pulses:
        assert abs(pulse.linear_m_s) <= 0.20
        assert abs(pulse.angular_rad_s) <= 1.4
        assert 0.32 <= pulse.duration_s <= 0.8
    assert min(pulse.duration_s for pulse in pulses) < 0.4
    assert max(pulse.duration_s for pulse in pulses) > 0.7
    assert any(first.angular_rad_s * second.angular_rad_s > 0 for first, second in zip(pulses, pulses[1:]))
    assert any(first.angular_rad_s and second.linear_m_s and second.angular_rad_s == 0
               for first, second in zip(pulses, pulses[1:]))


def test_cli_checks_combined_wheel_speed_for_arcs(monkeypatch, capsys):
    config = capture_cli.load_runtime_config("configs/runtime.match.yaml")
    low_wheel_limit = replace(config.motion, max_wheel_velocity_m_s=0.25)
    monkeypatch.setattr(capture_cli, "load_runtime_config", lambda _: replace(config, motion=low_wheel_limit))

    with pytest.raises(SystemExit) as error:
        capture_cli.main(["--dry-run", "--speed-m-s", "0.20", "--turn-rad-s", "1.4"])

    assert error.value.code == 2
    assert "弧线外轮最高 0.3645 m/s" in capsys.readouterr().err


class Session:
    def __init__(self, poll_ms=10, frame_interval_ms=250, delivery_ms=300):
        self.ms = 1000
        self.poll_ms = poll_ms
        self.frame_interval_ms = frame_interval_ms
        self.delivery_ms = delivery_ms
        self.count = 0
        self.moving = False
        self.brake_tail_ms = 0
        self.brake_tail_until_ms = 0
        self.pending = []
        self.events = []
        self.camera_started_ms = None
        self.last_telemetry_ms = 0
        self.telemetry = True
        self.rejected = False
        self.capture = Mock(worker_error=None)
        self.capture.start.side_effect = self.start_camera
        self.capture.latest_frame.side_effect = self.latest_frame
        self.capture.poll.side_effect = self.submit
        self.capture.stop.side_effect = lambda: self.events.append((self.ms, "stop_camera"))
        self.controller = Mock(emergency_stop_latched=False, link_degraded=False,
                               needs_synchronization=False, synchronization_diagnostic="test")
        self.controller.synchronize.side_effect = lambda **_: self.brake()
        self.controller.soft_brake.side_effect = self.brake
        self.controller.drain_messages.side_effect = self.drain
        self.controller.set_gripper_angles.side_effect = self.gripper
        self.controller.drive.side_effect = self.drive
        self.controller.update.side_effect = lambda **_: self.events.append((self.ms, "update"))

    def brake(self):
        if self.moving:
            self.brake_tail_until_ms = self.ms + self.brake_tail_ms
        self.moving = False
        self.events.append((self.ms, "brake"))

    def drive(self, *_):
        self.moving = True
        self.events.append((self.ms, "drive"))

    def gripper(self, left, right):
        self.events.append((self.ms, (left, right)))
        result = (CommandResult.SEQUENCE_OLD if self.rejected and left == 80
                  else CommandResult.ACCEPTED)
        self.pending.append(CarCommandReply(1, self.ms * 1_000_000, 1,
                                            MessageType.SET_GRIPPER, result))

    def drain(self):
        pending, self.pending = self.pending, []
        if self.telemetry and self.ms > self.last_telemetry_ms:
            self.last_telemetry_ms = self.ms
            wheels_moving = self.moving or self.ms < self.brake_tail_until_ms
            self.count += 10 if wheels_moving else 0
            pending.append(odometry(self.ms, count=self.count, angular=0.4 if self.moving else 0))
        return pending

    def start_camera(self):
        self.camera_started_ms = self.ms
        self.events.append((self.ms, "start_camera"))

    def latest_frame(self):
        elapsed_ms = self.ms - self.camera_started_ms - self.delivery_ms
        # Initially deliver a pre-close frame, then publish on the independent camera clock.
        frame_ms = self.camera_started_ms + elapsed_ms // self.frame_interval_ms * self.frame_interval_ms
        return SimpleNamespace(timestamp_ns=frame_ms * 1_000_000)

    def submit(self, *, started_timestamp_ns):
        assert started_timestamp_ns == self.camera_started_ms * 1_000_000
        frame = self.capture.latest_frame()
        if frame is not None and frame.timestamp_ns >= started_timestamp_ns:
            self.events.append((self.ms, "capture"))

    def wait(self, duration_s):
        self.ms += min(self.poll_ms, round(duration_s * 1000))

    def load(self):
        self.ms += 800
        self.events.append((self.ms, "loaded"))

    def run(self, *, wait=None, gripper_travel_s=0.1):
        run_shuffle_capture(
            self.controller, self.capture, GripperCalibration(0, 180, 80, 100, gripper_travel_s, 180),
            WheelFeedbackWindow(1e-5, 1e-5, 350_000_000),
            StationaryMotionEvidence(max_gap_ns=250_000_000, max_gyro_rad_s=0.03),
            (ShufflePulse(0.13, 0, 0.4), ShufflePulse(-0.13, 0.3, 0.4)),
            wait_for_load=self.load,
            sync_timeout_s=1, stationary_confirm_s=0.12, pause_s=0.175,
            now_ns=lambda: self.ms * 1_000_000, wait=wait or self.wait,
        )


@pytest.mark.parametrize("poll_ms,frame_interval_ms,delivery_ms", [(5, 250, 300), (10, 400, 600)])
def test_load_then_close_before_motion_and_capture_without_waiting_for_each_frame(
    poll_ms, frame_interval_ms, delivery_ms,
):
    session = Session(poll_ms, frame_interval_ms, delivery_ms)
    session.run()
    events = session.events
    def first(event):
        return next(ms for ms, value in events if value == event)

    assert first((0, 180)) < first("loaded") < first((80, 100))
    assert first("start_camera") - first((80, 100)) >= 100
    assert first("drive") - first("start_camera") == delivery_ms
    starts = [ms for ms, event in events if event == "drive"]
    assert len(starts) == 2
    for start in starts:
        end = next(ms for ms, event in events if event == "brake" and ms > start)
        assert end - start == 400
        assert sum(start < ms < end and event == "update" for ms, event in events) >= 39
        assert any(start < ms < end and event == "capture" for ms, event in events)
    assert 575 <= starts[1] - starts[0] <= 585
    assert events[-2][1] == "brake"
    assert events[-1][1] == "stop_camera"
    assert session.controller.set_gripper_angles.call_count == 2


def test_brake_tail_outlasting_match_budget_resumes_on_real_standstill_evidence():
    session = Session(poll_ms=5, frame_interval_ms=400, delivery_ms=600)
    session.brake_tail_ms = 2400
    session.run()

    first, second = [ms for ms, event in session.events if event == "drive"]
    first_brake = next(ms for ms, event in session.events if event == "brake" and ms > first)
    assert 2520 <= second - first_brake <= 2600
    assert any(first_brake < ms < second and event == "capture" for ms, event in session.events)


def test_extended_encoder_motion_keeps_capturing_and_resumes_after_stopping(capsys):
    session = Session()
    session.brake_tail_ms = 7000
    session.run()

    first, second = [ms for ms, event in session.events if event == "drive"]
    assert 7520 <= second - first <= 7600
    assert any(first + 6500 < ms < second and event == "capture" for ms, event in session.events)
    assert "已等待停稳 6.00 s，继续等待" in capsys.readouterr().out
    assert session.events[-1][1] == "stop_camera"


def test_operator_moving_vehicle_during_loading_delays_closing_until_stopped():
    session = Session()
    load = session.load

    def load_while_moving():
        load()
        session.brake_tail_until_ms = session.ms + 7000

    session.load = load_while_moving
    session.run()

    closed_ms = next(ms for ms, event in session.events if event == (80, 100))
    loaded_ms = next(ms for ms, event in session.events if event == "loaded")
    assert 7120 <= closed_ms - loaded_ms <= 7200
    assert session.controller.drive.call_count == 2


def test_first_frame_can_arrive_after_thirteen_seconds_of_camera_startup():
    session = Session()

    def first_frame_after_startup():
        if session.ms - session.camera_started_ms >= 13_000:
            return SimpleNamespace(timestamp_ns=session.ms * 1_000_000)
        return None

    session.capture.latest_frame.side_effect = first_frame_after_startup
    session.run()

    first_drive = next(ms for ms, event in session.events if event == "drive")
    assert first_drive - session.camera_started_ms == 13_000


def test_frame_gap_during_capture_does_not_end_motion_or_capture():
    session = Session()
    session.brake_tail_ms = 4000

    def camera_after_gap():
        elapsed_ms = session.ms - session.camera_started_ms
        if 300 <= elapsed_ms < 5100:
            return SimpleNamespace(timestamp_ns=session.camera_started_ms * 1_000_000)
        return session.latest_frame()

    session.capture.latest_frame.side_effect = camera_after_gap
    session.run()

    assert session.controller.drive.call_count == 2
    assert session.capture.stop.call_count == 1


@pytest.mark.parametrize("drop_motion_replies", [False, True])
def test_long_load_on_real_controller_with_uart_reply_eviction(drop_motion_replies, capsys):
    session = Session()

    class TelemetryChannel(ReplyChannel):
        last_telemetry_ns = None
        loading_finished = False
        speed_mm_s = (0, 0)
        encoder_counts = (0, 0)

        def send_frame(self, payload):
            self.acknowledge = True
            if payload[0] == MessageType.SET_WHEEL_SPEED:
                self.speed_mm_s = struct.unpack_from("<hh", payload, 3)
                self.acknowledge = not (drop_motion_replies and self.loading_finished)
            elif payload[0] == MessageType.SOFT_BRAKE:
                self.speed_mm_s = (0, 0)
            super().send_frame(payload)

        def receive_frame(self, timeout=None):
            current_ns = self.clock()
            if self.received or current_ns == self.last_telemetry_ns:
                return super().receive_frame(timeout=timeout)
            self.last_telemetry_ns = current_ns
            left, right = self.encoder_counts
            self.encoder_counts = (left + self.speed_mm_s[0], right + self.speed_mm_s[1])
            return odometry_frame(
                0, current_ns, sample_timestamp_us=current_ns // 1000,
                left_encoder_count=self.encoder_counts[0], right_encoder_count=self.encoder_counts[1],
                sensor_flags=(SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID
                              | SensorFlags.IMU_VALID),
            )

    channel = TelemetryChannel(lambda: session.ms * 1_000_000)
    session.controller = controller_for(channel)

    def load():
        # Waiting at input() leaves the oldest UART replies behind the latest telemetry.
        session.ms += 30_000
        channel.received.clear()
        channel.loading_finished = True

    session.load = load
    if drop_motion_replies:
        def wait_until_operator_stops(duration_s):
            if session.camera_started_ms is not None and session.ms - session.camera_started_ms >= 1200:
                raise KeyboardInterrupt
            session.wait(duration_s)

        with pytest.raises(KeyboardInterrupt):
            session.run(gripper_travel_s=0.12, wait=wait_until_operator_stops)
        assert "继续采图" in capsys.readouterr().out
        last_motion_ns = max(timestamp_ns for timestamp_ns, payload in channel.sent
                             if payload[0] == MessageType.SET_WHEEL_SPEED)
        assert any(ms * 1_000_000 > last_motion_ns + 200_000_000 and event == "capture"
                   for ms, event in session.events)
    else:
        session.run(gripper_travel_s=0.12)

    commands = [payload for _, payload in channel.sent]
    close_index = next(index for index, payload in enumerate(commands)
                       if payload[0] == MessageType.SET_GRIPPER
                       and struct.unpack_from("<HH", payload, 3) == (8000, 10000))
    first_wheel_index = next(index for index, payload in enumerate(commands)
                             if payload[0] == MessageType.SET_WHEEL_SPEED)
    assert close_index < first_wheel_index
    speeds = [struct.unpack_from("<hh", payload, 3) for payload in commands
              if payload[0] == MessageType.SET_WHEEL_SPEED]
    assert any(left > 0 and right > 0 for left, right in speeds)
    assert any(left < right < 0 for left, right in speeds) == (not drop_motion_replies)
    assert commands[-1][0] == MessageType.SOFT_BRAKE
    assert [event for _, event in session.events[-1:]] == ["stop_camera"]


def test_rejected_close_prevents_capture_and_motion():
    session = Session()
    session.rejected = True
    with pytest.raises(RuntimeError, match="SEQUENCE_OLD"):
        session.run()
    session.controller.drive.assert_not_called()
    session.capture.start.assert_not_called()
    assert [event for _, event in session.events[-2:]] == ["brake", "stop_camera"]


def test_telemetry_gap_brakes_and_resumes_on_new_telemetry():
    session = Session()
    resume_ms = None

    def interrupt_telemetry(duration_s):
        nonlocal resume_ms
        if session.moving and resume_ms is None:
            session.telemetry = False
            resume_ms = session.ms + 800
        if resume_ms is not None and session.ms >= resume_ms:
            session.telemetry = True
        session.wait(duration_s)

    session.run(wait=interrupt_telemetry)

    first, second = [ms for ms, event in session.events if event == "drive"]
    first_brake = next(ms for ms, event in session.events if event == "brake" and ms > first)
    assert first_brake - first < 400
    assert second >= resume_ms + 120


@pytest.mark.parametrize("fault", ["camera", "interrupt"])
def test_exit_brakes_before_stopping_camera_and_never_reopens(fault):
    session = Session()

    def fail_during_motion(duration_s):
        if session.moving:
            if fault == "camera":
                session.capture.worker_error = "camera disconnected"
            else:
                raise KeyboardInterrupt
        session.wait(duration_s)

    if fault == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            session.run(wait=fail_during_motion)
    else:
        with pytest.raises(RuntimeError, match="camera disconnected"):
            session.run(wait=fail_during_motion)
    session.controller.drive.assert_called_once()
    assert session.controller.set_gripper_angles.call_count == 2
    assert [event for _, event in session.events[-2:]] == ["brake", "stop_camera"]
    if fault == "camera":
        start = next(ms for ms, event in session.events if event == "drive")
        assert (start + 400, "brake") in session.events
