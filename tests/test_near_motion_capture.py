from __future__ import annotations

from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rescue_vision.data.near_motion_capture import (
    ShufflePulse,
    build_shuffle_pulses,
    run_shuffle_capture,
)
from rescue_vision.motion import GripperCalibration
from rescue_vision.motion.protocol import CarCommandReply, CommandResult, MessageType
from rescue_vision.motion.stationary import StationaryMotionEvidence
from rescue_vision.motion.wheel_feedback import WheelFeedbackWindow
from test_match_capture import odometry


def test_seeded_shuffle_contains_bounded_opposite_pairs():
    def plan(seed):
        return build_shuffle_pulses(Random(seed), rounds=10, speed_m_s=0.16,
                                    turn_rad_s=1.0, max_pulse_s=0.4)

    pulses = plan(42)
    assert len(pulses) == 40
    assert pulses == plan(42)
    assert pulses != plan(43)
    for straight_or_turn, opposite in zip(pulses[::2], pulses[1::2]):
        assert bool(straight_or_turn.linear_m_s) != bool(straight_or_turn.angular_rad_s)
        assert abs(straight_or_turn.linear_m_s) <= 0.16
        assert abs(straight_or_turn.angular_rad_s) <= 1.0
        assert 0.26 <= straight_or_turn.duration_s <= 0.4
        assert opposite == ShufflePulse(-straight_or_turn.linear_m_s,
                                       -straight_or_turn.angular_rad_s, straight_or_turn.duration_s)


class Session:
    def __init__(self, poll_ms=10, frame_interval_ms=250, delivery_ms=300):
        self.ms = 1000
        self.poll_ms = poll_ms
        self.frame_interval_ms = frame_interval_ms
        self.delivery_ms = delivery_ms
        self.count = 0
        self.moving = False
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
            self.count += 10 if self.moving else 0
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
        if self.latest_frame().timestamp_ns >= started_timestamp_ns:
            self.events.append((self.ms, "capture"))

    def wait(self, duration_s):
        self.ms += min(self.poll_ms, round(duration_s * 1000))

    def load(self):
        self.ms += 800
        self.events.append((self.ms, "loaded"))

    def run(self, *, wait=None):
        run_shuffle_capture(
            self.controller, self.capture, GripperCalibration(0, 180, 80, 100, 0.1, 180),
            WheelFeedbackWindow(1e-5, 1e-5, 350_000_000),
            StationaryMotionEvidence(max_gap_ns=250_000_000, max_gyro_rad_s=0.03),
            (ShufflePulse(0.13, 0, 0.4), ShufflePulse(-0.13, 0, 0.4)),
            wait_for_load=self.load,
            sync_timeout_s=1, stationary_confirm_s=0.12, stationary_timeout_s=1.2,
            pause_s=0.175, now_ns=lambda: self.ms * 1_000_000, wait=wait or self.wait,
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


def test_rejected_close_prevents_capture_and_motion():
    session = Session()
    session.rejected = True
    with pytest.raises(RuntimeError, match="SEQUENCE_OLD"):
        session.run()
    session.controller.drive.assert_not_called()
    session.capture.start.assert_not_called()
    assert [event for _, event in session.events[-2:]] == ["brake", "stop_camera"]


@pytest.mark.parametrize("fault", ["telemetry", "camera", "interrupt"])
def test_exit_brakes_before_stopping_camera_and_never_reopens(fault):
    session = Session()

    def fail_during_motion(duration_s):
        if session.moving:
            if fault == "camera":
                session.capture.worker_error = "camera disconnected"
            elif fault == "telemetry":
                session.telemetry = False
            else:
                raise KeyboardInterrupt
        session.wait(duration_s)

    if fault == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            session.run(wait=fail_during_motion)
    else:
        with pytest.raises(RuntimeError, match="运动遥测不可用|camera disconnected"):
            session.run(wait=fail_during_motion)
    session.controller.drive.assert_called_once()
    assert session.controller.set_gripper_angles.call_count == 2
    assert [event for _, event in session.events[-2:]] == ["brake", "stop_camera"]
    if fault == "camera":
        start = next(ms for ms, event in session.events if event == "drive")
        assert (start + 400, "brake") in session.events
