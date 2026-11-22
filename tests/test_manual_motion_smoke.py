from __future__ import annotations

from collections import deque
import struct
from pathlib import Path

import pytest

from manual_tests import motion_smoke as smoke
from rescue_vision.communication import ReceivedUartFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.motion import (
    CommandResult,
    GripperCalibration,
    GripperKinematics,
    MessageType,
    MotionController,
    MotionLimits,
    MotionSynchronizationError,
    pack_protocol_frame,
)


class FakeClock:
    def __init__(self) -> None:
        self.now_ns = 1_000_000_000
        self.sleeps: list[float] = []

    def __call__(self) -> int:
        return self.now_ns

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now_ns += round(seconds * 1e9)


class ReplyChannel:
    """Reply to the real controller without opening devices or using wall time."""

    def __init__(self, clock: FakeClock, *, acknowledge: bool = True) -> None:
        self.clock = clock
        self.acknowledge = acknowledge
        self.sent: list[tuple[int, bytes]] = []
        self.received: deque[ReceivedUartFrame] = deque()
        self.opened = False
        self.closed = False

    def __enter__(self) -> ReplyChannel:
        self.opened = True
        return self

    def __exit__(self, *_args: object) -> None:
        self.closed = True

    def send_frame(self, payload: bytes) -> None:
        self.sent.append((self.clock(), payload))
        if self.acknowledge:
            sequence = struct.unpack_from("<H", payload, 1)[0]
            reply = pack_protocol_frame(
                MessageType.COMMAND_REPLY,
                struct.pack("<HBB", sequence, payload[0], CommandResult.ACCEPTED),
            )
            self.received.append(ReceivedUartFrame(len(self.sent), self.clock(), reply))

    def receive_frame(self, timeout: float | None = None) -> ReceivedUartFrame:
        if not self.received:
            raise TimeoutError
        return self.received.popleft()


def calibration() -> GripperCalibration:
    return GripperCalibration(
        open_left_angle_deg=15,
        open_right_angle_deg=165,
        closed_left_angle_deg=75,
        closed_right_angle_deg=105,
        full_travel_time_s=0.9,
        angle_sum_deg=180,
    )


def controller_for(channel: ReplyChannel) -> MotionController:
    return MotionController(
        channel,
        MotionLimits(
            wheel_track_m=0.235,
            max_linear_velocity_m_s=0.3,
            max_angular_velocity_rad_s=1,
            max_wheel_velocity_m_s=0.3,
            max_linear_acceleration_m_s2=1.6,
            max_linear_deceleration_m_s2=4,
            max_angular_acceleration_rad_s2=34,
            max_angular_deceleration_rad_s2=50,
            max_remote_command_valid_for_ms=500,
            min_wheel_velocity_m_s=0.01,
        ),
        monotonic_ns=channel.clock,
    )


def test_sequence_sends_small_moves_gripper_angles_and_brakes_between_moves() -> None:
    clock = FakeClock()
    channel = ReplyChannel(clock)
    controller = controller_for(channel)
    smoke.run_steps(controller, smoke.build_steps(calibration()),
                    synchronization_timeout_s=1, monotonic_ns=clock, sleep=clock.sleep)

    motion_segments: list[list[tuple[int, int, int]]] = []
    angles = []
    for timestamp_ns, frame in channel.sent:
        if frame[0] == MessageType.SOFT_BRAKE:
            motion_segments.append([])
        elif frame[0] == MessageType.SET_WHEEL_SPEED:
            left, right = struct.unpack_from("<hh", frame, 3)
            if left or right:
                motion_segments[-1].append((timestamp_ns, left, right))
        elif frame[0] == MessageType.SET_GRIPPER:
            angles.append(struct.unpack_from("<HH", frame, 3))
    nonzero_segments = [segment for segment in motion_segments if segment]
    assert len(nonzero_segments) == 4
    for segment in (nonzero_segments[0], nonzero_segments[2]):
        assert all(0 < left == right <= 50 for _, left, right in segment)
    assert all(-36 <= left < 0 < right <= 36
               for _, left, right in nonzero_segments[1])
    assert all(-36 <= right < 0 < left <= 36
               for _, left, right in nonzero_segments[3])
    for segment in nonzero_segments:
        assert len(segment) >= 10  # Continuous refresh, not one command followed by sleep.
        assert max(b[0] - a[0] for a, b in zip(segment, segment[1:])) <= 50_000_000
    for previous, current in zip(nonzero_segments, nonzero_segments[1:]):
        assert current[0][0] - previous[-1][0] >= 700_000_000
    assert angles == [(7500, 10500), (1500, 16500), (7500, 10500),
                      (1500, 16500), (7500, 10500)]
    assert max(clock.sleeps) <= 0.01
    assert channel.sent[-1][1][0] == MessageType.SOFT_BRAKE
    assert controller.target_wheel_speeds_m_s == (0, 0)


def test_gripper_hold_covers_configured_travel_time() -> None:
    steps = smoke.build_steps(calibration())
    assert all(step.duration_s >= 0.9 for step in steps if step.gripper_angles_deg)


@pytest.mark.parametrize("failure", [KeyboardInterrupt, RuntimeError])
def test_interruption_brakes_and_main_releases_channel(monkeypatch, failure) -> None:
    clock = FakeClock()
    channel = ReplyChannel(clock)
    controller = controller_for(channel)
    config = load_runtime_config("configs/runtime.match.yaml")
    monkeypatch.setattr(smoke, "load_runtime_config", lambda _path: config)
    monkeypatch.setattr(type(config.uart), "build_channel", lambda _self: channel)
    monkeypatch.setattr(type(config.motion), "build_controller", lambda _self, _ch: controller)
    run_steps = smoke.run_steps

    def fail_during_motion(seconds: float) -> None:
        if any(controller.target_wheel_speeds_m_s):
            raise failure("injected during motion")
        clock.sleep(seconds)

    def run_with_clock(controller, steps, **kwargs):
        run_steps(controller, steps, **kwargs, monotonic_ns=clock, sleep=fail_during_motion)

    monkeypatch.setattr(smoke, "run_steps", run_with_clock)
    if failure is KeyboardInterrupt:
        assert smoke.main([]) == 130
    else:
        with pytest.raises(RuntimeError, match="injected during motion"):
            smoke.main([])
    assert channel.opened and channel.closed
    assert channel.sent[-1][1][0] == MessageType.SOFT_BRAKE
    assert controller.target_wheel_speeds_m_s == (0, 0)
    assert sum(frame[0] == MessageType.SET_GRIPPER for _, frame in channel.sent) == 1


def test_sync_failure_brakes_without_starting_sequence() -> None:
    clock = FakeClock()
    channel = ReplyChannel(clock, acknowledge=False)
    with pytest.raises(MotionSynchronizationError):
        smoke.run_steps(controller_for(channel), smoke.build_steps(calibration()),
                        synchronization_timeout_s=1, monotonic_ns=clock, sleep=clock.sleep)
    assert all(frame[0] == MessageType.SOFT_BRAKE for _, frame in channel.sent)


def test_lost_wheel_replies_abort_instead_of_advancing_to_next_step() -> None:
    clock = FakeClock()
    channel = ReplyChannel(clock)
    controller = controller_for(channel)

    def lose_replies_during_motion(seconds: float) -> None:
        if any(controller.target_wheel_speeds_m_s):
            channel.acknowledge = False
        clock.sleep(seconds)

    with pytest.raises(RuntimeError, match="needs_synchronization=True"):
        smoke.run_steps(controller, smoke.build_steps(calibration()),
                        synchronization_timeout_s=1, monotonic_ns=clock,
                        sleep=lose_replies_during_motion)
    assert channel.sent[-1][1][0] == MessageType.SOFT_BRAKE
    assert sum(frame[0] == MessageType.SET_GRIPPER for _, frame in channel.sent) == 1


def test_dry_run_does_not_build_hardware(monkeypatch, capsys, tmp_path) -> None:
    config = load_runtime_config("configs/runtime.match.yaml")

    def hardware_forbidden(*_args):
        pytest.fail("dry-run must not create hardware")

    monkeypatch.setattr(type(config.uart), "build_channel", hardware_forbidden)
    monkeypatch.setattr(type(config.motion), "build_controller", hardware_forbidden)
    monkeypatch.chdir(tmp_path)
    assert smoke.main(["--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "PLAN 9/9 close" in output
    assert "RUN" not in output


@pytest.mark.parametrize("args", [[], ["--parallel-gripper"]])
def test_manual_sequence_runs_and_releases_channel(monkeypatch, capsys, args) -> None:
    clock = FakeClock()
    channel = ReplyChannel(clock)
    config = load_runtime_config("configs/runtime.match.yaml")
    controller = controller_for(channel)
    monkeypatch.setattr(smoke, "load_runtime_config", lambda path: config)
    monkeypatch.setattr(type(config.uart), "build_channel", lambda _self: channel)
    monkeypatch.setattr(type(config.motion), "build_controller", lambda _self, _ch: controller)
    run_steps = smoke.run_steps

    def run_with_clock(controller, steps, **kwargs):
        run_steps(controller, steps, **kwargs, monotonic_ns=clock, sleep=clock.sleep)

    monkeypatch.setattr(smoke, "run_steps", run_with_clock)
    assert smoke._parse_args([]).config == Path("configs/runtime.match.yaml").resolve()
    assert smoke.main(args) == 0
    assert channel.opened and channel.closed
    output = capsys.readouterr().out
    assert channel.sent[-1][1][0] == MessageType.SOFT_BRAKE
    if not args:
        assert "RUN 9/9 close" in output
        assert controller.gripper_target_angles_deg == (80, 100)
    else:
        assert "RUN 1/1 parallel" in output
        packets = [frame for _, frame in channel.sent]
        assert [struct.unpack_from("<HH", frame, 3) for frame in packets
                if frame[0] == MessageType.SET_GRIPPER] == [(4446, 13554)]
        assert all(struct.unpack_from("<hh", frame, 3) == (0, 0) for frame in packets
                   if frame[0] == MessageType.SET_WHEEL_SPEED)
        left, right = controller.gripper_target_angles_deg
        geometry = GripperKinematics()
        assert geometry.left_tip_position(80 - left).y == pytest.approx(geometry.pivot_half_spacing_mm)
        assert geometry.right_tip_position(right - 100).y == pytest.approx(-geometry.pivot_half_spacing_mm)


@pytest.mark.parametrize("flag,value", [
    ("--speed-m-s", "0"), ("--forward-seconds", "-1"),
    ("--angular-velocity-rad-s", "nan"), ("--turn-seconds", "inf"),
])
def test_cli_rejects_invalid_motion_values(flag, value) -> None:
    with pytest.raises(SystemExit) as exc:
        smoke._parse_args(["--dry-run", flag, value])
    assert exc.value.code == 2
