from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import struct

import pytest
import yaml

from manual_tests import d2_timed_push
from rescue_vision.config import AppConfig, load_runtime_config
from rescue_vision.motion import MessageType, SensorFlags
from test_manual_motion_smoke import FakeClock, ReplyChannel, controller_for
from test_motion import odometry_frame


_VALID_SENSORS = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID | SensorFlags.IMU_VALID


def _test_config() -> AppConfig:
    config = load_runtime_config("configs/runtime.match.yaml")
    return replace(config, match=replace(
        config.match,
        safe_zone_d2_to_final_speed_m_s=0.24,
        safe_zone_d2_to_final_duration_s=0.713,
        safe_zone_exit_distance_m=0.12,
        return_backup_speed_m_s=0.2,
    ))


@pytest.mark.parametrize("open_delay_s", [0.0, 0.203, 0.713])
def test_delayed_open_then_real_stop_close_and_timed_reverse(open_delay_s, monkeypatch) -> None:
    clock = FakeClock()
    channel = ReplyChannel(clock)
    controller = controller_for(channel)
    config = _test_config()
    gripper = config.motion.gripper.build_calibration()
    assert gripper is not None
    start_ns = clock()
    last_sample_ns = start_ns
    counts = 0
    targets = []
    set_target = controller.drive_wheel_limited

    def record_target(linear_m_s, angular_rad_s):
        targets.append((clock() - start_ns, linear_m_s, angular_rad_s))
        return set_target(linear_m_s, angular_rad_s)

    def publish_odometry(seconds):
        nonlocal last_sample_ns, counts
        clock.sleep(seconds)
        if clock() - last_sample_ns < 10_000_000:
            return
        last_sample_ns = clock()
        if clock() - start_ns < 900_000_000:
            counts += 200  # The chassis keeps rolling after the forward target reaches zero.
        elif controller.commanded_wheel_speeds_m_s[0] < 0:
            counts -= 200
        channel.received.append(odometry_frame(
            0, clock(), sample_timestamp_us=clock() // 1000,
            left_encoder_count=counts, right_encoder_count=counts, sensor_flags=_VALID_SENSORS,
        ))

    monkeypatch.setattr(controller, "drive_wheel_limited", record_target)
    opened_s, push_zero_s, closed_s, reverse_s = d2_timed_push.run_push(
        controller, config, gripper, open_delay_s=open_delay_s,
        monotonic_ns=clock, sleep=publish_odometry,
    )

    assert opened_s == open_delay_s
    assert 0.67 < push_zero_s < 0.713
    assert 0.9 < closed_s < 1.2
    assert reverse_s - closed_s == pytest.approx(gripper.full_travel_time_s, abs=0.005)
    reverse_ns = round(reverse_s * 1e9)
    assert targets[0] == (0, 0.24, 0.0)
    assert targets[-3:] == [
        (round(push_zero_s * 1e9), 0.0, 0.0), (reverse_ns, -0.2, 0.0),
        (reverse_ns + 600_000_000, 0.0, 0.0),
    ]
    taper = targets[1:-3]
    assert taper and 640_000_000 <= taper[0][0] < round(push_zero_s * 1e9)
    assert 0.0 < taper[-1][1] < taper[0][1] < 0.24
    assert all(earlier[1] > later[1] for earlier, later in zip(taper, taper[1:]))
    gripper_commands = [
        (timestamp_ns - start_ns, struct.unpack_from("<HH", frame, 3))
        for timestamp_ns, frame in channel.sent if frame[0] == MessageType.SET_GRIPPER
    ]
    assert gripper_commands == [
        (round(open_delay_s * 1e9), (round(gripper.open_left_angle_deg * 100),
                                    round(gripper.open_right_angle_deg * 100))),
        (round(closed_s * 1e9), (round(gripper.closed_left_angle_deg * 100),
                                round(gripper.closed_right_angle_deg * 100))),
    ]
    wheel_commands = [
        struct.unpack_from("<hh", frame, 3)
        for _, frame in channel.sent if frame[0] == MessageType.SET_WHEEL_SPEED
    ]
    assert max(wheel_commands) == (240, 240)
    assert min(wheel_commands) == (-200, -200)
    assert wheel_commands[-1] == (0, 0)
    assert max(clock.sleeps) <= 0.005
    assert channel.sent[-1][1][0] == MessageType.SOFT_BRAKE


@pytest.mark.parametrize("feedback_fault", ["stale", "duplicate", "imu_invalid", "rolling"])
def test_push_without_confirmed_stop_cannot_close_or_reverse(feedback_fault) -> None:
    clock = FakeClock()
    channel = ReplyChannel(clock)
    config = _test_config()
    gripper = config.motion.gripper.build_calibration()
    assert gripper is not None
    start_ns = clock()

    def publish_odometry(seconds):
        clock.sleep(seconds)
        elapsed_ns = clock() - start_ns
        if feedback_fault == "stale" and elapsed_ns > 200_000_000:
            return
        moving_until_ns = start_ns + 850_000_000
        stamp_ns = min(clock(), moving_until_ns) if feedback_fault == "duplicate" else clock()
        flags = _VALID_SENSORS
        if feedback_fault == "imu_invalid" and clock() >= moving_until_ns:
            flags &= ~SensorFlags.IMU_VALID
        counts_ns = clock() if feedback_fault == "rolling" else min(clock(), moving_until_ns)
        counts = (counts_ns - start_ns) // 1000
        channel.received.append(odometry_frame(
            0, clock(), sample_timestamp_us=stamp_ns // 1000,
            left_encoder_count=counts, right_encoder_count=counts, sensor_flags=flags,
        ))

    reason = "推进运动遥测失效" if feedback_fault == "stale" else "推进后停稳超时"
    with pytest.raises(RuntimeError, match=reason):
        d2_timed_push.run_push(
            controller_for(channel), config, gripper, open_delay_s=0.2,
            monotonic_ns=clock, sleep=publish_odometry,
        )
    assert sum(frame[0] == MessageType.SET_GRIPPER for _, frame in channel.sent) == 1
    assert all(min(struct.unpack_from("<hh", frame, 3)) >= 0
               for _, frame in channel.sent if frame[0] == MessageType.SET_WHEEL_SPEED)
    assert channel.sent[-1][1][0] == MessageType.SOFT_BRAKE


def test_odometry_loss_during_exit_brakes_while_uart_replies_continue() -> None:
    clock = FakeClock()
    channel = ReplyChannel(clock)
    controller = controller_for(channel)
    config = _test_config()
    gripper = config.motion.gripper.build_calibration()
    assert gripper is not None
    start_ns = clock()
    last_sample_ns = start_ns

    def publish_odometry_until_reverse(seconds):
        nonlocal last_sample_ns
        clock.sleep(seconds)
        if controller.target_wheel_speeds_m_s[0] < 0:
            return
        last_sample_ns = clock()
        counts = min(clock() - start_ns, 850_000_000) // 1000
        channel.received.append(odometry_frame(
            0, clock(), sample_timestamp_us=clock() // 1000,
            left_encoder_count=counts, right_encoder_count=counts, sensor_flags=_VALID_SENSORS,
        ))

    with pytest.raises(RuntimeError, match="退区运动遥测失效"):
        d2_timed_push.run_push(
            controller, config, gripper, open_delay_s=0.2,
            monotonic_ns=clock, sleep=publish_odometry_until_reverse,
        )
    assert any(min(struct.unpack_from("<hh", frame, 3)) < 0
               for _, frame in channel.sent if frame[0] == MessageType.SET_WHEEL_SPEED)
    max_age_ns = round(config.motion.action_profile.max_telemetry_age_s * 1e9)
    assert max_age_ns < clock() - last_sample_ns <= max_age_ns + 5_000_000
    assert channel.sent[-1][1][0] == MessageType.SOFT_BRAKE


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, RuntimeError])
def test_interruption_before_open_brakes_and_closes_uart(monkeypatch, interruption) -> None:
    clock = FakeClock()
    channel = ReplyChannel(clock)
    controller = controller_for(channel)
    config = load_runtime_config("configs/runtime.match.yaml")
    monkeypatch.setattr(type(config.uart), "build_channel", lambda _self: channel)
    monkeypatch.setattr(type(config.motion), "build_controller", lambda _self, _channel: controller)
    run_push = d2_timed_push.run_push

    def interrupt_or_drop_replies(seconds):
        if interruption is KeyboardInterrupt:
            raise KeyboardInterrupt
        channel.acknowledge = False
        clock.sleep(seconds)

    def run_with_clock(*args, **kwargs):
        return run_push(*args, **kwargs, monotonic_ns=clock, sleep=interrupt_or_drop_replies)

    monkeypatch.setattr(d2_timed_push, "run_push", run_with_clock)
    args = ["--open-delay-s", "0.6", "--supervised-physical-stop-ready"]
    if interruption is KeyboardInterrupt:
        assert d2_timed_push.main(args) == 130
    else:
        with pytest.raises(RuntimeError, match="needs_synchronization=True"):
            d2_timed_push.main(args)
    assert channel.opened and channel.closed
    assert channel.sent[-1][1][0] == MessageType.SOFT_BRAKE
    assert all(frame[0] != MessageType.SET_GRIPPER for _, frame in channel.sent)


def test_dry_run_reads_selected_yaml_without_building_uart(tmp_path, monkeypatch, capsys) -> None:
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    raw["match"]["safe_zone_d2_to_final_speed_m_s"] = 0.19
    raw["match"]["safe_zone_d2_to_final_duration_s"] = 0.67
    raw["match"]["return_backup_speed_m_s"] = 0.3
    raw["match"]["safe_zone_exit_distance_m"] = 0.4
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_runtime_config(path)
    monkeypatch.setattr(type(config.uart), "build_channel",
                        lambda _self: pytest.fail("dry-run must not build UART"))
    assert d2_timed_push.main(["--config", str(path), "--open-delay-s", "0.3", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "speed_m_s=0.19 duration_s=0.67 open_delay_s=0.3" in output
    assert "reverse_speed_m_s=0.3 reverse_nominal_distance_m=0.4" in output


@pytest.mark.parametrize("delay", ["-0.1", "inf", "nan", "3.0"])
def test_rejects_delay_outside_push_window(delay) -> None:
    with pytest.raises(SystemExit) as exc:
        d2_timed_push.main(["--open-delay-s", delay, "--dry-run"])
    assert exc.value.code == 2
