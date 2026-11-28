from __future__ import annotations

from dataclasses import replace
import math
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
        config.match, safe_zone_d2_to_final_speed_m_s=.24, safe_zone_d2_to_final_duration_s=.713,
        safe_zone_d2_exit_first_retreat_distance_m=.08, safe_zone_exit_distance_m=.12, return_backup_speed_m_s=.2,
        safe_zone_d2_retry=replace(config.match.safe_zone_d2_retry, retreat_speed_m_s=.16),
    ))


def _odometry_feed(clock, channel, controller, config, *, stop=lambda: False):
    calibration = config.motion.odometry.build_calibration()
    assert calibration is not None
    scale = calibration.encoder_counts_per_revolution / (2 * math.pi / 1000)
    left_count = right_count = 0.

    def publish(seconds):
        nonlocal left_count, right_count
        clock.sleep(seconds)
        if stop():
            return
        left, right = controller.commanded_wheel_speeds_m_s
        left_count += left * seconds * scale / calibration.left_wheel_radius_mm
        right_count += right * seconds * scale / calibration.right_wheel_radius_mm
        angular = (right - left) / controller.limits.wheel_track_m / calibration.gyro_z_sign
        channel.received.append(odometry_frame(
            0, clock(), sample_timestamp_us=clock() // 1000,
            left_encoder_count=round(left_count), right_encoder_count=round(right_count),
            sensor_flags=_VALID_SENSORS, gyro_z_urad_s=round(angular * 1e6),
        ))
    return publish


@pytest.mark.parametrize("open_delay_s", [0., .203, .713])
def test_manual_push_runs_the_formal_exit_with_real_feedback(open_delay_s):
    clock = FakeClock()
    channel = ReplyChannel(clock)
    controller = controller_for(channel)
    config = _test_config()
    config = replace(config, match=replace(config.match, safe_zone_d2_to_final_open_delay_s=open_delay_s))
    gripper = config.motion.gripper.build_calibration()
    assert gripper is not None
    times = d2_timed_push.run_push(
        controller, config, gripper, initial_heading_deg=85.,
        monotonic_ns=clock, sleep=_odometry_feed(clock, channel, controller, config),
    )
    assert times["open_elapsed_s"] == pytest.approx(open_delay_s, abs=.005)
    assert times["zero_target_elapsed_s"] <= .713 + .005
    assert times["first_retreat_elapsed_s"] - times["close_elapsed_s"] >= gripper.full_travel_time_s - .001
    assert times["first_retreat_elapsed_s"] < times["align_elapsed_s"] < times["reverse_elapsed_s"]

    gripper_commands = [struct.unpack_from("<HH", frame, 3)
                        for _, frame in channel.sent if frame[0] == MessageType.SET_GRIPPER]
    parallel_angles = tuple(round(angle * 100) for angle in gripper.parallel_angles_deg)
    closed_angles = (round(gripper.closed_left_angle_deg * 100), round(gripper.closed_right_angle_deg * 100))
    assert gripper_commands[-2:] == [parallel_angles, closed_angles]
    assert channel.sent[-1][1][0] == MessageType.SOFT_BRAKE


def test_no_odometry_refuses_to_start():
    clock = FakeClock()
    channel = ReplyChannel(clock)
    config = _test_config()
    gripper = config.motion.gripper.build_calibration()
    assert gripper is not None
    with pytest.raises(RuntimeError, match="运动遥测失效"):
        d2_timed_push.run_push(controller_for(channel), config, gripper, monotonic_ns=clock, sleep=clock.sleep)
    assert all(frame[0] == MessageType.SOFT_BRAKE or (
        frame[0] == MessageType.SET_WHEEL_SPEED and struct.unpack_from("<hh", frame, 3) == (0, 0)
    ) for _, frame in channel.sent)


def test_odometry_loss_during_reverse_brakes_even_with_uart_replies():
    clock = FakeClock()
    channel = ReplyChannel(clock)
    controller = controller_for(channel)
    config = _test_config()
    gripper = config.motion.gripper.build_calibration()
    assert gripper is not None
    with pytest.raises(RuntimeError, match="运动遥测失效"):
        d2_timed_push.run_push(
            controller, config, gripper, monotonic_ns=clock,
            sleep=_odometry_feed(clock, channel, controller, config,
                                 stop=lambda: controller.target_wheel_speeds_m_s[0] <= -.2),
        )
    assert any(min(struct.unpack_from("<hh", frame, 3)) < 0
               for _, frame in channel.sent if frame[0] == MessageType.SET_WHEEL_SPEED)
    assert channel.sent[-1][1][0] == MessageType.SOFT_BRAKE


def test_interruption_closes_uart(monkeypatch):
    clock = FakeClock()
    channel = ReplyChannel(clock)
    config = _test_config()
    monkeypatch.setattr(type(config.uart), "build_channel", lambda _self: channel)
    monkeypatch.setattr(type(config.motion), "build_controller", lambda _self, _channel: controller_for(channel))
    run_push = d2_timed_push.run_push

    def interrupt(_seconds):
        raise KeyboardInterrupt

    def run_with_clock(*args, **kwargs):
        return run_push(*args, **kwargs, monotonic_ns=clock, sleep=interrupt)

    monkeypatch.setattr(d2_timed_push, "run_push", run_with_clock)
    assert d2_timed_push.main(["--open-delay-s", "0.6", "--supervised-physical-stop-ready"]) == 130
    assert channel.opened and channel.closed
    assert channel.sent[-1][1][0] == MessageType.SOFT_BRAKE


def test_dry_run_previews_yaml_and_cli_overrides_without_uart(tmp_path, monkeypatch, capsys):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    raw["match"]["safe_zone_d2_to_final_speed_m_s"] = .19
    raw["match"]["safe_zone_d2_to_final_duration_s"] = .67
    raw["match"]["safe_zone_d2_to_final_open_delay_s"] = .3
    raw["match"]["safe_zone_d2_exit_first_retreat_distance_m"] = .18
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_runtime_config(path)
    monkeypatch.setattr(type(config.uart), "build_channel",
                        lambda _self: pytest.fail("dry-run must not build UART"))
    args = ["--config", str(path), "--dry-run"]
    assert d2_timed_push.main(args) == 0
    output = capsys.readouterr().out
    assert "speed_m_s=0.19 duration_s=0.67 open_delay_s=0.3 first_retreat_distance_m=0.18" in output
    assert d2_timed_push.main(args + ["--open-delay-s", ".6", "--first-retreat-distance-m", ".21"]) == 0
    assert "open_delay_s=0.6 first_retreat_distance_m=0.21" in capsys.readouterr().out


@pytest.mark.parametrize("flag,value", [
    ("--open-delay-s", "-.1"), ("--open-delay-s", "nan"), ("--open-delay-s", "3"),
    ("--first-retreat-distance-m", "0"), ("--first-retreat-distance-m", "inf"),
])
def test_rejects_invalid_override(flag, value):
    with pytest.raises(SystemExit) as exc:
        d2_timed_push.main([flag, value, "--dry-run"])
    assert exc.value.code == 2
