from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import struct

import pytest
import yaml

from manual_tests import d2_timed_push
from rescue_vision.config import load_runtime_config
from rescue_vision.motion import MessageType
from test_manual_motion_smoke import FakeClock, ReplyChannel, controller_for


@pytest.mark.parametrize("open_delay_s", [0.0, 0.203, 0.713])
def test_open_command_does_not_change_the_timed_forward_target(open_delay_s, monkeypatch) -> None:
    clock = FakeClock()
    channel = ReplyChannel(clock)
    controller = controller_for(channel)
    match = replace(
        load_runtime_config("configs/runtime.match.yaml").match,
        safe_zone_d2_to_final_speed_m_s=0.24,
        safe_zone_d2_to_final_duration_s=0.713,
    )
    start_ns = clock()
    targets = []
    set_target = controller.drive_wheel_limited

    def record_target(linear_m_s, angular_rad_s):
        targets.append((clock() - start_ns, linear_m_s, angular_rad_s))
        return set_target(linear_m_s, angular_rad_s)

    monkeypatch.setattr(controller, "drive_wheel_limited", record_target)
    assert d2_timed_push.run_push(
        controller, match, (6, 162), open_delay_s=open_delay_s,
        synchronization_timeout_s=1, monotonic_ns=clock, sleep=clock.sleep,
    ) == (open_delay_s, 0.713)

    assert targets == [(0, 0.24, 0.0), (713_000_000, 0.0, 0.0)]
    gripper_commands = [
        (timestamp_ns - start_ns, struct.unpack_from("<HH", frame, 3))
        for timestamp_ns, frame in channel.sent if frame[0] == MessageType.SET_GRIPPER
    ]
    assert gripper_commands == [(round(open_delay_s * 1e9), (600, 16200))]
    wheel_commands = [
        struct.unpack_from("<hh", frame, 3)
        for _, frame in channel.sent if frame[0] == MessageType.SET_WHEEL_SPEED
    ]
    assert max(wheel_commands) == (240, 240)
    assert wheel_commands[-1] == (0, 0)
    assert max(clock.sleeps) <= 0.005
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
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_runtime_config(path)
    monkeypatch.setattr(type(config.uart), "build_channel",
                        lambda _self: pytest.fail("dry-run must not build UART"))
    assert d2_timed_push.main(["--config", str(path), "--open-delay-s", "0.3", "--dry-run"]) == 0
    assert "speed_m_s=0.19 duration_s=0.67 open_delay_s=0.3" in capsys.readouterr().out


@pytest.mark.parametrize("delay", ["-0.1", "inf", "nan", "3.0"])
def test_rejects_delay_outside_push_window(delay) -> None:
    with pytest.raises(SystemExit) as exc:
        d2_timed_push.main(["--open-delay-s", delay, "--dry-run"])
    assert exc.value.code == 2
