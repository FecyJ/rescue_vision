from __future__ import annotations

from unittest.mock import MagicMock, Mock, call

import pytest

from manual_tests import gripper_postures
from rescue_vision.config import load_runtime_config
from rescue_vision.motion import MotionController


def test_numbers_send_configured_postures_in_input_order(monkeypatch, capsys) -> None:
    config = load_runtime_config("configs/runtime.match.yaml")
    gripper = config.motion.gripper.build_calibration()
    assert gripper is not None
    controller = Mock(spec=MotionController, emergency_stop_latched=False)
    channel = MagicMock()
    monkeypatch.setattr(type(config.uart), "build_channel", lambda _self: channel)
    monkeypatch.setattr(type(config.motion), "build_controller", lambda _self, _: controller)
    inputs = iter(("2", "99", " 1 ", "4", "3", "2", "q"))
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    assert gripper_postures.main([]) == 0

    angles = [call.args for call in controller.set_gripper_angles.call_args_list]
    assert angles == [
        gripper.transport_angles_deg,
        (gripper.open_left_angle_deg, gripper.open_right_angle_deg),
        gripper.parallel_angles_deg,
        (gripper.closed_left_angle_deg, gripper.closed_right_angle_deg),
        gripper.transport_angles_deg,
    ]
    assert controller.mock_calls == [
        call.synchronize(timeout_s=config.motion.synchronization_timeout_s),
        call.drain_messages(), call.set_gripper_angles(*angles[0]),
        call.drain_messages(), call.set_gripper_angles(*angles[1]),
        call.drain_messages(), call.set_gripper_angles(*angles[2]),
        call.drain_messages(), call.set_gripper_angles(*angles[3]),
        call.drain_messages(), call.set_gripper_angles(*angles[4]),
        call.soft_brake(),
    ]
    channel.__enter__.assert_called_once()
    channel.__exit__.assert_called_once()
    assert "无效编号 '99'" in capsys.readouterr().out


@pytest.mark.parametrize("interrupt, exit_code", [(EOFError, 0), (KeyboardInterrupt, 130)])
def test_interrupted_input_brakes_and_closes_uart(monkeypatch, interrupt, exit_code) -> None:
    config = load_runtime_config("configs/runtime.match.yaml")
    controller = Mock(spec=MotionController)
    channel = MagicMock()
    monkeypatch.setattr(type(config.uart), "build_channel", lambda _self: channel)
    monkeypatch.setattr(type(config.motion), "build_controller", lambda _self, _: controller)
    monkeypatch.setattr("builtins.input", Mock(side_effect=interrupt))

    assert gripper_postures.main([]) == exit_code

    controller.set_gripper_angles.assert_not_called()
    controller.soft_brake.assert_called_once()
    channel.__exit__.assert_called_once()


def test_dry_run_previews_without_building_uart(monkeypatch, capsys) -> None:
    config = load_runtime_config("configs/runtime.match.yaml")
    build_channel = Mock()
    monkeypatch.setattr(type(config.uart), "build_channel", build_channel)
    inputs = iter(("4", "0"))
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    assert gripper_postures.main(["--dry-run"]) == 0

    build_channel.assert_not_called()
    output = capsys.readouterr().out
    assert "1  全开（左 6°，右 162°）" in output
    assert "2  运输（左 69°，右 99°）" in output
    assert "3  闭合（左 86°，右 82°）" in output
    assert "预览 平行（左 46°，右 122°）" in output
