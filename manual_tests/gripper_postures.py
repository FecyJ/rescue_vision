"""在终端输入数字，切换夹爪的标定姿态。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from rescue_vision.config import load_runtime_config
from rescue_vision.motion import MotionController


_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/runtime.match.yaml"


def _run_menu(
    postures: dict[str, tuple[str, tuple[float, float]]],
    controller: MotionController | None,
) -> None:
    for key, (name, (left_deg, right_deg)) in postures.items():
        print(f"{key}  {name}（左 {left_deg:g}°，右 {right_deg:g}°）")
    print("0 / q  退出")

    while True:
        selection = input("输入姿态编号并按 Enter：").strip()
        if selection.lower() in ("0", "q"):
            return
        if selection not in postures:
            print(f"无效编号 {selection!r}，请输入 1–{len(postures)} 或 0 退出。")
            continue

        name, (left_deg, right_deg) = postures[selection]
        if controller is not None:
            controller.drain_messages()
            if controller.emergency_stop_latched:
                raise RuntimeError("STM32 急停已锁存，夹爪测试退出。")
            controller.set_gripper_angles(left_deg, right_deg)
        status = "预览" if controller is None else "已发送"
        print(f"{status} {name}（左 {left_deg:g}°，右 {right_deg:g}°）")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG_PATH)
    parser.add_argument("--dry-run", action="store_true", help="交互预览目标角度，不打开串口。")
    args = parser.parse_args(argv)
    config = load_runtime_config(args.config)
    gripper = config.motion.gripper.build_calibration()
    if gripper is None:
        parser.error(f"{args.config} 的 motion.gripper.enabled=false")
    transport_angles_deg = gripper.transport_angles_deg
    assert transport_angles_deg is not None  # 启用的运行配置要求提供运输角度。
    postures = {
        "1": ("全开", (gripper.open_left_angle_deg, gripper.open_right_angle_deg)),
        "2": ("运输", transport_angles_deg),
        "3": ("闭合", (gripper.closed_left_angle_deg, gripper.closed_right_angle_deg)),
        "4": ("平行", gripper.parallel_angles_deg),
    }

    try:
        if args.dry_run:
            _run_menu(postures, None)
        else:
            if not (config.uart.enabled and config.motion.enabled):
                parser.error(
                    f"{args.config} 的 uart.enabled={config.uart.enabled}，"
                    f"motion.enabled={config.motion.enabled}，真机测试要求两者均启用。"
                )
            channel = config.uart.build_channel()
            assert channel is not None
            controller = config.motion.build_controller(channel)
            assert controller is not None
            print(f"配置 {args.config}，UART {config.uart.device}", flush=True)
            with channel:
                try:
                    controller.synchronize(timeout_s=config.motion.synchronization_timeout_s)
                    _run_menu(postures, controller)
                finally:
                    controller.soft_brake()
    except EOFError:
        print()
    except KeyboardInterrupt:
        print("\n测试已中断。")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
