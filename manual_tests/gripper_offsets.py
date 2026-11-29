"""从现场找到的闭爪舵机目标角换算左右零位偏置。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from rescue_vision.config import load_runtime_config


_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/runtime.match.yaml"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG_PATH)
    args = parser.parse_args(argv)
    gripper = load_runtime_config(args.config).motion.gripper
    calibration = gripper.build_calibration()
    if calibration is None:
        parser.error(f"{args.config} 的 motion.gripper.enabled=false")
    assert gripper.closed_left_angle_deg is not None
    assert gripper.closed_right_angle_deg is not None

    print(f"配置 {args.config}")
    print(f"当前闭爪目标角 左 {calibration.closed_left_angle_deg:g}°，"
          f"右 {calibration.closed_right_angle_deg:g}°")
    print("输入实际能闭合时的左右舵机目标角，单位为度，以空格或逗号分隔。输入 q 退出。")

    while True:
        try:
            line = input("左角 右角 > ").strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print()
            return 130
        if line.lower() == "q":
            return 0

        try:
            left, right = map(float, line.replace(",", " ").replace("，", " ").split())
        except ValueError:
            print(f"请输入两个数字，收到 {line!r}。")
            continue
        if not (0 <= left <= 180 and 0 <= right <= 180):
            print(f"左右舵机目标角须在 0° 到 180° 之间，收到 {left:g}°、{right:g}°。")
            continue

        left_offset = left - gripper.closed_left_angle_deg
        right_offset = right - gripper.closed_right_angle_deg
        print("对应的 motion.gripper 偏置：")
        print(f"    left_offset_deg: {left_offset:.12g}")
        print(f"    right_offset_deg: {right_offset:.12g}")
        try:
            replace(gripper, left_offset_deg=left_offset, right_offset_deg=right_offset).build_calibration()
        except ValueError as exc:
            print(f"这组偏置超出当前标定的可用范围，换一组角度再试。{exc}")


if __name__ == "__main__":
    raise SystemExit(main())
