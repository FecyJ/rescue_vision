"""受监督执行小幅前进、左右旋转及夹爪开合；只打开配置中的 UART。"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import time

from rescue_vision.config import load_runtime_config
from rescue_vision.motion import GripperCalibration, MotionController


_POLL_PERIOD_S = 0.01
_PAUSE_S = 0.7
_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/runtime.match.yaml"


@dataclass(frozen=True, slots=True)
class TestStep:
    name: str
    duration_s: float
    linear_velocity_m_s: float = 0.0
    angular_velocity_rad_s: float = 0.0
    gripper_angles_deg: tuple[float, float] | None = None


def build_steps(
    calibration: GripperCalibration,
    *,
    speed_m_s: float = 0.05,
    forward_seconds: float = 1.0,
    angular_velocity_rad_s: float = 0.3,
    turn_seconds: float = 0.6,
) -> tuple[TestStep, ...]:
    """生成固定测试顺序；位移/转角由速度与时长决定，不作闭环到位承诺。"""

    hold_s = max(_PAUSE_S, calibration.full_travel_time_s)
    close = TestStep(
        "close", hold_s,
        gripper_angles_deg=(
            calibration.closed_left_angle_deg, calibration.closed_right_angle_deg,
        ),
    )
    open_step = TestStep(
        "open", hold_s,
        gripper_angles_deg=(
            calibration.open_left_angle_deg, calibration.open_right_angle_deg,
        ),
    )
    forward = TestStep("forward", forward_seconds, linear_velocity_m_s=speed_m_s)
    return (
        close,
        forward,
        open_step,
        close,
        TestStep(
            "turn_left", turn_seconds,
            angular_velocity_rad_s=angular_velocity_rad_s,
        ),
        forward,
        TestStep(
            "turn_right", turn_seconds,
            angular_velocity_rad_s=-angular_velocity_rad_s,
        ),
        open_step,
        close,
    )


def _require_ready(controller: MotionController) -> None:
    if (
        controller.emergency_stop_latched
        or controller.link_degraded
        or controller.needs_synchronization
    ):
        raise RuntimeError(
            "Motion test interrupted: "
            f"emergency_stop_latched={controller.emergency_stop_latched} "
            f"link_degraded={controller.link_degraded} "
            f"needs_synchronization={controller.needs_synchronization}; "
            f"{controller.synchronization_diagnostic}"
        )


def _poll_for(
    controller: MotionController,
    duration_s: float,
    *,
    monotonic_ns: Callable[[], int],
    sleep: Callable[[float], None],
) -> None:
    deadline_ns = monotonic_ns() + round(duration_s * 1e9)
    while (now_ns := monotonic_ns()) < deadline_ns:
        # Consume queued ACK/status before update() evaluates reply age.
        controller.drain_messages()
        _require_ready(controller)
        controller.update(now_ns=monotonic_ns())
        _require_ready(controller)
        sleep(min(_POLL_PERIOD_S, (deadline_ns - now_ns) / 1e9))


def run_steps(
    controller: MotionController,
    steps: Sequence[TestStep],
    *,
    synchronization_timeout_s: float,
    monotonic_ns: Callable[[], int] = time.monotonic_ns,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """驱动已打开的通道；运动段间软刹车，任何退出路径均再次软刹车。"""

    try:
        controller.synchronize(timeout_s=synchronization_timeout_s)
        for index, step in enumerate(steps, start=1):
            print(f"RUN {index}/{len(steps)} {step.name}", flush=True)
            controller.drain_messages()
            _require_ready(controller)
            if step.gripper_angles_deg is not None:
                controller.set_gripper_angles(*step.gripper_angles_deg)
            controller.drive(step.linear_velocity_m_s, step.angular_velocity_rad_s)
            _poll_for(
                controller, step.duration_s, monotonic_ns=monotonic_ns, sleep=sleep,
            )
            if step.gripper_angles_deg is None:
                controller.soft_brake()
                controller.synchronize(timeout_s=synchronization_timeout_s)
                _poll_for(
                    controller, _PAUSE_S, monotonic_ns=monotonic_ns, sleep=sleep,
                )
    finally:
        controller.soft_brake()


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a finite value > 0, got {value!r}")
    return parsed


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--speed-m-s", type=_positive_float, default=0.05,
        help="前进速度 m/s，默认 0.05。",
    )
    parser.add_argument(
        "--forward-seconds", type=_positive_float, default=1.0,
        help="每段前进时长 s，默认 1。",
    )
    parser.add_argument(
        "--angular-velocity-rad-s", type=_positive_float, default=0.3,
        help="原地转向角速度幅值 rad/s，逆时针为正，默认 0.3。",
    )
    parser.add_argument(
        "--turn-seconds", type=_positive_float, default=0.6,
        help="每段旋转时长 s，默认 0.6。",
    )
    parser.add_argument(
        "--parallel-gripper", action="store_true",
        help="只切换到左右夹臂平行姿态，底盘保持零速。",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="仅打印动作计划，不打开串口或发送命令。",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_runtime_config(args.config)
    if not config.uart.enabled or not config.motion.enabled:
        raise RuntimeError(
            "Motion test requires uart.enabled=true and motion.enabled=true; "
            f"got uart.enabled={config.uart.enabled}, motion.enabled={config.motion.enabled}"
        )
    calibration = config.motion.gripper.build_calibration()
    if calibration is None:
        raise RuntimeError("Motion test requires motion.gripper.enabled=true; got false")
    if args.parallel_gripper:
        steps = (TestStep(
            "parallel", max(_PAUSE_S, calibration.full_travel_time_s),
            gripper_angles_deg=calibration.parallel_angles_deg,
        ),)
        final_posture = "夹爪保持平行"
    else:
        steps = build_steps(
            calibration,
            speed_m_s=args.speed_m_s,
            forward_seconds=args.forward_seconds,
            angular_velocity_rad_s=args.angular_velocity_rad_s,
            turn_seconds=args.turn_seconds,
        )
        final_posture = "夹爪保持关闭"
    print(
        f"config={args.config} device={config.uart.device} dry_run={args.dry_run}",
        flush=True,
    )
    for index, step in enumerate(steps, start=1):
        print(
            f"PLAN {index}/{len(steps)} {step.name} duration_s={step.duration_s:g} "
            f"linear_m_s={step.linear_velocity_m_s:g} "
            f"angular_rad_s={step.angular_velocity_rad_s:g} "
            f"gripper_deg={step.gripper_angles_deg}",
            flush=True,
        )
    if args.dry_run:
        return 0

    channel = config.uart.build_channel()
    controller = config.motion.build_controller(channel)
    assert channel is not None and controller is not None
    try:
        with channel:
            run_steps(
                controller, steps,
                synchronization_timeout_s=config.motion.synchronization_timeout_s,
            )
    except KeyboardInterrupt:
        print("测试已中断，已请求软刹车。", flush=True)
        return 130
    print(f"测试完成，已请求软刹车，{final_posture}。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
