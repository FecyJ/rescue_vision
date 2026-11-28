"""按 match 的 D2 参数直行，在指定延时下发全开爪。"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import math
from pathlib import Path
import time

from rescue_vision.config import MatchRuntimeConfig, load_runtime_config
from rescue_vision.motion import MotionController


_DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/runtime.match.yaml"
_NS_PER_SECOND = 1_000_000_000
_POLL_PERIOD_NS = 5_000_000


def _require_ready(controller: MotionController) -> None:
    if (controller.emergency_stop_latched or controller.link_degraded
            or controller.needs_synchronization):
        raise RuntimeError(
            "D2 test interrupted: "
            f"emergency_stop_latched={controller.emergency_stop_latched} "
            f"link_degraded={controller.link_degraded} "
            f"needs_synchronization={controller.needs_synchronization} "
            f"{controller.synchronization_diagnostic}"
        )


def run_push(
    controller: MotionController,
    match: MatchRuntimeConfig,
    open_angles_deg: tuple[float, float],
    *,
    open_delay_s: float,
    synchronization_timeout_s: float,
    monotonic_ns: Callable[[], int] = time.monotonic_ns,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[float, float]:
    """在已打开的 UART 上推进一次，返回全开和零速目标的下发时间（相对起步，s）。"""
    try:
        controller.synchronize(timeout_s=synchronization_timeout_s)
        controller.drain_messages()
        _require_ready(controller)
        controller.set_acceleration_limits(
            linear_acceleration_m_s2=match.safe_zone_d2_to_final_max_linear_acceleration_m_s2,
            linear_deceleration_m_s2=match.safe_zone_d2_to_final_max_linear_deceleration_m_s2,
        )
        controller.drive_wheel_limited(match.safe_zone_d2_to_final_speed_m_s, 0.0)
        start_ns = monotonic_ns()
        open_at_ns = start_ns + round(open_delay_s * _NS_PER_SECOND)
        stop_at_ns = start_ns + round(match.safe_zone_d2_to_final_duration_s * _NS_PER_SECOND)
        opened_ns = zero_target_ns = None
        while True:
            controller.drain_messages()
            _require_ready(controller)
            now_ns = monotonic_ns()
            if zero_target_ns is None and now_ns >= stop_at_ns:
                controller.drive_wheel_limited(0.0, 0.0)
                zero_target_ns = monotonic_ns()
            wheel_update_sent = controller.update()
            _require_ready(controller)
            if opened_ns is None and now_ns >= open_at_ns:
                opened_ns = monotonic_ns()
                controller.set_gripper_angles(*open_angles_deg)
            if (zero_target_ns is not None and opened_ns is not None and wheel_update_sent
                    and controller.commanded_wheel_speeds_m_s == (0.0, 0.0)):
                return ((opened_ns - start_ns) / _NS_PER_SECOND,
                        (zero_target_ns - start_ns) / _NS_PER_SECOND)

            wake_ns = now_ns + _POLL_PERIOD_NS
            if opened_ns is None:
                wake_ns = min(wake_ns, open_at_ns)
            if zero_target_ns is None:
                wake_ns = min(wake_ns, stop_at_ns)
            sleep(max(0, wake_ns - monotonic_ns()) / _NS_PER_SECOND)
    finally:
        controller.soft_brake()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument(
        "--open-delay-s", type=float, required=True,
        help="从前进目标下发到全开爪命令的延时（s），可设为 0 或推进时长。",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不打开 UART。")
    parser.add_argument(
        "--supervised-physical-stop-ready", action="store_true",
        help="确认物理急停可用，且操作员全程监督。",
    )
    args = parser.parse_args(argv)
    config = load_runtime_config(args.config)
    match = config.match
    duration_s = match.safe_zone_d2_to_final_duration_s
    if not math.isfinite(args.open_delay_s) or not 0.0 <= args.open_delay_s <= duration_s:
        parser.error(f"--open-delay-s 必须在 [0, {duration_s:g}] s 内，收到 {args.open_delay_s!r}。")
    gripper = config.motion.gripper.build_calibration()
    if gripper is None:
        parser.error(f"{args.config} 的 motion.gripper.enabled=false。")
    open_angles_deg = (gripper.open_left_angle_deg, gripper.open_right_angle_deg)
    if not args.dry_run and not args.supervised_physical_stop_ready:
        parser.error("真机测试请在物理急停可用且全程受监督时传入 --supervised-physical-stop-ready。")
    print(
        f"PLAN config={args.config} speed_m_s={match.safe_zone_d2_to_final_speed_m_s:g} "
        f"duration_s={duration_s:g} open_delay_s={args.open_delay_s:g} "
        f"open_angles_deg={open_angles_deg}",
        flush=True,
    )
    if args.dry_run:
        return 0
    if not (config.uart.enabled and config.motion.enabled):
        parser.error(f"{args.config} 的 uart.enabled={config.uart.enabled}，"
                     f"motion.enabled={config.motion.enabled}，真机测试要求两者均启用。")
    channel = config.uart.build_channel()
    controller = config.motion.build_controller(channel)
    assert channel is not None and controller is not None
    try:
        with channel:
            opened_s, zero_target_s = run_push(
                controller, match, open_angles_deg, open_delay_s=args.open_delay_s,
                synchronization_timeout_s=config.motion.synchronization_timeout_s,
            )
    except KeyboardInterrupt:
        print("测试已中断。")
        return 130
    print(f"DONE open_elapsed_s={opened_s:.3f} zero_target_elapsed_s={zero_target_s:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
