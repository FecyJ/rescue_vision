"""按 match 的 D2 参数推进、延时全开爪，停稳后闭爪直退。"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import math
from pathlib import Path
import time

from rescue_vision.config import AppConfig, load_runtime_config
from rescue_vision.motion import GripperCalibration, MotionController, OdometryImu, SensorFlags
from rescue_vision.motion.approach_speed import timed_push_speed_m_s
from rescue_vision.motion.stationary import StationaryMotionEvidence
from rescue_vision.motion.wheel_feedback import WheelFeedbackWindow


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
    config: AppConfig,
    gripper: GripperCalibration,
    *,
    open_delay_s: float,
    monotonic_ns: Callable[[], int] = time.monotonic_ns,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[float, float, float, float]:
    """在已打开的 UART 上推进并退区，返回开爪、首次零速、闭爪和起退的相对时间（s）。"""
    match = config.match
    profile = config.motion.action_profile
    push_deceleration_m_s2 = (match.safe_zone_d2_to_final_max_linear_deceleration_m_s2
                              or profile.linear_deceleration_m_s2)
    evidence = config.near_field_grasp
    odometry = config.motion.odometry.build_calibration()
    assert odometry is not None
    stationary = StationaryMotionEvidence(
        max_gap_ns=round(evidence.stationary_max_telemetry_gap_ms * 1e6),
        max_gyro_rad_s=evidence.stationary_max_gyro_rad_s,
        exit_gyro_rad_s=evidence.stationary_exit_gyro_rad_s,
        motion_confirm_ns=round(evidence.stationary_motion_confirm_ms * 1e6),
        encoder_tolerance_counts=evidence.stationary_encoder_tolerance_counts,
        gyro_calibration=config.motion.odometry.gyro_calibration,
    )
    feedback = WheelFeedbackWindow(
        2 * math.pi * odometry.left_wheel_radius_mm / 1000 / odometry.encoder_counts_per_revolution,
        2 * math.pi * odometry.right_wheel_radius_mm / 1000 / odometry.encoder_counts_per_revolution,
        round(profile.max_telemetry_age_s * _NS_PER_SECOND),
    )
    travel_ns = round(gripper.full_travel_time_s * _NS_PER_SECOND)
    confirm_ns = round(match.safe_zone_calibration_stop_confirm_time_s * _NS_PER_SECOND)
    stop_timeout_ns = round(evidence.stationary_wait_timeout_ms * 1e6)

    def poll() -> int:
        for message in controller.drain_messages():
            if isinstance(message, OdometryImu):
                stationary.observe(message)
                if not message.sensor_flags & SensorFlags.SAMPLE_OVERRUN:
                    feedback.observe(message)
        now_ns = monotonic_ns()
        _require_ready(controller)
        return now_ns

    def update(now_ns: int) -> None:
        controller.update(now_ns=now_ns)
        _require_ready(controller)

    def sleep_until(wake_ns: int) -> None:
        sleep(max(0, wake_ns - monotonic_ns()) / _NS_PER_SECOND)

    def drive_timed(
        speed_m_s: float, duration_s: float, *, open_delay_s: float | None = None,
    ) -> tuple[int, int, int | None]:
        controller.drive_wheel_limited(speed_m_s, 0.0)
        start_ns = monotonic_ns()
        stop_at_ns = start_ns + round(duration_s * _NS_PER_SECOND)
        open_at_ns = (None if open_delay_s is None else
                      start_ns + round(open_delay_s * _NS_PER_SECOND))
        opened_ns = None
        zero_target_ns = None
        target_m_s = speed_m_s
        had_feedback = feedback.usable(start_ns)
        while True:
            now_ns = poll()
            usable = feedback.usable(now_ns)
            if not usable and (speed_m_s < 0.0 or had_feedback
                               or now_ns - start_ns > feedback.max_age_ns):
                stage = "推进" if speed_m_s > 0.0 else "退区"
                raise RuntimeError(f"D2 {stage}运动遥测失效，{feedback.diagnostic(now_ns)}")
            had_feedback |= usable
            ending = now_ns >= stop_at_ns
            if ending:
                next_target_m_s = 0.0
            elif speed_m_s > 0.0 and usable and now_ns > start_ns:
                left, right = feedback.speeds_m_s
                measured_ns = feedback.measured_timestamp_ns
                assert left is not None and right is not None and measured_ns is not None
                age_s = (now_ns - measured_ns) / _NS_PER_SECOND
                next_target_m_s = timed_push_speed_m_s(
                    (stop_at_ns - now_ns) / _NS_PER_SECOND, speed_m_s, target_m_s, (left + right) / 2.0,
                    push_deceleration_m_s2, profile.command_wait_s + profile.execution_response_s + age_s,
                )
            else:
                next_target_m_s = target_m_s
            if next_target_m_s != target_m_s:
                target_m_s = next_target_m_s
                controller.drive_wheel_limited(target_m_s, 0.0)
                now_ns = monotonic_ns()
                if target_m_s == 0.0:
                    zero_target_ns = now_ns
            update(now_ns)
            if open_at_ns is not None and now_ns >= open_at_ns:
                controller.set_gripper_angles(gripper.open_left_angle_deg, gripper.open_right_angle_deg)
                opened_ns = monotonic_ns()
                open_at_ns = None
            if ending:
                assert zero_target_ns is not None
                return start_ns, zero_target_ns, opened_ns
            wake_ns = min(now_ns + _POLL_PERIOD_NS, stop_at_ns)
            if open_at_ns is not None:
                wake_ns = min(wake_ns, open_at_ns)
            sleep_until(wake_ns)

    def wait_stopped(stage: str, zero_target_ns: int, *, servo_ready_ns: int = 0) -> None:
        wait_started_ns = monotonic_ns()
        deadline_ns = max(wait_started_ns, servo_ready_ns) + stop_timeout_ns
        while True:
            now_ns = poll()
            update(now_ns)
            since_ns = stationary.stationary_since(now_ns)
            if (now_ns >= servo_ready_ns and since_ns is not None
                    and stationary.latest is not None
                    and stationary.latest.received_timestamp_ns - max(since_ns, zero_target_ns) >= confirm_ns
                    and controller.commanded_wheel_speeds_m_s == (0.0, 0.0)):
                return
            if now_ns >= deadline_ns:
                elapsed_s = (now_ns - wait_started_ns) / _NS_PER_SECOND
                raise RuntimeError(
                    f"D2 {stage}停稳超时，elapsed_s={elapsed_s:.3f} deadline_ns={deadline_ns} "
                    f"{stationary.diagnostic(now_ns)}"
                )
            sleep_until(min(now_ns + _POLL_PERIOD_NS, deadline_ns))

    try:
        controller.synchronize(timeout_s=config.motion.synchronization_timeout_s)
        poll()
        controller.set_acceleration_limits(
            linear_acceleration_m_s2=match.safe_zone_d2_to_final_max_linear_acceleration_m_s2,
            linear_deceleration_m_s2=match.safe_zone_d2_to_final_max_linear_deceleration_m_s2,
        )
        started_ns, push_zero_ns, opened_ns = drive_timed(
            match.safe_zone_d2_to_final_speed_m_s, match.safe_zone_d2_to_final_duration_s,
            open_delay_s=open_delay_s,
        )
        assert opened_ns is not None
        wait_stopped("推进后", push_zero_ns, servo_ready_ns=opened_ns + travel_ns)
        controller.set_gripper_angles(gripper.closed_left_angle_deg, gripper.closed_right_angle_deg)
        closed_ns = monotonic_ns()
        wait_stopped("闭爪后", push_zero_ns, servo_ready_ns=closed_ns + travel_ns)
        controller.set_acceleration_limits()
        reverse_ns, reverse_end_ns, _ = drive_timed(
            -match.return_backup_speed_m_s,
            match.safe_zone_exit_distance_m / match.return_backup_speed_m_s,
        )
        wait_stopped("退区后", reverse_end_ns)
        return (
            (opened_ns - started_ns) / _NS_PER_SECOND,
            (push_zero_ns - started_ns) / _NS_PER_SECOND,
            (closed_ns - started_ns) / _NS_PER_SECOND,
            (reverse_ns - started_ns) / _NS_PER_SECOND,
        )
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
        f"open_angles_deg={open_angles_deg} "
        f"closed_angles_deg={(gripper.closed_left_angle_deg, gripper.closed_right_angle_deg)} "
        f"reverse_speed_m_s={match.return_backup_speed_m_s:g} "
        f"reverse_nominal_distance_m={match.safe_zone_exit_distance_m:g}",
        flush=True,
    )
    if args.dry_run:
        return 0
    if not (config.uart.enabled and config.motion.enabled):
        parser.error(f"{args.config} 的 uart.enabled={config.uart.enabled}，"
                     f"motion.enabled={config.motion.enabled}，真机测试要求两者均启用。")
    if not config.motion.odometry.enabled:
        parser.error(f"{args.config} 的 motion.odometry.enabled=false，退区需要编码器和 IMU 确认停稳。")
    channel = config.uart.build_channel()
    controller = config.motion.build_controller(channel)
    assert channel is not None and controller is not None
    try:
        with channel:
            opened_s, zero_target_s, closed_s, reverse_s = run_push(
                controller, config, gripper, open_delay_s=args.open_delay_s,
            )
    except KeyboardInterrupt:
        print("测试已中断。")
        return 130
    print(f"DONE open_elapsed_s={opened_s:.3f} zero_target_elapsed_s={zero_target_s:.3f} "
          f"close_elapsed_s={closed_s:.3f} reverse_elapsed_s={reverse_s:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
