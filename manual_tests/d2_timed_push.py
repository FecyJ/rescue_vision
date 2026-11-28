"""手摆车辆执行正式 D2 定时推进、延时平行开爪和闭爪退区。"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import replace
import math
from pathlib import Path
import time

from rescue_vision.app import EncoderTravelTracker, GripperPosture, MatchState
from rescue_vision.app.match import MatchSequence
from rescue_vision.app.match_runtime import _apply_match_motion
from rescue_vision.config import AppConfig, load_runtime_config
from rescue_vision.motion import GripperCalibration, MotionController, OdometryImu, SensorFlags
from rescue_vision.motion.heading import HeadingTracker
from rescue_vision.motion.wheel_feedback import WheelFeedbackWindow


_DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/runtime.match.yaml"
_NS_PER_SECOND = 1_000_000_000
_POLL_PERIOD_S = 0.005
_ENCODERS = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID


def run_push(
    controller: MotionController,
    config: AppConfig,
    gripper: GripperCalibration,
    *,
    initial_heading_deg: float | None = None,
    monotonic_ns: Callable[[], int] = time.monotonic_ns,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, float]:
    """在已打开的 UART 上运行正式 D2 末段，返回转段相对时间（s）。"""
    sequence, nominal_heading_rad = MatchSequence.for_timed_d2_push_trial(config)
    heading_rad = nominal_heading_rad if initial_heading_deg is None else math.radians(initial_heading_deg)
    odometry = config.motion.odometry.build_calibration()
    assert odometry is not None
    travel = EncoderTravelTracker(odometry, max_wheel_velocity_m_s=config.motion.max_wheel_velocity_m_s)
    max_age_s = config.motion.action_profile.max_telemetry_age_s
    m_per_count = 2 * math.pi / (1000 * odometry.encoder_counts_per_revolution)
    feedback = WheelFeedbackWindow(
        odometry.left_wheel_radius_mm * m_per_count,
        odometry.right_wheel_radius_mm * m_per_count,
        round(max_age_s * _NS_PER_SECOND),
    )
    heading = HeadingTracker(
        feedback.left_m_per_count, feedback.right_m_per_count, controller.limits.wheel_track_m,
        odometry.gyro_z_sign, max_age_s, gyro_calibration=config.motion.odometry.gyro_calibration,
    )
    angles = {
        GripperPosture.PARALLEL: gripper.parallel_angles_deg,
        GripperPosture.CLOSED: (gripper.closed_left_angle_deg, gripper.closed_right_angle_deg),
        GripperPosture.TRANSPORT: gripper.transport_angles_deg,
    }
    milestones: dict[str, float] = {}
    started_ns = None
    last_posture = None
    braking = False
    stop_wait_ns = round(config.near_field_grasp.stationary_wait_timeout_ms * 1e6)

    try:
        controller.synchronize(timeout_s=config.motion.synchronization_timeout_s)
        ready_deadline_ns = monotonic_ns() + round(config.motion.synchronization_timeout_s * _NS_PER_SECOND)
        while True:
            for message in controller.drain_messages():
                if not isinstance(message, OdometryImu):
                    continue
                sequence.observe_grasp_motion(message)
                delta = heading.observe(message)
                if delta.requires_visual_correction and started_ns is not None:
                    raise RuntimeError(f"D2 航向反馈失效，source={delta.source}")
                heading_rad += delta.delta_rad
                if not message.sensor_flags & SensorFlags.SAMPLE_OVERRUN:
                    if message.sensor_flags & _ENCODERS == _ENCODERS:
                        travel.submit(message)
                    feedback.observe(message)
            now_ns = monotonic_ns()
            controller.update(now_ns=now_ns)
            if (controller.emergency_stop_latched or controller.link_degraded
                    or controller.needs_synchronization):
                raise RuntimeError(f"D2 运动控制中断，{controller.synchronization_diagnostic}")
            if not feedback.usable(now_ns):
                if started_ns is not None or now_ns >= ready_deadline_ns:
                    raise RuntimeError(f"D2 运动遥测失效，{feedback.diagnostic(now_ns)}")
                sleep(_POLL_PERIOD_S)
                continue
            if started_ns is None:
                started_ns = now_ns
            decision = sequence.step(
                now_ns, perception=None, heading_rad=heading_rad, cumulative_distance_m=travel.distance_m,
                left_speed_feedback_m_s=feedback.speeds_m_s[0], right_speed_feedback_m_s=feedback.speeds_m_s[1],
                wheel_feedback_timestamp_ns=feedback.measured_timestamp_ns,
            )
            if decision.state is MatchState.TERMINAL_STOP:
                raise RuntimeError(decision.reason)
            if decision.state is MatchState.FINISH_STOP:
                return milestones
            limits = sequence.safe_zone_motion_acceleration_limits
            controller.set_acceleration_limits(
                linear_acceleration_m_s2=None if limits is None else limits.linear_acceleration_m_s2,
                linear_deceleration_m_s2=None if limits is None else limits.linear_deceleration_m_s2,
                angular_acceleration_rad_s2=None if limits is None else limits.angular_acceleration_rad_s2,
                angular_deceleration_rad_s2=None if limits is None else limits.angular_deceleration_rad_s2,
            )
            braking = _apply_match_motion(controller, decision, braking=braking)
            if decision.gripper_posture is not last_posture:
                target_angles = angles[decision.gripper_posture]
                assert target_angles is not None
                controller.set_gripper_angles(*target_angles)
                last_posture = decision.gripper_posture
            elapsed_s = (now_ns - started_ns) / _NS_PER_SECOND
            if decision.state is MatchState.TRANSPORT_FORWARD:
                if decision.gripper_posture is GripperPosture.PARALLEL:
                    milestones.setdefault("open_elapsed_s", elapsed_s)
                if decision.linear_velocity_m_s == 0:
                    milestones.setdefault("zero_target_elapsed_s", elapsed_s)
            elif decision.reason.startswith("safe_zone_d2_reposition_closing"):
                milestones.setdefault("close_elapsed_s", elapsed_s)
            elif decision.reason.startswith("noncontact=safe_zone_d2_exit_retreat") and decision.linear_velocity_m_s < 0:
                milestones.setdefault("first_retreat_elapsed_s", elapsed_s)
            elif decision.reason.startswith("noncontact=safe_zone_d2_exit_align") and decision.angular_velocity_rad_s:
                milestones.setdefault("align_elapsed_s", elapsed_s)
            elif decision.reason.startswith("safe_zone_exit_reverse_open_loop"):
                milestones.setdefault("reverse_elapsed_s", elapsed_s)

            for reason, key in (
                ("safe_zone_final_forward_waiting_for_stop", "zero_target_elapsed_s"),
                ("safe_zone_waiting_for_vehicle_stop_after_exit", "exit_zero_elapsed_s"),
            ):
                if decision.reason.startswith(reason):
                    since_s = milestones.setdefault(key, elapsed_s)
                    if elapsed_s - since_s >= stop_wait_ns / _NS_PER_SECOND:
                        raise RuntimeError(f"D2 停稳超时，elapsed_s={elapsed_s - since_s:.3f} {decision.reason}")
            sleep(_POLL_PERIOD_S)
    finally:
        controller.soft_brake()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("--open-delay-s", type=float, help="推进后平行开爪的延时（s），省略时沿用 YAML。")
    parser.add_argument("--first-retreat-distance-m", type=float, help="退区第一段的短退距离（m），省略时沿用 YAML。")
    parser.add_argument("--initial-heading-deg", type=float, help="手摆后的实际场地航向（°），默认本方入区航向。")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不打开 UART。")
    parser.add_argument(
        "--supervised-physical-stop-ready", action="store_true",
        help="确认物理急停可用，且操作员全程监督。",
    )
    args = parser.parse_args(argv)
    config = load_runtime_config(args.config)
    if args.open_delay_s is not None:
        delay_s = args.open_delay_s
        duration_s = config.match.safe_zone_d2_to_final_duration_s
        if not math.isfinite(delay_s) or not 0.0 <= delay_s <= duration_s:
            parser.error(f"--open-delay-s 必须在 [0, {duration_s:g}] s 内，收到 {delay_s!r}。")
        config = replace(config, match=replace(config.match, safe_zone_d2_to_final_open_delay_s=delay_s))
    if args.first_retreat_distance_m is not None:
        try:
            config = replace(config, match=replace(
                config.match, safe_zone_d2_exit_first_retreat_distance_m=args.first_retreat_distance_m,
            ))
        except ValueError as exc:
            parser.error(str(exc))
    if args.initial_heading_deg is not None and not math.isfinite(args.initial_heading_deg):
        parser.error(f"--initial-heading-deg 必须为有限数值，收到 {args.initial_heading_deg!r}。")
    gripper = config.motion.gripper.build_calibration()
    if gripper is None:
        parser.error(f"{args.config} 的 motion.gripper.enabled=false。")
    if not args.dry_run and not args.supervised_physical_stop_ready:
        parser.error("真机测试请在物理急停可用且全程受监督时传入 --supervised-physical-stop-ready。")
    match = config.match
    print(
        f"PLAN config={args.config} team_color={config.world.team_color.value} "
        f"speed_m_s={match.safe_zone_d2_to_final_speed_m_s:g} "
        f"duration_s={match.safe_zone_d2_to_final_duration_s:g} "
        f"open_delay_s={match.safe_zone_d2_to_final_open_delay_s:g} "
        f"first_retreat_distance_m={match.d2_exit_first_retreat_distance_m:g} "
        f"first_retreat_speed_m_s={match.safe_zone_d2_retry.retreat_speed_m_s:g} "
        f"reverse_speed_m_s={match.return_backup_speed_m_s:g} "
        f"reverse_nominal_distance_m={match.safe_zone_exit_distance_m:g}",
        flush=True,
    )
    if args.dry_run:
        return 0
    if not (config.uart.enabled and config.motion.enabled and config.motion.odometry.enabled):
        parser.error(f"{args.config} 的 UART、运动和里程计必须全部启用。")
    channel = config.uart.build_channel()
    controller = config.motion.build_controller(channel)
    assert channel is not None and controller is not None
    try:
        with channel:
            milestones = run_push(controller, config, gripper, initial_heading_deg=args.initial_heading_deg)
    except KeyboardInterrupt:
        print("测试已中断。")
        return 130
    print("DONE " + " ".join(f"{name}={elapsed:.3f}" for name, elapsed in milestones.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
