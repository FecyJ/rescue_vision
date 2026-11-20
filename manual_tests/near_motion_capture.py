"""手动装料后闭爪随机短动，自动采集近场原图。"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
from math import isfinite, tau
from pathlib import Path
from random import Random, SystemRandom

from rescue_vision.camera.build import build_camera_source
from rescue_vision.config import load_runtime_config
from rescue_vision.data.match_capture import MatchCaptureConfig, MatchDatasetCapture
from rescue_vision.data.near_camera_capture import NearCameraCapture
from rescue_vision.data.near_motion_capture import build_shuffle_pulses, run_shuffle_capture
from rescue_vision.motion.stationary import StationaryMotionEvidence
from rescue_vision.motion.wheel_feedback import WheelFeedbackWindow


def _positive(value: str) -> float:
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(f"需要有限正数，收到 {value!r}")
    return number


def _wait_for_load() -> None:
    try:
        input("底盘已停稳，夹爪已执行张开。放入本批物块，手离开夹爪并退出车辆活动范围后按 Enter。\n")
    except EOFError as exc:
        raise RuntimeError("装料确认需要交互式终端输入") from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/runtime.match.yaml")
    parser.add_argument("--output", type=Path, help="照片目录前缀，自动追加时间戳，默认 data/时间戳_near_shuffle")
    parser.add_argument("--rounds", type=int, default=10, help="随机动作轮数，每轮 4 段，默认 10")
    parser.add_argument("--speed-m-s", type=_positive, default=0.20, help="车体线速度上限 m/s，默认 0.20")
    parser.add_argument("--turn-rad-s", type=_positive, default=1.4, help="车体角速度上限 rad/s，默认 1.4")
    parser.add_argument("--max-pulse-s", type=_positive, default=0.8, help="单段运动时长上限 s，默认 0.8")
    parser.add_argument("--pause-s", type=_positive, default=0.35, help="每段制动后最短停顿 s，默认 0.35")
    parser.add_argument("--settle-timeout-s", type=_positive, default=6.0,
                        help="从开始等待到确认停稳的时限 s，默认 6，可按实车制动时间调节")
    parser.add_argument("--camera-start-timeout-s", type=_positive, default=12.0,
                        help="相机启动至首张可用近场图的时限 s，默认 12")
    parser.add_argument("--capture-hz", type=_positive, default=4.0, help="采样频率上限 Hz，默认 4")
    parser.add_argument("--seed", type=int, help="复现指令序列的随机种子，省略时随机生成")
    parser.add_argument("--dry-run", action="store_true", help="只打印指令序列，不打开设备")
    parser.add_argument("--supervised-physical-stop-ready", action="store_true", help="确认物理急停可用且全程监督")
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error(f"--rounds 必须为正整数，收到 {args.rounds}")
    if not args.dry_run and not args.supervised_physical_stop_ready:
        parser.error("实车采集需要 --supervised-physical-stop-ready")

    config = load_runtime_config(args.config)
    motion = config.motion
    near_camera = config.near_camera
    gripper = motion.gripper.build_calibration()
    odometry = motion.odometry.build_calibration()
    if near_camera is None or gripper is None or odometry is None or not (config.uart.enabled and motion.enabled):
        parser.error(f"{args.config} 必须配置 near_camera，并启用 uart、motion、motion.gripper 和 motion.odometry")
    max_wheel_weight = max(motion.left_wheel_speed_weight, motion.right_wheel_speed_weight)
    peak_wheel_speed = (args.speed_m_s + args.turn_rad_s * motion.wheel_track_m / 2) * max_wheel_weight
    if (args.speed_m_s > motion.max_linear_velocity_m_s
            or args.turn_rad_s > motion.max_angular_velocity_rad_s
            or peak_wheel_speed > motion.max_wheel_velocity_m_s):
        parser.error(
            f"请求上限 {args.speed_m_s:g} m/s、{args.turn_rad_s:g} rad/s "
            f"（弧线外轮最高 {peak_wheel_speed:g} m/s）超出 {args.config} 的运动限幅"
        )

    seed = args.seed if args.seed is not None else SystemRandom().getrandbits(64)
    pulses = build_shuffle_pulses(
        Random(seed), rounds=args.rounds, speed_m_s=args.speed_m_s,
        turn_rad_s=args.turn_rad_s, max_pulse_s=args.max_pulse_s,
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if args.output is None:
        output_dir = Path("data") / f"{timestamp}_near_shuffle"
    else:
        if not args.output.name:
            parser.error(f"--output 需要目录名前缀，收到 {args.output}")
        output_dir = args.output.with_name(f"{args.output.name}_{timestamp}")
    if output_dir.exists():
        parser.error(f"照片目录已存在：{output_dir}")
    print(f"输出目录 {output_dir.resolve()}，种子 {seed}，共 {len(pulses)} 段，采样上限 {args.capture_hz:g} Hz。", flush=True)
    print(f"线速度上限 {args.speed_m_s:g} m/s，角速度上限 {args.turn_rad_s:g} rad/s，"
          f"单段时长上限 {args.max_pulse_s:g} s。", flush=True)
    print(f"停稳等待上限 {args.settle_timeout_s:g} s，近场首帧等待上限 {args.camera_start_timeout_s:g} s。", flush=True)
    if args.dry_run:
        for index, pulse in enumerate(pulses, 1):
            print(f"{index:3d}  v={pulse.linear_m_s:+.3f} m/s  "
                  f"ω={pulse.angular_rad_s:+.3f} rad/s  t={pulse.duration_s:.3f} s")
        return 0

    channel = config.uart.build_channel()
    assert channel is not None
    controller = motion.build_controller(channel)
    assert controller is not None
    dataset = MatchDatasetCapture(
        MatchCaptureConfig(output_dir=output_dir, frequency_hz=args.capture_hz), odometry,
        keypoint_threshold=config.perception.k0_threshold, filter_motion=False,
    )
    capture = NearCameraCapture(build_camera_source(near_camera), dataset)
    meters_per_mm_per_count = tau / (1000 * odometry.encoder_counts_per_revolution)
    feedback = WheelFeedbackWindow(
        odometry.left_wheel_radius_mm * meters_per_mm_per_count,
        odometry.right_wheel_radius_mm * meters_per_mm_per_count,
        round(motion.action_profile.max_telemetry_age_s * 1e9),
    )
    settings = config.near_field_grasp
    stationary = StationaryMotionEvidence(
        max_gap_ns=round(settings.stationary_max_telemetry_gap_ms * 1e6),
        max_gyro_rad_s=settings.stationary_max_gyro_rad_s,
        exit_gyro_rad_s=settings.stationary_exit_gyro_rad_s,
        motion_confirm_ns=round(settings.stationary_motion_confirm_ms * 1e6),
        encoder_tolerance_counts=settings.stationary_encoder_tolerance_counts,
        gyro_calibration=motion.odometry.gyro_calibration,
    )
    try:
        with channel:
            run_shuffle_capture(
                controller, capture, gripper, feedback, stationary, pulses,
                wait_for_load=_wait_for_load, sync_timeout_s=motion.synchronization_timeout_s,
                stationary_confirm_s=settings.stationary_confirm_ms / 1000,
                stationary_timeout_s=args.settle_timeout_s, pause_s=args.pause_s,
                camera_start_timeout_s=args.camera_start_timeout_s,
            )
    except KeyboardInterrupt:
        print("采集已中断。", flush=True)
        return 130
    finally:
        print(f"已保存 {dataset.written} 张，写盘队列丢弃 {dataset.dropped} 张。", flush=True)
    if capture.worker_error is not None or dataset.written == 0:
        raise RuntimeError(f"近场采集未完成，已保存 {dataset.written} 张，故障 {capture.worker_error!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
