"""交互采集机器人实测位姿与安全区多帧像素关键点，不计算外参。"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
import math
from pathlib import Path
import shutil
from time import monotonic_ns

from rescue_vision.calibration.safe_zone_preview import SafeZoneCapturePreview
from rescue_vision.calibration.safe_zone_samples import (
    collect_station,
    parse_robot_pose,
    save_json,
)
from rescue_vision.camera.build import build_camera_source
from rescue_vision.camera.calibration_binding import calibration_camera_settings, capture_binding
from rescue_vision.config import load_runtime_config
from rescue_vision.perception.field_feature_types import SafeZoneColor


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"))
    parser.add_argument("--intrinsics", type=Path, help="覆盖本次采样的内参文件，须与主相机模式和焦点匹配")
    parser.add_argument("--session", type=Path, help="新建采集目录，默认 calibration_captures/safe_zone_时间戳")
    parser.add_argument("--frames", type=int, default=10, help="每站位采集的新帧数，默认10；无检测帧也计入")
    parser.add_argument("--minimum-samples", type=int, default=3, help="每个关键点参与平均的最少有效帧数，默认3")
    parser.add_argument("--timeout-s", type=float, default=8.0, help="每站位采集预算，默认8秒；在推理调用之间检查")
    parser.add_argument("--save-images", action="store_true", help="额外保存每帧原生原图PNG")
    parser.add_argument("--display", action="store_true", help="等待输入及采集时实时显示安全区框、K0/K1/K2和进度")
    parser.add_argument("--safe-zone-color", choices=("red", "blue"), default="red",
                        help="本会话所有安全区的已知颜色，默认red；记录及预览均按此身份处理")
    parser.add_argument("--raw-inference", action="store_true", help="原图推理对照，输出仍使用去畸变坐标")
    args = parser.parse_args(argv)
    safe_zone_color = SafeZoneColor(args.safe_zone_color)
    if not 2 <= args.minimum_samples <= args.frames:
        parser.error(f"要求 frames >= minimum-samples >= 2，实际为 {args.frames}, {args.minimum_samples}")
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error(f"--timeout-s 必须为正有限数，实际为 {args.timeout_s}")

    config = load_runtime_config(args.config)
    if args.intrinsics is not None:
        config = replace(config, geometry=replace(
            config.geometry, intrinsics_enabled=True,
            intrinsics_path=args.intrinsics.expanduser().resolve(),
        ))
    camera_model = config.build_camera_model()
    if camera_model is None:
        raise ValueError(f"{args.config} 必须启用可用内参 geometry.intrinsics_enabled")
    # Only intrinsics are built: an absent or obsolete ground mapping is irrelevant here.
    calibration = camera_model.calibration
    settings = calibration_camera_settings(config.camera, None)
    if settings.backend == "jetson" and calibration.jetson_binding is None:
        raise ValueError(f"内参 {config.geometry.intrinsics_path} 缺少 Jetson 相机绑定，"
                         "请用 --intrinsics 指定与当前主相机匹配的 Jetson 内参。")
    source = build_camera_source(settings)
    session_dir = (args.session or Path(__file__).resolve().parent / "calibration_captures"
                   / f"safe_zone_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    session_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, session_dir / "runtime.yaml")
    assert config.geometry.intrinsics_path is not None
    shutil.copyfile(config.geometry.intrinsics_path, session_dir / "intrinsics.json")
    with ExitStack() as stack:
        # The static sample budget accommodates inference latency independently of match freshness.
        capture_config = replace(config, processing=replace(
            config.processing, max_observation_age_ms=args.timeout_s * 1000))
        detector = capture_config.build_target_pose_detector(
            raw_camera_model=camera_model if args.raw_inference else None)
        if detector is None:
            raise ValueError(f"{args.config} 必须启用 TensorRT")
        stack.callback(detector.close)
        stack.callback(source.stop)
        source.start()
        binding = capture_binding(source, source.read())
        calibration.validate_capture_binding(binding)
        preview = None
        if args.display:
            preview = SafeZoneCapturePreview(source, detector, camera_model, binding=binding,
                raw_inference=args.raw_inference, frame_count=args.frames,
                safe_zone_color=safe_zone_color)
            stack.callback(preview.close)
        save_json(session_dir / "session.json", {
            "created_at": datetime.now().astimezone().isoformat(),
            "purpose": "safe_zone_extrinsics_samples_only",
            "camera_backend": config.camera.backend,
            "sensor_id": config.camera.sensor_id,
            "sensor_mode": config.camera.sensor_mode,
            "csi_port": config.camera.csi_port,
            "camera_binding": binding,
            "image_size": list(camera_model.image_size),
            "lens_position": binding.get("lens_position"),
            "calibration_id": calibration.calibration_id,
            "intrinsics_source_path": str(config.geometry.intrinsics_path),
            "inference_input": "raw_pixel" if args.raw_inference else "undistorted_pixel",
            "keypoint_coordinate_system": "undistorted_pixel",
            "frames_per_station": args.frames,
            "minimum_samples_per_keypoint": args.minimum_samples,
            "timeout_s": args.timeout_s,
            "save_images": args.save_images,
            "display": args.display,
            "safe_zone_color": safe_zone_color.value,
            "model_paths": {"engine": str(config.tensorrt.engine_path),
                            "manifest": str(config.tensorrt.manifest_path)},
            "field_coordinate_frame": {
                "origin": "center_cross", "x": "right", "y": "toward_red_safe_zone",
                "unit": "mm", "heading": "counterclockwise_degrees_from_positive_x",
                "robot_pose_origin": "midpoint_between_drive_wheel_contact_points",
            },
            "keypoint_semantics": {"K0": "entrance_center", "K1": "image_left_corner", "K2": "image_right_corner"},
        })
        print(f"采集目录：{session_dir}\n按配置读取真实相机条件；仅打开主相机与所选推理后端。", flush=True)
        print(f"本会话安全区统一按 {safe_zone_color.value} 记录和显示。", flush=True)
        print("场地中心十字为原点，+x向右，+y朝红区；0°朝+x，90°朝红区。\n"
              "每站先停好机器人，输入轮轴中心 x_mm y_mm heading_deg；采集完成前保持不动。q退出。", flush=True)
        if preview is not None:
            print("预览已启用：在终端输入位姿；窗口Q/Esc或关闭窗口退出并保留已采数据。", flush=True)
        station_index = 1
        try:
            while True:
                prompt = f"站位 {station_index} 的 x_mm y_mm heading_deg > "
                text = (input(prompt) if preview is None else preview.prompt(prompt)).strip()
                if text.lower() in {"q", "quit", "exit"}:
                    break
                try:
                    pose = parse_robot_pose(text)
                except ValueError as error:
                    print(error, flush=True)
                    continue
                directory = session_dir / f"station_{station_index:03d}"
                record = collect_station(
                    source, detector, camera_model, pose, directory,
                    binding=binding, requested_timestamp_ns=monotonic_ns(),
                    frame_count=args.frames, minimum_samples=args.minimum_samples,
                    timeout_s=args.timeout_s, raw_inference=args.raw_inference,
                    save_images=args.save_images,
                    safe_zone_color=safe_zone_color,
                    on_sample=None if preview is None else preview.show_sample,
                )
                print(f"已保存 {directory / 'station.json'}：{record['status']}，"
                      f"有效多帧平均={'有' if record['has_averaged_keypoints'] else '无'}", flush=True)
                for zone in record["zones"]:
                    for name, point in zone["keypoints"].items():
                        print(f"  {zone['physical_color']} {name}: n={point['sample_count']} "
                              f"mean_uv={point['mean_uv']} std_uv_px={point['std_uv_px']}", flush=True)
                station_index += 1
        except (EOFError, KeyboardInterrupt):
            print("\n采集结束，已完成及中断站位的记录保留。", flush=True)


if __name__ == "__main__":
    main()
