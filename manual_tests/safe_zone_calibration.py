"""远场检测预览；Enter 对显示帧的安全区角点做单帧绝对位姿求解。"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from time import monotonic_ns

import cv2

from rescue_vision.app.manual_capture import CameraPipeline, build_camera_pipeline
from rescue_vision.camera.viewer import preview_window_closed
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.localization import FieldPose2D, SafeZoneCornerLocalizer
from rescue_vision.perception import (
    RealtimeDetectionResult,
    TargetPoseDetector,
    render_target_observations,
)


def calibration_record(
    result: RealtimeDetectionResult,
    localizer: SafeZoneCornerLocalizer,
    prior: FieldPose2D,
    timestamp_ns: int,
) -> dict[str, object]:
    """只调用正式定位器；先验仅用于消歧，不更新为上次测量或伪造采集时间。"""
    features = result.field_features
    record: dict[str, object] = {
        "frame_sequence": result.frame_sequence,
        "capture_timestamp_ns": result.timing.capture_timestamp_ns,
        "result_timestamp_ns": result.timing.result_timestamp_ns,
        "request_timestamp_ns": timestamp_ns,
        "capture_age_ms": (timestamp_ns - result.timing.capture_timestamp_ns) / 1e6,
        "result_age_ms": (timestamp_ns - result.timing.result_timestamp_ns) / 1e6,
        "prior_pose_mm_deg": [prior.position.x, prior.position.y, math.degrees(prior.heading_rad)],
        "approach_from_field": True,
        "pose_mm_deg": None,
        "zones": [],
    }
    if result.stale_dropped:
        record.update(status="rejected", reason="observation_stale")
        return record
    if features is None or not features.safe_zones:
        record.update(status="rejected", reason="no_safe_zone")
        return record
    record["zones"] = [
        {
            "physical_color": zone.physical_color.value,
            "color_fractions": zone.color_fractions,
            "bbox_undistorted_px": [zone.box.x_min, zone.box.y_min, zone.box.x_max, zone.box.y_max],
            "keypoints": [
                {
                    "name": name,
                    "pixel_uv": None if point.undistorted is None else [point.undistorted.u, point.undistorted.v],
                    "ground_xy_mm": None if point.ground is None else [point.ground.x, point.ground.y],
                    "confidence": point.confidence,
                }
                for name, point in zip(("K0", "K1", "K2"),
                    (zone.ground_anchor, zone.image_left_landmark, zone.image_right_landmark))
            ],
        }
        for zone in features.safe_zones
    ]
    localization = localizer.localize(features, prior_pose=prior,
        current_timestamp_ns=timestamp_ns, approach_from_field=True)
    observation = localization.observation
    if observation is None:
        assert localization.rejection is not None
        record.update(status="rejected", reason=localization.rejection.value)
    else:
        pose = observation.pose
        record.update(status="accepted", physical_color=observation.physical_color.value,
            pose_mm_deg=[pose.position.x, pose.position.y, math.degrees(pose.heading_rad)],
            heading_rad=pose.heading_rad,
            used_roles=[role.value for role in observation.used_roles],
            fit_residual_mm=observation.fit_residual_mm,
            position_uncertainty_mm=observation.position_uncertainty_mm,
            heading_uncertainty_deg=math.degrees(observation.heading_uncertainty_rad))
    return record


def run_preview(
    pipeline: CameraPipeline,
    detector: TargetPoseDetector,
    localizer: SafeZoneCornerLocalizer,
    prior: FieldPose2D,
    *,
    raw_inference: bool,
    output_dir: Path | None = None,
) -> None:
    """拥有相机、检测器和窗口；Enter 使用显示帧，异常退出同样释放资源。"""
    title = "Far safe-zone calibration | Enter: pose | Q/Esc: quit"
    with ExitStack() as stack:
        stack.callback(detector.close)
        stack.callback(pipeline.source.stop)
        stack.callback(cv2.destroyAllWindows)
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 1280, 720)
        pipeline.source.start()
        latest = None
        last_received_ns = monotonic_ns()
        print("点击远场预览窗口，停车后按 Enter 输出该帧位置和航向；Q/Esc、关闭窗口或 Ctrl+C 退出。", flush=True)
        while True:
            try:
                raw = pipeline.source.read(timeout=0.05)
            except TimeoutError:
                if monotonic_ns() - last_received_ns > 3_000_000_000:
                    raise TimeoutError("远场相机超过 3 s 没有新帧")
            else:
                last_received_ns = monotonic_ns()
                undistorted = pipeline.prepare(raw)
                model_frame = raw if raw_inference else undistorted
                result = detector.detect_realtime(model_frame, model_frame.image_bgr)
                preview = render_target_observations(undistorted.image_bgr, result.observations,
                    dropped_stale_age_ms=result.dropped_stale_age_ms, field_features=result.field_features)
                cv2.putText(preview,
                    f"frame={result.frame_sequence} age={result.timing.capture_to_result_ms:.0f} ms | Enter: estimate pose",
                    (16, preview.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                # Save/output exactly the raw frame and detection currently displayed.
                latest = raw, result, preview
                cv2.imshow(title, preview)
            key = cv2.waitKeyEx(10)
            if key in (27, ord("q"), ord("Q")) or preview_window_closed(title):
                break
            if key not in (10, 13, 0xFF0D, 0xFF8D):
                continue
            if latest is None:
                print("尚无可显示的检测帧，不能校准。", flush=True)
                continue
            raw, result, preview = latest
            record = calibration_record(result, localizer, prior, monotonic_ns())
            if output_dir is not None:
                stem = f"{record['request_timestamp_ns']}_{raw.sequence}_{raw.timestamp_ns}"
                record["evidence_stem"] = str((output_dir / stem).resolve())
                for suffix, image in (("raw", raw.image_bgr), ("detected", preview)):
                    path = output_dir / f"{stem}_{suffix}.png"
                    if not cv2.imwrite(str(path), image):
                        raise OSError(f"图像保存失败：{path}")
                (output_dir / f"{stem}.json").write_text(
                    json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            pose = record["pose_mm_deg"]
            if pose is not None:
                print(f"位置：x={pose[0]:.1f} mm，y={pose[1]:.1f} mm；航向：{pose[2]:.2f}°", flush=True)
            else:
                print(f"校准失败：{record['reason']}，未输出位姿。", flush=True)
            print(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"))
    parser.add_argument("--prior-pose", type=float, nargs=3, metavar=("X_MM", "Y_MM", "HEADING_DEG"),
        help="用于对称解消歧的大致位姿；默认读取 localization.fusion.initial_pose")
    parser.add_argument("--output-dir", type=Path, help="按 Enter 时额外保存同帧原图、检测图和结果 JSON")
    parser.add_argument("--raw-inference", action="store_true", help="原图推理对照，输出仍使用去畸变坐标")
    args = parser.parse_args()
    if args.prior_pose is not None and not all(math.isfinite(value) for value in args.prior_pose):
        parser.error(f"--prior-pose 必须为有限数值，实际为 {args.prior_pose}")
    config = load_runtime_config(args.config)
    prior = config.localization.fusion.initial_pose
    if args.prior_pose is not None:
        x_mm, y_mm, heading_deg = args.prior_pose
        prior = FieldPose2D(FieldPoint(x_mm, y_mm), math.radians(heading_deg))
    pipeline = build_camera_pipeline(config)
    if pipeline.camera_model is None or pipeline.ground_projector is None or not pipeline.ground_projector.supports_robot_projection:
        raise RuntimeError(f"{args.config} 需要可用内参和完整物理外参地面映射")
    localizer = config.build_safe_zone_corner_localizer()
    detector = config.build_target_pose_detector(ground_projector=pipeline.ground_projector,
        raw_camera_model=pipeline.camera_model if args.raw_inference else None)
    if detector is None:
        raise RuntimeError(f"{args.config} 需要启用 tensorrt.enabled")
    print(f"config={args.config.resolve()} prior_pose={prior} inference_input="
          f"{'raw_pixel' if args.raw_inference else 'undistorted_pixel'}", flush=True)
    print("场地坐标：中心十字为原点，+x向右、+y朝红区；航向0°朝+x、90°朝红区。先验仅消歧，每次独立求解。", flush=True)
    try:
        run_preview(pipeline, detector, localizer, prior,
            raw_inference=args.raw_inference, output_dir=args.output_dir)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
