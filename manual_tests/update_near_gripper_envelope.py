"""小车在紫色出发区、空爪闭合时，自动更新近场爪内包络。"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

import cv2

from rescue_vision.calibration.near_gripper_envelope import (
    collect_near_frames,
    envelope_profile_text,
    extract_gripper_envelope,
    median_near_image,
    render_envelope_calibration,
)
from rescue_vision.camera.build import build_camera_source
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config


def _save_image(path: Path, image) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"图像写入失败：{path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"))
    parser.add_argument("--profile", type=Path, default=Path("configs/near_camera.white_board.yaml"))
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--image", type=Path, help="用一张已采集的空爪紫底原图，不打开相机")
    inputs.add_argument("--images", type=Path, help="同姿态空爪紫底原图目录，全部取中位数；勿混入运动或带载图")
    parser.add_argument("--frames", type=int, default=9, help="实时采集的不同原图数量，默认9张")
    parser.add_argument("--output-dir", type=Path, help="诊断输出目录，默认 output/near_gripper_envelope_时间戳")
    parser.add_argument("--preview-only", action="store_true", help="只保存新旧对照和候选配置，不改原profile")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error(f"--frames 必须大于0，实际 {args.frames}")
    config = load_near_camera_detector_config(args.profile)
    original = args.profile.read_text(encoding="utf-8")
    output = args.output_dir or Path("output") / f"near_gripper_envelope_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"输出目录：{output.resolve()}", flush=True)
    print("使用紫色出发区背景，请保持小车静止、空爪闭合；脚本只采图，不控制底盘或舵机。", flush=True)
    inputs_report = []
    if args.image is not None or args.images is not None:
        paths = [args.image] if args.image is not None else sorted(
            path for path in args.images.iterdir() if path.suffix.lower() in (".png", ".jpg", ".jpeg")
        )
        images = []
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                raise OSError(f"无法读取近场原图：{path}")
            images.append(image)
            inputs_report.append({"path": str(path.resolve())})
    else:
        runtime = load_runtime_config(args.config)
        if runtime.near_camera is None:
            parser.error(f"{args.config} 缺少 near_camera 配置")
        if runtime.near_camera.image_size != config.image_size:
            parser.error(f"相机尺寸={runtime.near_camera.image_size}，profile尺寸={config.image_size}")
        (output / "runtime.yaml").write_text(args.config.read_text(encoding="utf-8"), encoding="utf-8")
        frames = collect_near_frames(build_camera_source(runtime.near_camera), args.frames)
        images = [frame.image_bgr for frame in frames]
        for frame in frames:
            path = output / f"{frame.sequence}_{frame.timestamp_ns}.png"
            _save_image(path, frame.image_bgr)
            inputs_report.append({"path": str(path.resolve()), "sequence": frame.sequence,
                                  "captured_timestamp_ns": frame.timestamp_ns, "metadata": dict(frame.metadata)})
    image = median_near_image(images, config.image_size)
    _save_image(output / "median.png", image)
    result = extract_gripper_envelope(image, config)
    candidate = envelope_profile_text(original, result, config.image_size)
    candidate_path = output / "profile.after.yaml"
    candidate_path.write_text(candidate, encoding="utf-8")
    load_near_camera_detector_config(candidate_path)
    (output / "profile.before.yaml").write_text(original, encoding="utf-8")
    _save_image(output / "purple_mask.png", result.purple_mask)
    _save_image(output / "before_after.png", render_envelope_calibration(image, config, result))
    report = {
        "profile": str(args.profile.resolve()),
        "runtime_config": str(args.config.resolve()) if args.image is None and args.images is None else None,
        "coordinate_system": "raw_pixel", "image_size": config.image_size,
        "inputs": inputs_report, "purple_hue": result.purple_hue,
        "minimum_saturation": result.minimum_saturation,
        "left_edge": [[p.u, p.v] for p in result.left_edge],
        "right_edge": [[p.u, p.v] for p in result.right_edge],
        "profile_written": not args.preview_only,
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.preview_only:
        args.profile.write_text(candidate, encoding="utf-8")
    action = "仅生成对照，未改原配置" if args.preview_only else f"已更新 {args.profile}，重启 match/近场预览生效"
    print(f"{action}。左右各{len(result.left_edge)}点，紫色色调={result.purple_hue:.1f}，"
          f"饱和度下限={result.minimum_saturation:.1f}。", flush=True)
    print(f"新旧线对照：{(output / 'before_after.png').resolve()}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已取消采集，相机已释放。", flush=True)
    except (ValueError, OSError) as error:
        raise SystemExit(f"包络更新失败：{error}") from None
