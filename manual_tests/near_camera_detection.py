"""白挡板近场 OpenCV：离线批量验收，或复用双 CSI 最新帧预览。"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

from dual_camera_preview import preview_parser, run_preview, validate_args
from rescue_vision.app.near_camera_preview import render_near_camera_preview
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config, load_near_camera_empty_reference
from rescue_vision.evaluation.near_camera import evaluate_near_camera_images
from rescue_vision.perception.near_camera import NearCameraDetector
from rescue_vision.perception.types import TargetClass


def main() -> None:
    parser = preview_parser("近场原图 OpenCV 四类外观/轮廓/夹爪尖端；不加载 TensorRT 或标定，不控制车辆。")
    parser.add_argument("--profile", type=Path, default=Path("configs/near_camera.white_board.yaml"))
    parser.add_argument("--images", type=Path, help="离线 near JPEG 目录；未指定时运行双 CSI 预览")
    parser.add_argument("--output-dir", type=Path, default=Path("output/near_camera_detection"))
    parser.add_argument("--annotations", type=Path, help="可选逐帧外观/数量/端点审阅标签")
    parser.add_argument("--selected-only", action="store_true", help="仅回放标注中未排除的帧；支持批次相对路径并验证原图哈希")
    parser.add_argument("--empty-reference", type=Path, help="覆盖 profile 中固定的同安装空爪 JPEG；仅用于同开度机构阴影排除")
    args = parser.parse_args()
    profile = load_near_camera_detector_config(args.profile)
    reference_path = profile.empty_reference_path if args.empty_reference is None else args.empty_reference
    reference = load_near_camera_empty_reference(reference_path)
    detector = NearCameraDetector(profile, empty_reference=reference)
    if args.images is not None:
        report = evaluate_near_camera_images(args.images, detector, args.output_dir, annotations_path=args.annotations, selected_only=args.selected_only)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    validate_args(parser, args)
    config = load_runtime_config(args.config)

    def process(stream, frame):
        if stream == 0:
            return frame
        result = detector.detect(frame)
        image = frame.image_bgr if args.headless else render_near_camera_preview(frame.image_bgr, result)
        return replace(frame, image_bgr=image, metadata={
            **frame.metadata, "image_coordinate_system": "raw_pixel",
            "near_result_timestamp_ns": result.published_timestamp_ns,
            "near_processing_ms": result.processing_ms,
            "left_tip_available": result.left_tip is not None,
            "right_tip_available": result.right_tip is not None,
            **{f"{kind.value}_detections": sum(t.appearance_class is kind for t in result.targets) for kind in TargetClass},
        })

    try:
        run_preview(args, config, process)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
