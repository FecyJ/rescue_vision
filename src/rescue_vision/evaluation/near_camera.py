"""近场原图回放与外观/数量/端点验收；不访问硬件，不冒充控制时延。"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import platform

import cv2
import numpy as np

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.perception.near_camera import (
    NearCameraDetector, NearCameraObservation, render_near_camera_observation,
)
from rescue_vision.perception.types import TargetClass


def _percentiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    p50, p95 = np.percentile(values, (50, 95))
    return {"p50": float(p50), "p95": float(p95), "max": max(values)}


def score_near_camera_observations(
    results: dict[str, NearCameraObservation], annotations: dict,
) -> dict:
    """按图像/类别判断存在性；粗计数不等于实例匹配或轮廓 IoU。"""
    classes = [kind.value for kind in TargetClass]
    if annotations["classes"] != classes:
        raise ValueError(f"near annotation classes must be {classes}, got {annotations['classes']!r}")
    metrics = {kind: {"tp": 0, "fp": 0, "fn": 0, "tn": 0,
                      "scored_frames": 0, "component_count_match_frames": 0,
                      "confirmed_instance_count_frames": 0, "unresolved_frames": 0,
                      "positive_frames": 0, "positive_count_match_frames": 0,
                      "positive_confirmed_count_frames": 0}
               for kind in classes}
    failures = []
    tip_errors = []
    visible_tips = detected_tips = false_visible_tips = 0
    scored = 0
    for filename, truth in annotations["frames"].items():
        if filename not in results:
            continue
        scored += 1
        result = results[filename]
        if list(result.image_size) != annotations["image_size"]:
            raise ValueError(f"near annotation image_size={annotations['image_size']}, result={result.image_size}")
        predicted = Counter(target.appearance_class.value for target in result.targets)
        for index, kind in enumerate(classes):
            if kind in truth.get("unscored_classes", []):
                continue
            expected = truth["counts"][index]
            observed = predicted[kind]
            metric = metrics[kind]
            metric["scored_frames"] += 1
            key = "tp" if expected and observed else "fn" if expected else "fp" if observed else "tn"
            metric[key] += 1
            resolved = all(target.instances_resolved for target in result.targets if target.appearance_class.value == kind)
            metric["component_count_match_frames"] += int(observed == expected)
            metric["confirmed_instance_count_frames"] += int(observed == expected and resolved)
            metric["positive_frames"] += int(expected > 0)
            metric["positive_count_match_frames"] += int(expected > 0 and observed == expected)
            metric["positive_confirmed_count_frames"] += int(expected > 0 and observed == expected and resolved)
            metric["unresolved_frames"] += int(not resolved)
            if observed != expected:
                failures.append({"filename": filename, "class": kind, "expected": expected,
                                 "observed_components": observed, "instances_resolved": resolved})
        for side, point in truth.get("tips", {}).items():
            observed_tip = result.left_tip if side == "left" else result.right_tip
            if point is None:
                if observed_tip is not None:
                    false_visible_tips += 1
                    failures.append({"filename": filename, "tip": side, "reason": "occluded_tip_reported_visible"})
                continue
            visible_tips += 1
            if observed_tip is None:
                failures.append({"filename": filename, "tip": side, "reason": "visible_tip_unavailable"})
                continue
            detected_tips += 1
            tip_errors.append(float(np.hypot(observed_tip.point.u-point[0], observed_tip.point.v-point[1])))
    for metric in metrics.values():
        metric["presence_precision"] = metric["tp"] / (metric["tp"] + metric["fp"]) if metric["tp"] + metric["fp"] else None
        metric["presence_recall"] = metric["tp"] / (metric["tp"] + metric["fn"]) if metric["tp"] + metric["fn"] else None
    return {"metric_scope": "image/class presence and visual-review component counts; not object mAP or contour accuracy",
            "annotated_frames": len(annotations["frames"]), "scored_frames": scored,
            "annotation_frames_without_result": sorted(set(annotations["frames"]) - set(results)),
            "unannotated_results": sorted(set(results) - set(annotations["frames"])),
            "per_class": metrics,
            "tips": {"annotated_visible": visible_tips, "detected_visible": detected_tips,
                     "missed_visible": visible_tips-detected_tips, "false_visible": false_visible_tips,
                     "error_raw_px": _percentiles(tip_errors)}, "failures": failures}


def evaluate_near_camera_images(
    image_dir: str | Path, detector: NearCameraDetector, output_dir: str | Path,
    *, annotations_path: str | Path | None = None,
) -> dict:
    """保留原文件名时间；历史采集时间不可用于本次回放的端到端年龄。"""
    image_dir, output_dir = Path(image_dir), Path(output_dir)
    files = sorted(image_dir.glob("*.jpg"))
    if not files:
        raise ValueError(f"no near JPEG images in {image_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    results = {}
    unreadable = []
    processing_ms = []
    with (output_dir / "observations.jsonl").open("w", encoding="utf-8") as file:
        for path in files:
            image = cv2.imread(str(path))
            if image is None:
                unreadable.append({"filename": path.name, "size_bytes": path.stat().st_size})
                continue
            sequence, captured_ns = map(int, path.stem.split("_"))
            result = detector.detect(CameraFrame(sequence, captured_ns, image, {"image_coordinate_system": "raw_pixel"}))
            results[path.name] = result
            processing_ms.append(result.processing_ms)
            # Structured result is available before JPEG/render/write side paths.
            file.write(json.dumps({"filename": path.name, **asdict(result)}, ensure_ascii=False) + "\n")
            if not cv2.imwrite(str(overlay_dir / path.name), render_near_camera_observation(image, result)):
                raise OSError(f"cannot write near overlay {overlay_dir / path.name}")
    report = {"dataset": str(image_dir.resolve()), "image_files": len(files), "decoded_frames": len(results),
              "unreadable_files": unreadable, "hardware": platform.machine(),
              "timing_scope": "replay CPU detect only, excludes capture, JPEG decode/render/write, control and UART",
              "processing_ms": _percentiles(processing_ms),
              "body_reference_used_frames": sum("body_reference_used" in r.quality for r in results.values()),
              "tip_availability": {"left": sum(r.left_tip is not None for r in results.values()),
                                   "right": sum(r.right_tip is not None for r in results.values())}}
    if annotations_path is not None:
        annotations = json.loads(Path(annotations_path).read_text(encoding="utf-8"))
        report["validation"] = score_near_camera_observations(results, annotations)
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
