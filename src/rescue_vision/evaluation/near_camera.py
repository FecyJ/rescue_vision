"""近场原图回放与外观/数量/端点验收；不访问硬件，不冒充控制时延。"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
import hashlib
from pathlib import Path
import platform

import cv2
import numpy as np

from rescue_vision.app.near_camera_preview import render_near_camera_preview
from rescue_vision.app.near_gripper import observe_near_cargo
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.perception.near_camera import (
    NearCameraDetector, NearCameraObservation,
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
                      "scored_frames": 0, "count_scored_frames": 0, "component_count_match_frames": 0,
                      "confirmed_instance_count_frames": 0, "unresolved_frames": 0,
                      "positive_frames": 0, "positive_count_match_frames": 0,
                      "positive_confirmed_count_frames": 0}
               for kind in classes}
    cargo_metrics = {kind: {"tp": 0, "fp": 0, "fn": 0, "tn": 0,
                            "count_scored_frames": 0, "count_match_frames": 0}
                     for kind in classes}
    excluded = {name: truth["excluded_reason"] for name, truth in annotations["frames"].items()
                if "excluded_reason" in truth}
    failures = []
    tip_errors = []
    visible_tips = detected_tips = false_visible_tips = 0
    scored = 0
    for filename, truth in annotations["frames"].items():
        if filename in excluded or filename not in results:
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
            expected_present = (kind in truth["present_classes"] if "present_classes" in truth
                                else bool(expected))
            if expected is None and "present_classes" not in truth:
                raise ValueError(f"near {filename}: unknown count for {kind} requires present_classes")
            observed = predicted[kind]
            metric = metrics[kind]
            metric["scored_frames"] += 1
            key = "tp" if expected_present and observed else "fn" if expected_present else "fp" if observed else "tn"
            metric[key] += 1
            if bool(observed) != expected_present:
                failures.append({"filename": filename, "class": kind, "scope": "presence",
                                 "expected_present": expected_present, "observed_present": bool(observed)})
            if expected is None:
                continue
            resolved = all(target.instances_resolved for target in result.targets if target.appearance_class.value == kind)
            metric["count_scored_frames"] += 1
            metric["component_count_match_frames"] += int(observed == expected)
            metric["confirmed_instance_count_frames"] += int(observed == expected and resolved)
            metric["positive_frames"] += int(expected > 0)
            metric["positive_count_match_frames"] += int(expected > 0 and observed == expected)
            metric["positive_confirmed_count_frames"] += int(expected > 0 and observed == expected and resolved)
            metric["unresolved_frames"] += int(not resolved)
            if observed != expected:
                failures.append({"filename": filename, "class": kind, "expected": expected,
                                 "observed_components": observed, "instances_resolved": resolved})
        if "cargo_present_classes" in truth:
            cargo = observe_near_cargo(result)
            counted = Counter(kind.value for kind in cargo.classes)
            present = {kind.value for kind in cargo.present_classes}
            for index, kind in enumerate(classes):
                expected_present = kind in truth["cargo_present_classes"]
                observed_present = kind in present
                metric = cargo_metrics[kind]
                key = ("tp" if observed_present else "fn") if expected_present else ("fp" if observed_present else "tn")
                metric[key] += 1
                if observed_present != expected_present:
                    failures.append({"filename": filename, "class": kind, "scope": "cargo_presence",
                                     "expected_present": expected_present, "observed_present": observed_present})
                expected_count = truth.get("cargo_counts", [None]*len(classes))[index]
                if expected_count is not None:
                    metric["count_scored_frames"] += 1
                    metric["count_match_frames"] += int(counted[kind] == expected_count)
                    if counted[kind] != expected_count:
                        failures.append({"filename": filename, "class": kind, "scope": "cargo_count",
                                         "expected": expected_count, "observed": counted[kind]})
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
    for metric in (*metrics.values(), *cargo_metrics.values()):
        metric["presence_precision"] = metric["tp"] / (metric["tp"] + metric["fp"]) if metric["tp"] + metric["fp"] else None
        metric["presence_recall"] = metric["tp"] / (metric["tp"] + metric["fn"]) if metric["tp"] + metric["fn"] else None
    return {"metric_scope": "image/class presence and visual-review component counts; not object mAP or contour accuracy",
            "annotated_frames": len(annotations["frames"])-len(excluded), "scored_frames": scored,
            "excluded_frames": excluded,
            "annotation_frames_without_result": sorted(set(annotations["frames"]) - set(excluded) - set(results)),
            "unannotated_results": sorted(set(results) - set(annotations["frames"])),
            "per_class": metrics, "cargo_per_class": cargo_metrics,
            "tips": {"annotated_visible": visible_tips, "detected_visible": detected_tips,
                     "missed_visible": visible_tips-detected_tips, "false_visible": false_visible_tips,
                     "error_raw_px": _percentiles(tip_errors)}, "failures": failures}


def evaluate_near_camera_images(
    image_dir: str | Path, detector: NearCameraDetector, output_dir: str | Path,
    *, annotations_path: str | Path | None = None, selected_only: bool = False,
) -> dict:
    """保留原文件名时间；历史采集时间不可用于本次回放的端到端年龄。"""
    image_dir, output_dir = Path(image_dir), Path(output_dir)
    annotations = (json.loads(Path(annotations_path).read_text(encoding="utf-8"))
                   if annotations_path is not None else None)
    if selected_only:
        if annotations is None:
            raise ValueError("near selected_only requires annotations_path")
        files = [image_dir / name for name, truth in annotations["frames"].items()
                 if "excluded_reason" not in truth]
    else:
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
            filename = path.relative_to(image_dir).as_posix()
            truth = annotations["frames"].get(filename, {}) if annotations is not None else {}
            if not path.is_file():
                unreadable.append({"filename": filename, "reason": "missing_file"})
                continue
            if "sha256" in truth and hashlib.sha256(path.read_bytes()).hexdigest() != truth["sha256"]:
                raise ValueError(f"near source image SHA256 mismatch: {path}")
            image = cv2.imread(str(path))
            if image is None:
                unreadable.append({"filename": filename, "size_bytes": path.stat().st_size})
                continue
            sequence, captured_ns = map(int, path.stem.rsplit("_", 2)[-2:])
            result = detector.detect(CameraFrame(sequence, captured_ns, image, {"image_coordinate_system": "raw_pixel"}))
            results[filename] = result
            processing_ms.append(result.processing_ms)
            # Structured result is available before JPEG/render/write side paths.
            file.write(json.dumps({"filename": filename, **asdict(result)}, ensure_ascii=False) + "\n")
            overlay_path = overlay_dir / filename
            overlay_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(overlay_path), render_near_camera_preview(image, result)):
                raise OSError(f"cannot write near overlay {overlay_path}")
    report = {"dataset": str(image_dir.resolve()), "image_files": len(files), "decoded_frames": len(results),
              "unreadable_files": unreadable, "hardware": platform.machine(),
              "timing_scope": "replay CPU detect only, excludes capture, JPEG decode/render/write, control and UART",
              "processing_ms": _percentiles(processing_ms),
              "body_reference_used_frames": sum("body_reference_used" in r.quality for r in results.values()),
              "tip_availability": {"left": sum(r.left_tip is not None for r in results.values()),
                                   "right": sum(r.right_tip is not None for r in results.values())}}
    if annotations is not None:
        report["validation"] = score_near_camera_observations(results, annotations)
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
