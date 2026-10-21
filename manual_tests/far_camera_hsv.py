"""Replay main-camera HSV geometry on saved, undistorted preannotations."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np

from rescue_vision.config import load_runtime_config
from rescue_vision.perception.color_segmentation import segment_bgr_roi_colors
from rescue_vision.perception.types import HsvRange, TargetClass, UndistortedBoundingBox


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixture_path = Path(__file__).parent / "fixtures/far_camera_hsv_20261015.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    runtime = load_runtime_config(args.config)
    current = runtime.perception.color_classifier
    baseline = replace(current, **{
        label: tuple(HsvRange(tuple(lower), tuple(upper)) for lower, upper in ranges)
        for label, ranges in fixture["baseline_ranges"].items()
    })
    report = {"config": str(args.config), "datasets": [], "reviewed_samples": []}
    for dataset in args.datasets:
        counts = defaultdict(lambda: {"boxes": 0, "baseline_accepted": 0, "current_accepted": 0})
        records = []
        images = 0
        for path in sorted(dataset.glob("*.json")):
            annotation = json.loads(path.read_text(encoding="utf-8"))
            image = cv2.imread(str(path.with_suffix(".jpg")))
            if image is None:
                raise ValueError(f"Cannot decode {path.with_suffix('.jpg')}")
            size = (image.shape[1], image.shape[0])
            if size != runtime.camera.image_size:
                raise ValueError(f"{path}: image size {size}, expected {runtime.camera.image_size}")
            images += 1
            for shape in annotation["shapes"]:
                if shape["shape_type"] != "rectangle" or shape["label"] not in {item.value for item in TargetClass}:
                    continue
                label = shape["label"]
                points = np.asarray(shape["points"])
                box = UndistortedBoundingBox(
                    float(points[:, 0].min()), float(points[:, 1].min()),
                    float(points[:, 0].max()), float(points[:, 1].max()),
                )
                counts[label]["boxes"] += 1
                record = {"image": path.with_suffix(".jpg").name, "group_id": shape["group_id"], "target_class": label}
                for name, config in (("baseline", baseline), ("current", current)):
                    result = segment_bgr_roi_colors(image, box, config, target_class=TargetClass(label))
                    counts[label][f"{name}_accepted"] += result.status.value == "accepted"
                    record[name] = {"status": result.status.value, "color_fraction": result.color_fraction}
                records.append(record)
        if not images:
            raise ValueError(f"No preannotated images in {dataset}")
        report["datasets"].append({"path": str(dataset), "images": images, "by_class": dict(counts), "boxes": records})
        if dataset.name != fixture["dataset"]:
            continue
        for sample in fixture["samples"]:
            path = dataset / (sample["frame"] + ".jpg")
            image = cv2.imread(str(path))
            x, y = sample["point_undistorted_px"]
            bgr = np.median(image[y-2:y+3, x-2:x+3].reshape(-1, 3), axis=0).astype(np.uint8)
            if bgr.tolist() != sample["median_bgr_5x5"]:
                raise ValueError(f"{path} at {(x, y)}: median BGR {bgr.tolist()}, expected {sample['median_bgr_5x5']}")
            hsv = cv2.cvtColor(bgr.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
            record = dict(sample)
            for name, config in (("baseline", baseline), ("current", current)):
                record[name + "_included"] = any(
                    np.all(hsv >= item.lower) and np.all(hsv <= item.upper)
                    for item in config.ranges_for(TargetClass(sample["target_class"]))
                )
                record[name + "_included"] = bool(record[name + "_included"])
            report["reviewed_samples"].append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for dataset in report["datasets"]:
        print(dataset["path"], dataset["images"], dataset["by_class"])
    samples = report["reviewed_samples"]
    for foreground in (True, False):
        selected = [item for item in samples if item["foreground"] is foreground]
        print("surface" if foreground else "background", len(selected), {
            name: sum(item[name + "_included"] for item in selected)
            for name in ("baseline", "current")
        })


if __name__ == "__main__":
    main()
