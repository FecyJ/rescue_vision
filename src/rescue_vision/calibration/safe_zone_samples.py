"""Collect pixel observations at a manually measured robot pose; never solve geometry."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
import json
import math
from pathlib import Path
from time import monotonic_ns

import cv2
import numpy as np

from rescue_vision.camera.frame import CameraFrame, FrameSource
from rescue_vision.camera.record_cli import undistort_camera_frame
from rescue_vision.geometry.camera_model import CameraModel
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.localization import FieldPose2D
from rescue_vision.perception import TargetPoseDetector
from rescue_vision.perception.field_feature_types import (
    FieldFeatureDetectionResult, FieldFeatureQuality, SafeZoneColor,
)


KEYPOINT_NAMES = ("K0", "K1", "K2")


def assign_safe_zone_color(features: FieldFeatureDetectionResult, color: SafeZoneColor) -> FieldFeatureDetectionResult:
    """Use the operator's known zone identity for this calibration session."""
    return replace(features, safe_zones=tuple(
        replace(zone, physical_color=color,
                quality=zone.quality - {FieldFeatureQuality.IDENTITY_UNRESOLVED})
        for zone in features.safe_zones
    ))


def parse_robot_pose(text: str) -> FieldPose2D:
    """Read field x/y in mm and counterclockwise heading in degrees."""
    values = text.replace(",", " ").split()
    if len(values) != 3:
        raise ValueError(f"需要 x_mm y_mm heading_deg 三个数，实际为 {text!r}")
    x_mm, y_mm, heading_deg = map(float, values)
    if not all(math.isfinite(value) for value in (x_mm, y_mm, heading_deg)):
        raise ValueError(f"位姿必须是有限数值，实际为 {text!r}")
    return FieldPose2D(FieldPoint(x_mm, y_mm), math.radians(heading_deg))


def validate_camera_binding(camera_model: CameraModel, binding: Mapping[str, object],
                            lens_position: float | None) -> None:
    """Require the same physical conditions as the selected intrinsics."""
    calibration = camera_model.calibration
    expected = {
        "camera_model": calibration.camera_model,
        "sensor_pixel_array_size": None if calibration.sensor_pixel_array_size is None
        else list(calibration.sensor_pixel_array_size),
        "scaler_crop": None if calibration.scaler_crop is None else list(calibration.scaler_crop),
    }
    for name, value in expected.items():
        if value is None or binding.get(name) != value:
            raise ValueError(f"相机 {name}={binding.get(name)!r}，内参要求 {value!r}")
    if (lens_position is None or calibration.lens_position is None
            or not math.isclose(lens_position, calibration.lens_position, abs_tol=1e-3, rel_tol=0)):
        raise ValueError(f"相机 lens_position={lens_position!r}，内参要求 {calibration.lens_position!r}")


def frame_record(raw: CameraFrame, features: FieldFeatureDetectionResult) -> dict:
    """Record detector pixels without any ground/world conversion or point fallback."""
    return {
        "frame_sequence": raw.sequence,
        "capture_timestamp_ns": raw.timestamp_ns,
        "result_timestamp_ns": features.result_timestamp_ns,
        "metadata": dict(raw.metadata),
        "zones": [
            {
                "physical_color": zone.physical_color.value,
                "confidence": zone.confidence,
                "quality": sorted(value.value for value in zone.quality),
                "color_fractions": zone.color_fractions,
                "bbox_undistorted_px": [zone.box.x_min, zone.box.y_min, zone.box.x_max, zone.box.y_max],
                "keypoints": {
                    name: {"pixel_uv": None if point.undistorted is None
                           else [point.undistorted.u, point.undistorted.v],
                           "confidence": point.confidence}
                    for name, point in zip(KEYPOINT_NAMES, (
                        zone.ground_anchor, zone.image_left_landmark, zone.image_right_landmark))
                },
            }
            for zone in features.safe_zones
        ],
    }


def average_keypoints(frames: Sequence[dict], minimum_samples: int) -> list[dict]:
    """Average each visible point independently; ambiguous same-color instances stay separate."""
    averages = []
    for color in ("red", "blue"):
        zones = []
        ambiguous_frames = 0
        for frame in frames:
            matches = [zone for zone in frame["zones"] if zone["physical_color"] == color]
            if len(matches) == 1:
                zones.append(matches[0])
            elif matches:
                ambiguous_frames += 1
        if not zones and not ambiguous_frames:
            continue
        points = {}
        for name in KEYPOINT_NAMES:
            samples = [zone["keypoints"][name] for zone in zones
                       if zone["keypoints"][name]["pixel_uv"] is not None]
            coordinates = np.asarray([sample["pixel_uv"] for sample in samples], dtype=float)
            enough = len(samples) >= minimum_samples
            points[name] = {
                "sample_count": len(samples),
                "status": "averaged" if enough else "insufficient_samples",
                "mean_uv": coordinates.mean(axis=0).tolist() if enough else None,
                "std_uv_px": coordinates.std(axis=0).tolist() if samples else None,
                "mean_confidence": float(np.mean([sample["confidence"] for sample in samples])) if samples else None,
            }
        averages.append({"physical_color": color, "unambiguous_frame_count": len(zones),
                         "ambiguous_frame_count": ambiguous_frames, "keypoints": points})
    return averages


def save_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def collect_station(
    source: FrameSource,
    detector: TargetPoseDetector,
    camera_model: CameraModel,
    pose: FieldPose2D,
    station_dir: Path,
    *,
    binding: Mapping[str, object],
    requested_timestamp_ns: int,
    frame_count: int = 10,
    minimum_samples: int = 3,
    timeout_s: float = 8.0,
    raw_inference: bool = False,
    save_images: bool = False,
    safe_zone_color: SafeZoneColor = SafeZoneColor.RED,
    on_sample: Callable[[CameraFrame, FieldFeatureDetectionResult, int], None] | None = None,
    clock_ns: Callable[[], int] = monotonic_ns,
) -> dict:
    """Consume injected, already-started resources; persist each frame before taking the next.

    The time budget is checked between synchronous inference calls. The operator must
    keep the robot stationary throughout the batch. Old/duplicate captures do not count.
    on_sample receives the detector-input frame, same-frame features and saved sample
    count after persistence; its frame is raw_pixel only when raw_inference is enabled.
    """
    if frame_count < 2 or not 2 <= minimum_samples <= frame_count:
        raise ValueError(f"要求 frame_count >= minimum_samples >= 2，实际为 {frame_count}, {minimum_samples}")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"timeout_s 必须为正有限数，实际为 {timeout_s}")
    station_dir.mkdir(parents=True, exist_ok=False)
    frames = []
    skipped: Counter[str] = Counter()
    seen_sequences: set[int] = set()
    last_capture_ns = requested_timestamp_ns - 1
    deadline_ns = requested_timestamp_ns + int(timeout_s * 1e9)
    document = {
        "robot_pose": {"x_mm": pose.position.x, "y_mm": pose.position.y,
                       "heading_deg": math.degrees(pose.heading_rad)},
        "request_timestamp_ns": requested_timestamp_ns,
        "deadline_timestamp_ns": deadline_ns,
        "requested_frame_count": frame_count,
        "minimum_samples_per_keypoint": minimum_samples,
        "image_coordinate_system": "undistorted_pixel",
        "calibration_id": camera_model.calibration.calibration_id,
        "image_size": list(camera_model.image_size),
        "safe_zone_color": safe_zone_color.value,
        "status": "interrupted",
    }
    try:
        with (station_dir / "frames.jsonl").open("x", encoding="utf-8") as stream:
            while len(frames) < frame_count:
                remaining_ns = deadline_ns - clock_ns()
                if remaining_ns <= 0:
                    break
                try:
                    raw = source.read(timeout=min(0.5, remaining_ns / 1e9))
                except TimeoutError:
                    skipped["read_timeout"] += 1
                    continue
                if raw.sequence in seen_sequences or raw.timestamp_ns <= last_capture_ns:
                    skipped["old_or_duplicate_frame"] += 1
                    continue
                seen_sequences.add(raw.sequence)
                last_capture_ns = raw.timestamp_ns
                validate_camera_binding(camera_model, binding, raw.metadata.get("lens_position"))
                model_frame = raw if raw_inference else undistort_camera_frame(raw, camera_model=camera_model)
                # The CLI gives this detector the static batch age budget instead of match's short age limit.
                result = detector.detect(model_frame, model_frame.image_bgr)
                features = assign_safe_zone_color(result.field_features, safe_zone_color)
                record = frame_record(raw, features)
                if save_images:
                    image_name = f"{raw.sequence}_{raw.timestamp_ns}_raw.png"
                    if not cv2.imwrite(str(station_dir / image_name), raw.image_bgr):
                        raise OSError(f"原图写入失败：{station_dir / image_name}")
                    record["raw_image"] = image_name
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                frames.append(record)
                if on_sample is not None:
                    on_sample(model_frame, features, len(frames))
                print(f"采集 {len(frames)}/{frame_count}，安全区 {len(record['zones'])}，"
                      f"采集到结果 {(result.field_features.result_timestamp_ns - raw.timestamp_ns) / 1e6:.0f} ms", flush=True)
        document["status"] = "complete" if len(frames) == frame_count else "timeout"
    except BaseException as error:
        document["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "error"
        document["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        averages = average_keypoints(frames, minimum_samples)
        document.update(
            completed_timestamp_ns=clock_ns(), frame_count=len(frames), skipped=dict(skipped),
            zones=averages,
            has_averaged_keypoints=any(point["mean_uv"] is not None
                                      for zone in averages for point in zone["keypoints"].values()),
        )
        save_json(station_dir / "station.json", document)
    return document
