"""Same-frame raw/undistorted Pose experiment, isolated from task observations."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import fsum, hypot
from time import monotonic_ns

import cv2
import numpy as np

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.geometry.camera_model import CameraModel
from rescue_vision.geometry.types import RawPixel, UndistortedPixel
from rescue_vision.perception.backend import InferenceBackend
from rescue_vision.perception.types import ModelDetection, PoseModelClass, POSE_MODEL_CLASSES


@dataclass(frozen=True, slots=True)
class DiagnosticPose:
    model_class: PoseModelClass
    confidence: float
    coordinate_system: str
    box_xyxy: tuple[float, float, float, float]
    input_keypoints: tuple[RawPixel | UndistortedPixel | None, ...]
    undistorted_keypoints: tuple[UndistortedPixel | None, ...]

    def record(self) -> dict:
        def points(values):
            return [None if point is None else [point.u, point.v] for point in values]
        return {"class": self.model_class.value, "confidence": self.confidence,
                "coordinate_system": self.coordinate_system, "box_xyxy": self.box_xyxy,
                "input_keypoints": points(self.input_keypoints),
                "undistorted_keypoints": points(self.undistorted_keypoints)}


@dataclass(frozen=True, slots=True)
class PoseInputComparison:
    raw: tuple[DiagnosticPose, ...]
    undistorted: tuple[DiagnosticPose, ...]
    undistorted_image_bgr: np.ndarray
    record: dict


def _poses(detections: Sequence[ModelDetection], camera: CameraModel, *, raw: bool,
           detection_threshold: float, keypoint_threshold: float) -> tuple[DiagnosticPose, ...]:
    poses = []
    for detection in detections:
        if detection.confidence < detection_threshold:
            continue
        # The backend reverses letterbox into its input canvas. Only this diagnostic
        # boundary reinterprets raw-input numerical outputs as RawPixel; they never
        # enter TargetObservation, GroundProjector or the production detector.
        pixel_type = RawPixel if raw else UndistortedPixel
        points = tuple(None if keypoint.point is None or keypoint.confidence < keypoint_threshold
                       else pixel_type(keypoint.point.u, keypoint.point.v)
                       for keypoint in detection.keypoints)
        converted = iter(camera.undistort_pixels([p for p in points if p is not None])) if raw else None
        undistorted = tuple(None if point is None else next(converted) for point in points) if raw else points
        box = detection.box
        poses.append(DiagnosticPose(detection.model_class, detection.confidence,
                                   "raw_pixel" if raw else "undistorted_pixel",
                                   (box.x_min, box.y_min, box.x_max, box.y_max), points, undistorted))
    return tuple(poses)


def match_keypoints(raw: Sequence[DiagnosticPose], reference: Sequence[DiagnosticPose],
                    radius_px: float) -> list[dict]:
    """Greedy same-class K0 association on the common undistorted canvas, not GT."""
    candidates = []
    for i, left in enumerate(raw):
        for j, right in enumerate(reference):
            a, b = left.undistorted_keypoints[0], right.undistorted_keypoints[0]
            if left.model_class is right.model_class and a is not None and b is not None:
                distance = hypot(a.u-b.u, a.v-b.v)
                if distance <= radius_px:
                    candidates.append((distance, i, j))
    used_raw, used_reference, pairs = set(), set(), []
    for distance, i, j in sorted(candidates):
        if i in used_raw or j in used_reference:
            continue
        used_raw.add(i)
        used_reference.add(j)
        errors = [None if a is None or b is None else hypot(a.u-b.u, a.v-b.v)
                  for a, b in zip(raw[i].undistorted_keypoints, reference[j].undistorted_keypoints)]
        pairs.append({"class": raw[i].model_class.value, "raw_index": i, "reference_index": j,
                      "keypoint_delta_px": errors,
                      "confidence_delta": raw[i].confidence-reference[j].confidence})
    return pairs


def compare_pose_inputs(frame: CameraFrame, camera: CameraModel, backend: InferenceBackend, *,
                        detection_threshold: float, keypoint_threshold: float,
                        match_radius_px: float = 80, raw_first: bool = True) -> PoseInputComparison:
    image = frame.image_bgr
    actual = (image.shape[1], image.shape[0])
    if actual != camera.image_size or image.dtype != np.uint8:
        raise ValueError(f"Raw input must be uint8 {camera.image_size}, got {image.dtype} {actual}")
    coordinate_system = frame.metadata.get("image_coordinate_system", "raw_pixel")
    if coordinate_system != "raw_pixel":
        raise ValueError(f"Comparison requires raw_pixel input, got {coordinate_system}")
    start = monotonic_ns()
    undistorted_image = camera.undistort_image(image)
    durations = {"undistort_image_ms": (monotonic_ns()-start)/1e6}
    outputs = {}
    order = ("raw", "undistorted") if raw_first else ("undistorted", "raw")
    for branch in order:
        start = monotonic_ns()
        outputs[branch] = backend.infer(image if branch == "raw" else undistorted_image)
        durations[f"{branch}_inference_ms"] = (monotonic_ns()-start)/1e6
    start = monotonic_ns()
    raw = _poses(outputs["raw"], camera, raw=True, detection_threshold=detection_threshold,
                 keypoint_threshold=keypoint_threshold)
    durations["raw_sparse_conversion_ms"] = (monotonic_ns()-start)/1e6
    reference = _poses(outputs["undistorted"], camera, raw=False,
                       detection_threshold=detection_threshold, keypoint_threshold=keypoint_threshold)
    # Candidate path timing excludes the full-image remap used only for the A/B reference.
    durations["raw_candidate_ms"] = durations["raw_inference_ms"] + durations["raw_sparse_conversion_ms"]
    durations["reference_candidate_ms"] = durations["undistort_image_ms"] + durations["undistorted_inference_ms"]
    record = {"frame_sequence": frame.sequence, "capture_timestamp_ns": frame.timestamp_ns,
              "image_size": actual, "calibration_id": camera.calibration.calibration_id,
              "inference_order": order, "durations_ms": durations,
              "raw": [pose.record() for pose in raw], "undistorted": [pose.record() for pose in reference],
              "matches": match_keypoints(raw, reference, match_radius_px)}
    return PoseInputComparison(raw, reference, undistorted_image, record)


def _statistics(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"samples": len(values), "mean": fsum(values)/len(values),
            "p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)),
            "max": max(values)}


def summarize_comparisons(records: Iterable[dict]) -> dict:
    rows = list(records)
    classes = {}
    for kind in POSE_MODEL_CLASSES:
        raw = [pose for row in rows for pose in row["raw"] if pose["class"] == kind.value]
        reference = [pose for row in rows for pose in row["undistorted"] if pose["class"] == kind.value]
        pairs = [pair for row in rows for pair in row["matches"] if pair["class"] == kind.value]
        classes[kind.value] = {
            "raw_detections": len(raw), "reference_detections": len(reference), "matched": len(pairs),
            "raw_unmatched": len(raw)-len(pairs), "reference_unmatched": len(reference)-len(pairs),
            "raw_confidence": _statistics([pose["confidence"] for pose in raw]),
            "reference_confidence": _statistics([pose["confidence"] for pose in reference]),
            "keypoint_delta_px": {f"K{i}": _statistics([p["keypoint_delta_px"][i] for p in pairs
                                                        if p["keypoint_delta_px"][i] is not None]) for i in range(3)},
        }
    return {"frames": len(rows), "comparison_is_ground_truth": False,
            "timing_ms": {name: _statistics([row["durations_ms"][name] for row in rows])
                          for name in rows[0]["durations_ms"]} if rows else {}, "per_class": classes}


def draw_comparison(frame: CameraFrame, comparison: PoseInputComparison, width: int = 960) -> np.ndarray:
    """Diagnostic boxes/K0-K2 only; no HSV, masks or production rendering."""
    panels = []
    for image, poses, label in ((frame.image_bgr, comparison.raw, "RAW | no image undistortion"),
                                (comparison.undistorted_image_bgr, comparison.undistorted, "UNDISTORTED | reference")):
        canvas = cv2.resize(image, (width, round(image.shape[0]*width/image.shape[1])))
        scale = width/image.shape[1]
        for pose in poses:
            color = (0, 0, 255) if pose.model_class.value == "blue_danger" else (0, 255, 255)
            x0, y0, x1, y1 = [round(value*scale) for value in pose.box_xyxy]
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
            cv2.putText(canvas, f"{pose.model_class.value} {pose.confidence:.2f}", (x0, max(20, y0-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            for i, point in enumerate(pose.input_keypoints):
                if point is not None:
                    pixel = (round(point.u*scale), round(point.v*scale))
                    cv2.circle(canvas, pixel, 3, (255, 0, 255), -1)
                    cv2.putText(canvas, f"K{i}", pixel, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        cv2.putText(canvas, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        panels.append(canvas)
    return np.hstack(panels)
