"""Same-frame undistortion, production detection and ISP tuning diagnostics."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import cv2

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.camera.record_cli import undistort_camera_frame
from rescue_vision.camera.tuning_preview import frame_statistics
from rescue_vision.geometry.camera_model import CameraModel
from .detector import RealtimeDetectionResult, TargetPoseDetector
from .types import ModelDetection, POSE_MODEL_CLASSES, PoseModelClass
from .visualization import render_target_observations


@dataclass(frozen=True, slots=True)
class ClassDetectionQuality:
    """Unlabelled diagnostics, not precision/recall or an optimization score."""

    model_class: PoseModelClass
    count: int
    mean_confidence: float | None
    min_confidence: float | None
    reliable_k0_count: int
    reliable_keypoints: int
    expected_keypoints: int


def detection_quality(
    detections: tuple[ModelDetection, ...], *, keypoint_threshold: float,
) -> tuple[ClassDetectionQuality, ...]:
    rows = []
    for kind in POSE_MODEL_CLASSES:
        members = [item for item in detections if item.model_class is kind]
        slots = 3 if kind is PoseModelClass.SAFE_ZONE else 1
        rows.append(ClassDetectionQuality(
            kind, len(members),
            sum(item.confidence for item in members) / len(members) if members else None,
            min((item.confidence for item in members), default=None),
            sum(item.keypoints[0].point is not None and item.keypoints[0].confidence >= keypoint_threshold
                for item in members),
            sum(point.point is not None and point.confidence >= keypoint_threshold
                for item in members for point in item.keypoints[:slots]),
            slots * len(members),
        ))
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class FarDetectionSample:
    """One capture under one settings_id; arrays retain their original pixels.

    A future tuning controller can consume this sample and schedule settings for
    subsequent captures. It must not restart Argus inside the result callback.
    """

    settings_id: str
    raw_frame: CameraFrame
    undistorted_frame: CameraFrame
    result: RealtimeDetectionResult
    class_quality: tuple[ClassDetectionQuality, ...]
    raw_statistics: dict[str, float | int | str | None]

    def as_record(self) -> dict:
        return {
            "settings_id": self.settings_id,
            "frame_sequence": self.raw_frame.sequence,
            "frame_timestamp_ns": self.raw_frame.timestamp_ns,
            "timestamp_source": self.raw_frame.metadata.get("timestamp_source"),
            "image_coordinate_system": "undistorted_pixel",
            "calibration_id": self.undistorted_frame.metadata["calibration_id"],
            "result_timestamp_ns": self.result.timing.result_timestamp_ns,
            "dropped_stale_age_ms": self.result.dropped_stale_age_ms,
            "timing": asdict(self.result.timing),
            "class_quality": {row.model_class.value: asdict(row) for row in self.class_quality},
            "model_detections": [
                {"model_class": item.model_class.value, **asdict(item)}
                for item in self.result.model_detections
            ],
            "raw_statistics": self.raw_statistics,
        }


class FarCameraProcessor:
    """Process the latest capture once; publish diagnostics before drawing.

    The caller owns detector lifecycle. on_result is a synchronous diagnostic
    hook; consumers should enqueue any later tuning work instead of changing
    the live camera here. No truth-free automatic objective is introduced.
    """

    def __init__(
        self,
        camera_model: CameraModel,
        *,
        detector: TargetPoseDetector | None = None,
        keypoint_threshold: float,
        settings_id: str,
        on_result: Callable[[FarDetectionSample], None] | None = None,
    ) -> None:
        self.camera_model = camera_model
        self.detector = detector
        self.keypoint_threshold = keypoint_threshold
        self.settings_id = settings_id
        self.on_result = on_result
        self.valid_pixel_ratio = cv2.countNonZero(camera_model.valid_mask) / camera_model.valid_mask.size

    def __call__(self, frame: CameraFrame) -> CameraFrame:
        prepared = undistort_camera_frame(frame, camera_model=self.camera_model)
        metadata = {**prepared.metadata, "valid_pixel_ratio": self.valid_pixel_ratio,
                    "settings_id": self.settings_id, "visualization_overlay": self.detector is not None}
        if self.detector is None:
            return CameraFrame(frame.sequence, frame.timestamp_ns, prepared.image_bgr, metadata)
        result = self.detector.detect_realtime(prepared, prepared.image_bgr)
        sample = FarDetectionSample(
            self.settings_id, frame, prepared, result,
            detection_quality(result.model_detections, keypoint_threshold=self.keypoint_threshold),
            frame_statistics(frame),
        )
        if self.on_result is not None:
            self.on_result(sample)
        preview = render_target_observations(
            prepared.image_bgr, result.observations, field_features=result.field_features,
            dropped_stale_age_ms=result.dropped_stale_age_ms,
        )
        return CameraFrame(frame.sequence, frame.timestamp_ns, preview, {
            **metadata, "result_timestamp_ns": result.timing.result_timestamp_ns,
            "dropped_stale_age_ms": result.dropped_stale_age_ms,
            "model_detections": len(result.model_detections),
        })
