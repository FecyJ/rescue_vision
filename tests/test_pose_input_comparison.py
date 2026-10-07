from __future__ import annotations

from dataclasses import replace
from time import monotonic_ns

import numpy as np
import pytest

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.evaluation.pose_input_comparison import (
    DiagnosticPose, compare_pose_inputs, draw_comparison, match_keypoints, summarize_comparisons,
)
from rescue_vision.geometry.camera_model import CameraCalibration, CameraModel, CameraModelType
from rescue_vision.geometry.types import RawPixel, UndistortedPixel
from rescue_vision.perception.backend import FakeInferenceBackend
from rescue_vision.perception.types import ModelDetection, PoseKeypoint, PoseModelClass, UndistortedBoundingBox


def camera() -> CameraModel:
    return CameraModel(CameraCalibration(
        calibration_id="synthetic_test", model=CameraModelType.PINHOLE, image_size=(32, 24),
        K=np.array([[20., 0., 16.], [0., 20., 12.], [0., 0., 1.]]),
        D=np.array([.12, -.01, .001, 0., 0.]),
        new_K=np.array([[18., 0., 15.], [0., 19., 11.], [0., 0., 1.]]),
    ))


def detection(point: UndistortedPixel | None, *, kind=3, confidence=0.9) -> ModelDetection:
    return ModelDetection(kind, confidence, UndistortedBoundingBox(1, 1, 30, 22), (
        PoseKeypoint(point, 0.9 if point is not None else 0),
        PoseKeypoint(None, 0), PoseKeypoint(None, 0),
    ))


@pytest.mark.parametrize("raw_first", [True, False])
def test_same_frame_comparison_preserves_raw_identity_and_uses_authoritative_point_transform(raw_first) -> None:
    model = camera()
    raw_point = RawPixel(3, 4)
    expected = model.undistort_pixel(raw_point)
    raw_detection, reference_detection = detection(UndistortedPixel(3, 4)), detection(expected)
    batches = [[raw_detection], [reference_detection]] if raw_first else [[reference_detection], [raw_detection]]
    backend = FakeInferenceBackend(batches)
    original_image = np.arange(32*24*3, dtype=np.uint8).reshape(24, 32, 3)
    unchanged = original_image.copy()
    frame = CameraFrame(18, monotonic_ns(), original_image, {"image_coordinate_system": "raw_pixel"})
    result = compare_pose_inputs(frame, model, backend, detection_threshold=.3,
                                 keypoint_threshold=.3, raw_first=raw_first)
    assert isinstance(result.raw[0].input_keypoints[0], RawPixel)
    assert isinstance(result.undistorted[0].input_keypoints[0], UndistortedPixel)
    assert result.raw[0].undistorted_keypoints[0] == expected
    assert result.record["matches"][0]["keypoint_delta_px"][0] == 0
    assert result.record["inference_order"][0] == ("raw" if raw_first else "undistorted")
    assert result.record["capture_timestamp_ns"] == frame.timestamp_ns
    assert result.record["raw"][0]["coordinate_system"] == "raw_pixel"
    assert result.record["raw"][0]["box_xyxy"] == (1, 1, 30, 22)
    assert np.array_equal(original_image, unchanged)
    assert not backend.closed
    assert draw_comparison(frame, result, width=64).shape == (48, 128, 3)


def test_class_matching_does_not_reuse_reference_or_replace_missing_k0() -> None:
    point = UndistortedPixel(4, 5)
    pose = DiagnosticPose(PoseModelClass.BLUE_DANGER, .9, "undistorted_pixel", (1, 1, 10, 10),
                          (point, None, None), (point, None, None))
    missing = replace(pose, undistorted_keypoints=(None, None, None))
    other_class = replace(pose, model_class=PoseModelClass.GREEN_SUPPLY)
    far = replace(pose, undistorted_keypoints=(UndistortedPixel(100, 100), None, None))
    assert len(match_keypoints([pose, pose, missing, other_class, far], [pose], radius_px=20)) == 1
    assert match_keypoints([missing, other_class, far], [pose], radius_px=20) == []


def test_summary_reports_danger_separately_and_does_not_claim_ground_truth() -> None:
    model = camera()
    frame = CameraFrame(1, monotonic_ns(), np.zeros((24, 32, 3), dtype=np.uint8))
    backend = FakeInferenceBackend([[detection(UndistortedPixel(3, 4))], []])
    result = compare_pose_inputs(frame, model, backend, detection_threshold=.3, keypoint_threshold=.3)
    report = summarize_comparisons([result.record])
    assert report["comparison_is_ground_truth"] is False
    assert report["per_class"]["blue_danger"]["raw_detections"] == 1
    assert report["per_class"]["blue_danger"]["reference_detections"] == 0
    assert report["per_class"]["blue_danger"]["raw_unmatched"] == 1
    assert report["per_class"]["green_supply"]["raw_confidence"] is None
    timing = result.record["durations_ms"]
    assert timing["raw_candidate_ms"] == timing["raw_inference_ms"] + timing["raw_sparse_conversion_ms"]
    assert timing["reference_candidate_ms"] == timing["undistort_image_ms"] + timing["undistorted_inference_ms"]


def test_rejects_already_undistorted_input_before_inference() -> None:
    frame = CameraFrame(0, monotonic_ns(), np.zeros((24, 32, 3), dtype=np.uint8),
                        {"image_coordinate_system": "undistorted_pixel"})
    backend = FakeInferenceBackend([])
    with pytest.raises(ValueError, match="got undistorted_pixel"):
        compare_pose_inputs(frame, camera(), backend, detection_threshold=.3, keypoint_threshold=.3)
