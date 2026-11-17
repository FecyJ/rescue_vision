from __future__ import annotations

from pathlib import Path
from time import monotonic_ns

import cv2
import numpy as np
import pytest
import yaml

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_camera_detection import (
    load_near_camera_detector_config, load_near_camera_empty_reference,
)
from rescue_vision.data.match_capture import MatchCaptureConfig, MatchDatasetCapture
from rescue_vision.data.near_camera_capture import NearCameraCapture
from rescue_vision.perception.near_camera import NearCameraDetector


PROFILE = Path("configs/near_camera.white_board.yaml")


@pytest.mark.parametrize("filename", [
    "runtime.match.yaml", "runtime.strategy.yaml", "runtime.example.yaml",
])
def test_runtime_near_source_and_profile_share_native_resolution(filename):
    runtime = load_runtime_config(Path("configs") / filename)
    profile = load_near_camera_detector_config(PROFILE)
    assert runtime.near_camera.image_size == profile.image_size == (820, 616)
    assert profile.green_single_area_px == 49000.
    assert profile.black_single_area_px == 9500.
    assert profile.gripper_boundary_margin_px == 4.
    assert profile.half_clamped_inner_offset_px == 8.


def test_native_detection_reference_and_dataset_save_never_resize(monkeypatch, tmp_path):
    from rescue_vision.app.misgrasp_recording import MisgraspRecorder
    from test_match_capture import CALIBRATION
    from test_misgrasp_recording import decision
    from test_near_camera_capture import Source

    def forbidden_resize(*args, **kwargs):
        raise AssertionError("near frames must retain native camera pixels")

    monkeypatch.setattr(cv2, "resize", forbidden_resize)
    config = load_near_camera_detector_config(PROFILE)
    reference = load_near_camera_empty_reference(
        PROFILE.parent / "near_camera_reference/820x616/00003148_3766945128086.png")
    assert reference.image_bgr.shape == (616, 820, 3)
    detector = NearCameraDetector(config, empty_reference=reference)
    image = reference.image_bgr.copy()
    cv2.rectangle(image, (320, 310), (480, 460), (0, 245, 0), -1)
    before = image.copy()
    frame = CameraFrame(17, monotonic_ns(), image)
    observation = detector.detect(frame)
    assert observation.image_size == (820, 616)
    assert observation.frame_sequence == frame.sequence
    assert observation.captured_timestamp_ns == frame.timestamp_ns
    assert observation.targets
    assert all(0 <= p.u < 820 and 0 <= p.v < 616
               for t in observation.targets for p in t.contour)
    np.testing.assert_array_equal(frame.image_bgr, before)
    dataset = MatchDatasetCapture(MatchCaptureConfig(output_dir=tmp_path / "near"),
                                  CALIBRATION, keypoint_threshold=.5, filter_motion=False)
    capture = NearCameraCapture(Source(), dataset)
    dataset.start()
    try:
        capture._latest = frame
        capture.poll(started_timestamp_ns=0)
    finally:
        capture.stop()
    assert dataset.worker_error is None
    assert dataset.written == 1
    saved = cv2.imread(str(next(dataset.output_dir.glob("*.jpg"))))
    assert saved.shape == (616, 820, 3)
    recorder = MisgraspRecorder(tmp_path / "misgrasp")
    recorder.start()
    try:
        recorder.observe(decision(timestamp_ns=observation.published_timestamp_ns,
            reason="misgrasp_open:near_cargo_capacity_exceeded:4>3"), (frame, observation))
    finally:
        recorder.stop()
    images = list((tmp_path / "misgrasp").glob("*.jpg"))
    assert len(images) == 2
    assert all(cv2.imread(str(path)).shape == (616, 820, 3) for path in images)


def test_old_processing_width_and_full_size_frames_are_rejected(tmp_path):
    config = load_near_camera_detector_config(PROFILE)
    detector = NearCameraDetector(config)
    old_frame = CameraFrame(0, 0, np.zeros((1232, 1640, 3), np.uint8))
    with pytest.raises(ValueError, match=r"820, 616.*1640, 1232"):
        detector.detect(old_frame)
    with pytest.raises(ValueError, match=r"820, 616.*1640, 1232"):
        NearCameraDetector(config, empty_reference=old_frame)
    raw = yaml.safe_load(PROFILE.read_text())
    raw["processing_width"] = 820
    path = tmp_path / "old-profile.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="processing_width"):
        load_near_camera_detector_config(path)
