from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from rescue_vision.app import match_runtime
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import (
    load_near_camera_detector_config,
    load_near_camera_empty_reference,
)
from rescue_vision.perception import near_camera
from rescue_vision.perception.types import HsvRange, TargetClass


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/near_camera.white_board.yaml"
HISTORICAL_REFERENCE = ROOT / "configs/near_camera_reference/820x616/00003148_3766945128086.png"


def historical_config():
    config = load_near_camera_detector_config(PROFILE)
    return replace(config, empty_reference_path=HISTORICAL_REFERENCE,
        arm_range=HsvRange((95, 0, 40), (145, 150, 180)),
        right_arm_range=HsvRange((95, 0, 60), (145, 150, 180)),
        arm_reference_tips_normalized=((420/820, 192/616), (422/820, 200/616)),
        colors=replace(config.colors, black_core=(
            HsvRange((0, 0, 0), (179, 255, 25)), HsvRange((0, 0, 0), (179, 80, 45)))))


def test_fixed_reference_is_readable_empty_and_preserves_capture_identity(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config = historical_config()
    reference = load_near_camera_empty_reference(config.empty_reference_path)
    assert reference is not None
    assert reference.sequence == 3148
    assert reference.timestamp_ns == 3766945128086
    assert reference.image_bgr.shape == (616, 820, 3)
    # Use the historical asset's own HSV and cap partition.
    detector = near_camera.NearCameraDetector(config, empty_reference=reference)
    result = detector.detect(reference)
    assert not result.targets
    assert result.left_tip is not None and result.right_tip is not None
    # Both physical tips sit right of u=410. The old midpoint cut discarded
    # the left cap; the gray right claw needs its measured HSV range.
    assert (result.left_tip.point.u, result.left_tip.point.v) == pytest.approx((420, 192), abs=4)
    assert (result.right_tip.point.u, result.right_tip.point.v) == pytest.approx((421, 200), abs=4)
    assert "body_reference_used" in result.quality
    assert result.reference_frame_sequence == reference.sequence
    assert result.reference_captured_timestamp_ns == reference.timestamp_ns


@pytest.mark.parametrize("kind,bgr", [
    (TargetClass.GREEN_SUPPLY, (0, 245, 0)),
    (TargetClass.BLACK_CORE, (15, 15, 15)),
    (TargetClass.ORANGE_INJURED, (0, 140, 245)),
    (TargetClass.BLUE_DANGER, (245, 100, 0)),
])
def test_new_entity_is_not_absorbed_into_replacement_claw_reference(kind, bgr):
    config = historical_config()
    reference = load_near_camera_empty_reference(config.empty_reference_path)
    image = reference.image_bgr.copy()
    if kind is TargetClass.BLACK_CORE:
        cv2.fillPoly(image, [np.array(((375, 350), (325, 475), (475, 475)))], bgr)
    else:
        cv2.rectangle(image, (325, 325), (475, 475), bgr, -1)
    frame = CameraFrame(803, reference.timestamp_ns + 250_000_000, image)
    result = near_camera.NearCameraDetector(config, empty_reference=reference).detect(frame)
    assert any(t.appearance_class is kind and t.inside_closed_gripper for t in result.targets)
    assert result.captured_timestamp_ns == frame.timestamp_ns
    assert result.reference_captured_timestamp_ns == reference.timestamp_ns


def test_reference_can_be_disabled_for_a_different_installation(tmp_path):
    data = yaml.safe_load(PROFILE.read_text())
    data["empty_reference_path"] = None
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(data))
    config = load_near_camera_detector_config(path)
    assert config.empty_reference_path is None
    assert load_near_camera_empty_reference(config.empty_reference_path) is None


def test_missing_explicit_reference_is_reported(tmp_path):
    path = tmp_path / "1_100.jpg"
    with pytest.raises(OSError, match=str(path)):
        load_near_camera_empty_reference(path)


@pytest.mark.parametrize("override", [False, True])
def test_match_assembles_profile_reference_or_cli_override_before_hardware(monkeypatch, tmp_path, override):
    captured = []
    class AssemblyComplete(Exception):
        pass

    def detector(config, *, empty_reference):
        captured.append(empty_reference)
        raise AssemblyComplete

    monkeypatch.setattr(near_camera, "NearCameraDetector", detector)
    override_path = None
    if override:
        override_path = tmp_path / "17_123456.jpg"
        shutil.copyfile(HISTORICAL_REFERENCE, override_path)
    with pytest.raises(AssemblyComplete):
        match_runtime._run_hardware(
            ROOT / "configs/runtime.match.yaml",
            near_preview_profile=PROFILE,
            near_empty_reference=override_path,
            observers_enabled=False,
        )
    assert len(captured) == 1
    reference = captured[0]
    if override:
        assert (reference.sequence, reference.timestamp_ns) == (17, 123456)
    else:
        assert reference is None


def test_gray_right_claw_requires_recalibrated_hsv_and_cap_partition():
    config = historical_config()
    reference = load_near_camera_empty_reference(config.empty_reference_path)
    # This HSV regression keeps the historical 3148 capture's calibration.
    old_right = HsvRange((0, 0, 125), (179, 150, 220))
    old_result = near_camera.NearCameraDetector(replace(config, right_arm_range=old_right)).detect(reference)
    assert old_result.right_tip is None or old_result.right_tip.point.v > 220
    current = near_camera.NearCameraDetector(config).detect(reference)
    assert current.right_tip is not None
    assert current.right_tip.point.v == pytest.approx(200.0, abs=4)
    assert current.left_tip is not None
    assert current.left_tip.point.v == pytest.approx(192.0, abs=4)
