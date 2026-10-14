from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from rescue_vision.app import match_runtime
from rescue_vision.config.near_camera_detection import (
    load_near_camera_detector_config,
    load_near_camera_empty_reference,
)
from rescue_vision.perception import near_camera


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/near_camera.white_board.yaml"


def test_fixed_reference_is_readable_empty_and_preserves_capture_identity(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config = load_near_camera_detector_config(PROFILE)
    reference = load_near_camera_empty_reference(config.empty_reference_path)
    assert reference is not None
    assert reference.sequence == 552
    assert reference.timestamp_ns == 7765034962018
    assert reference.image_bgr.shape == (1232, 1640, 3)
    detector = near_camera.NearCameraDetector(config, empty_reference=reference)
    result = detector.detect(reference)
    assert not result.targets
    assert result.left_tip is not None and result.right_tip is not None
    assert "body_reference_used" in result.quality
    assert result.reference_frame_sequence == reference.sequence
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
        config = load_near_camera_detector_config(PROFILE)
        shutil.copyfile(config.empty_reference_path, override_path)
    with pytest.raises(AssemblyComplete):
        match_runtime._run_hardware(
            ROOT / "configs/runtime.match.yaml",
            supervised_stop_ready=True,
            near_preview_profile=PROFILE,
            near_empty_reference=override_path,
            observers_enabled=False,
        )
    assert len(captured) == 1
    reference = captured[0]
    assert (reference.sequence, reference.timestamp_ns) == (
        (17, 123456) if override else (552, 7765034962018)
    )
