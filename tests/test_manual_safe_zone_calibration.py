from __future__ import annotations

from dataclasses import replace
from itertools import count
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from manual_tests import safe_zone_calibration as calibration
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D
from rescue_vision.perception import PerceptionTiming, RealtimeDetectionResult, SafeZoneColor
from rescue_vision.world import TeamColor
from test_match import field_to_ground, safe_zone_snapshot


@pytest.fixture
def config():
    return load_runtime_config("configs/runtime.match.yaml")


def detection(config, *, color=SafeZoneColor.RED, frame=7, capture_ns=1_000_000_000):
    pose = FieldPose2D(FieldPoint(120, 500 if color is SafeZoneColor.RED else -500),
        math.radians(70 if color is SafeZoneColor.RED else -110))
    landmarks = config.world.static_map.safe_zone_landmarks_for(TeamColor(color.value))
    features = safe_zone_snapshot(frame, capture_ns,
        *(field_to_ground(pose, point) for point in (landmarks.ground_anchor_field,
            landmarks.near_field_corner_a, landmarks.near_field_corner_b))).field_features
    ready_ns = capture_ns + 300_000_000
    features = replace(features, result_timestamp_ns=ready_ns,
        safe_zones=(replace(features.safe_zones[0], physical_color=color),))
    timing = PerceptionTiming(capture_ns, None, capture_ns+100_000_000, ready_ns, ready_ns)
    return RealtimeDetectionResult(frame, (), features, timing), pose


@pytest.mark.parametrize("color", [SafeZoneColor.RED, SafeZoneColor.BLUE])
@pytest.mark.parametrize("missing", [None, "image_left_landmark", "image_right_landmark"])
def test_single_frame_pose_uses_configured_landmarks_and_original_times(config, color, missing):
    result, pose = detection(config, color=color)
    if missing is not None:
        zone = result.field_features.safe_zones[0]
        zone = replace(zone, **{missing: replace(getattr(zone, missing), ground=None, undistorted=None, confidence=0)})
        result = replace(result, field_features=replace(result.field_features, safe_zones=(zone,)))
    # A displaced prior only selects the hypothesis; it must not replace the fitted pose.
    prior = replace(pose, position=FieldPoint(-100, 100))
    record = calibration.calibration_record(result, config.build_safe_zone_corner_localizer(), prior, 1_400_000_000)
    assert record["status"] == "accepted"
    assert record["pose_mm_deg"] == pytest.approx([pose.position.x, pose.position.y, math.degrees(pose.heading_rad)])
    assert record["capture_age_ms"] == 400
    assert record["result_age_ms"] == 100
    assert record["capture_timestamp_ns"] == result.field_features.capture_timestamp_ns
    assert record["physical_color"] == color.value
    assert record["fit_residual_mm"] == pytest.approx(0, abs=1e-8)
    assert len(record["used_roles"]) == (3 if missing is None else 2)


@pytest.mark.parametrize("failure", ["no_features", "no_zone", "stale", "dropped", "missing_k0", "bad_geometry"])
def test_failed_measurement_reports_reason_without_returning_prior(config, failure):
    result, pose = detection(config)
    now = 1_400_000_000
    expected = {"no_features": "no_safe_zone", "no_zone": "no_safe_zone",
        "stale": "observation_stale", "dropped": "observation_stale",
        "missing_k0": "ground_anchor_missing", "bad_geometry": "k0_corner_distance_mismatch"}[failure]
    if failure == "no_features":
        result = replace(result, field_features=None)
    elif failure == "no_zone":
        result = replace(result, field_features=replace(result.field_features, safe_zones=()))
    elif failure == "stale":
        now = 2_000_000_000
    elif failure == "dropped":
        result = replace(result, field_features=None, dropped_stale_age_ms=900)
    else:
        zone = result.field_features.safe_zones[0]
        anchor = replace(zone.ground_anchor, ground=None if failure == "missing_k0" else GroundPoint(5000, 5000))
        result = replace(result, field_features=replace(result.field_features,
            safe_zones=(replace(zone, ground_anchor=anchor),)))
    record = calibration.calibration_record(result, config.build_safe_zone_corner_localizer(), pose, now)
    assert record["status"] == "rejected"
    assert record["pose_mm_deg"] is None
    assert record["reason"] == expected


class FakeSource:
    def __init__(self):
        self.started = self.stopped = False
        self.reads = 0
        self.frame = CameraFrame(7, 1_000_000_000, np.full((100, 100, 3), 120, np.uint8))

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def read(self, timeout):
        self.reads += 1
        if self.reads > 1:
            raise TimeoutError
        return self.frame


@pytest.fixture
def preview(config, monkeypatch):
    source = FakeSource()
    result, pose = detection(config)
    undistorted = replace(source.frame, image_bgr=np.full((100, 100, 3), 60, np.uint8))
    pipeline = SimpleNamespace(source=source, prepare=lambda frame: undistorted)
    calls = []
    closed = []
    detector = SimpleNamespace(detect_realtime=lambda frame, image: calls.append(frame) or result,
        close=lambda: closed.append("detector"))
    shown = []
    for name in ("namedWindow", "resizeWindow"):
        monkeypatch.setattr(calibration.cv2, name, lambda *args: None)
    monkeypatch.setattr(calibration.cv2, "imshow", lambda title, image: shown.append(image.copy()))
    monkeypatch.setattr(calibration.cv2, "getWindowProperty", lambda *args: -1)
    monkeypatch.setattr(calibration.cv2, "getWindowImageRect", lambda *args: (0, 0, 100, 100))
    monkeypatch.setattr(calibration.cv2, "destroyAllWindows", lambda: closed.append("window"))
    timestamps = count(1_400_000_000, 1_000_000)
    monkeypatch.setattr(calibration, "monotonic_ns", lambda: next(timestamps))
    return source, pipeline, detector, pose, calls, closed, shown, undistorted


@pytest.mark.parametrize("raw_inference", [True, False])
def test_enter_outputs_displayed_frame_and_saves_same_frame_evidence(config, monkeypatch, tmp_path, capsys, preview, raw_inference):
    source, pipeline, detector, pose, calls, closed, shown, undistorted = preview
    keys = iter((0xFF0D, 0xFF8D, ord("q")))  # Enter also works while waiting for the next frame.
    monkeypatch.setattr(calibration.cv2, "waitKeyEx", lambda delay: next(keys))
    calibration.run_preview(pipeline, detector, config.build_safe_zone_corner_localizer(), pose,
        raw_inference=raw_inference, output_dir=tmp_path)
    records = [json.loads(path.read_text()) for path in tmp_path.glob("*.json")]
    assert len(records) == 2
    assert all(record["frame_sequence"] == 7 and record["status"] == "accepted" for record in records)
    assert all(record["capture_timestamp_ns"] == source.frame.timestamp_ns for record in records)
    np.testing.assert_array_equal(calibration.cv2.imread(str(next(tmp_path.glob("*_raw.png")))), source.frame.image_bgr)
    np.testing.assert_array_equal(calibration.cv2.imread(str(next(tmp_path.glob("*_detected.png")))), shown[0])
    assert len(calls) == 1 and calls[0] is (source.frame if raw_inference else undistorted)
    assert capsys.readouterr().out.count("位置：") == 2
    assert source.started and source.stopped and closed == ["window", "detector"]


def test_enter_on_old_display_reports_stale_without_reusing_previous_pose(config, monkeypatch, capsys, preview):
    source, pipeline, detector, pose, _, _, _, _ = preview
    now = [1_400_000_000]
    monkeypatch.setattr(calibration, "monotonic_ns", lambda: now[0])
    keys = iter((13, 13, 27))
    def key(delay):
        value = next(keys)
        if source.reads > 1:
            now[0] = 2_000_000_000
        return value
    monkeypatch.setattr(calibration.cv2, "waitKeyEx", key)
    calibration.run_preview(pipeline, detector, config.build_safe_zone_corner_localizer(), pose, raw_inference=False)
    output = capsys.readouterr().out
    assert output.count("位置：") == 1
    assert "校准失败：observation_stale" in output
    assert output.count('"capture_timestamp_ns": 1000000000') == 2


@pytest.mark.parametrize("failure", ["start", "read", "detect", "save"])
def test_preview_failure_closes_camera_backend_and_window(config, monkeypatch, tmp_path, preview, failure):
    source, pipeline, detector, pose, _, closed, _, _ = preview
    def fail(*args, **kwargs):
        raise OSError(failure)
    if failure in ("start", "read"):
        monkeypatch.setattr(source, failure, fail)
    elif failure == "detect":
        detector.detect_realtime = fail
    else:
        monkeypatch.setattr(calibration.cv2, "imwrite", lambda *args: False)
    monkeypatch.setattr(calibration.cv2, "waitKeyEx", lambda delay: 13)
    with pytest.raises(OSError):
        calibration.run_preview(pipeline, detector, config.build_safe_zone_corner_localizer(), pose,
            raw_inference=False, output_dir=tmp_path)
    assert source.stopped and closed == ["window", "detector"]
