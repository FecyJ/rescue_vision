"""Calibration must advance with delayed frames or leave a failed viewpoint."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.app import MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D
from rescue_vision.perception import UndistortedBoundingBox
from test_gripper_width_sequence import motion_sample
from test_match import safe_zone_snapshot_for_pose
from test_match_safe_zone_latency import setup_sequence


def pair_snapshot(frame: int, capture_ns: int, delay_ms: int, failure: str):
    snap = safe_zone_snapshot_for_pose(
        frame, capture_ns, FieldPose2D(FieldPoint(0, 700), math.pi / 2))
    zone = snap.field_features.safe_zones[0]
    preferred = zone.image_right_landmark
    if failure == "missing":
        preferred = replace(preferred, ground=None, undistorted=None, confidence=0)
    elif failure == "distance":
        preferred = replace(preferred, ground=GroundPoint(437, -900))
    zone = replace(zone, box=UndistortedBoundingBox(10, 10, 70, 90),
                   image_right_landmark=preferred)
    ready_ns = capture_ns + delay_ms * 1_000_000
    return replace(snap, result_timestamp_ns=ready_ns, timing=None,
                   field_features=replace(snap.field_features, result_timestamp_ns=ready_ns,
                                          safe_zones=(zone,)))


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 500, 350), (5, 600, 400)])
@pytest.mark.parametrize("failure", ["missing", "distance"])
def test_valid_alternate_pair_calibrates_without_recovery(poll_ms, delay_ms, period_ms, failure):
    seq = setup_sequence()
    latest = None
    for ms in range(0, 2501, poll_ms):
        now = ms * 1_000_000
        seq.observe_grasp_motion(motion_sample(now))
        if ms >= delay_ms + period_ms and (ms - delay_ms) % period_ms == 0:
            frame = (ms - delay_ms) // period_ms
            latest = pair_snapshot(frame, (ms - delay_ms) * 1_000_000, delay_ms,
                                   failure if frame % 2 else "none")
        if latest is None:
            continue
        decision = seq.step(now, perception=latest, heading_rad=math.pi / 2,
                            cumulative_distance_m=0, left_speed_feedback_m_s=0,
                            right_speed_feedback_m_s=0)
        assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
        if seq.safe_zone_calibration_pose is not None:
            break
    assert seq._safe_zone_phase == "align_d2_line"
    assert seq.safe_zone_calibration_pose.position.y == pytest.approx(700)
    assert len(seq._safe_zone_key_samples) == 2
    assert ms <= delay_ms + 2 * period_ms + 350


def test_pair_selection_fits_each_input_frame_only_once(monkeypatch):
    seq = setup_sequence()
    seq._latest_heading_rad = math.pi / 2
    seq._latest_perception = pair_snapshot(1, 400_000_000, 300, "distance")
    original = seq._safe_zone_corner_localizer.localize
    calls = []

    def localize(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(seq._safe_zone_corner_localizer, "localize", localize)
    for _ in range(200):
        assert seq._safe_zone_required_indices() == (0, 1)
    assert len(calls) == 2
