"""The safe-zone top edge is inclusive at zero pixels across calibration."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.geometry.types import UndistortedPixel
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import UndistortedBoundingBox
from test_gripper_width_sequence import motion_sample
from test_match_safe_zone_latency import delayed_pair, feed_stationary, setup_sequence


def top_edge_snapshot(frame: int, capture_ns: int, delay_ms: int, top: float):
    snap = delayed_pair(frame, capture_ns, delay_ms)
    zone = snap.field_features.safe_zones[0]
    zone = replace(zone, box=UndistortedBoundingBox(12, top, 70, 88),
        ground_anchor=replace(zone.ground_anchor, undistorted=UndistortedPixel(40, top)),
        image_right_landmark=replace(zone.image_right_landmark,
                                    undistorted=UndistortedPixel(60, top)))
    return replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("top", [0.0, 0.1, 11.9])
def test_top_edge_delayed_frame_calibrates_without_reverse_or_scan(
    poll_ms, delay_ms, period_ms, top,
):
    seq = setup_sequence()
    seq.config = replace(seq.config, safe_zone_bbox_edge_margin_px=12,
                         safe_zone_calibration_confirmation_frames=1)
    latest = None
    for ms in range(0, delay_ms + 2 * period_ms + 101, poll_ms):
        feed_stationary(seq, ms, ms)
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            frame = (ms - delay_ms) // period_ms + 1
            latest = top_edge_snapshot(frame, (ms - delay_ms) * 1_000_000, delay_ms, top)
        if latest is None:
            continue
        decision = seq.step(ms * 1_000_000, perception=latest, heading_rad=math.pi / 2,
            cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
        assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
        assert not seq._safe_zone_keypoint_reverse_attempted
        if seq.safe_zone_calibration_pose is not None:
            break
    assert seq.safe_zone_calibration_pose is not None
    assert seq._safe_zone_phase == "align_d2_line"
    assert ms <= delay_ms + period_ms + 100


@pytest.mark.parametrize("box", [(11.9, 0, 70, 88), (12, 0, 88.1, 88), (12, 0, 70, 88.1)])
def test_top_zero_keeps_other_bbox_edge_margins(box):
    seq = setup_sequence()
    seq.config = replace(seq.config, safe_zone_bbox_edge_margin_px=12)
    snap = top_edge_snapshot(1, 400_000_000, 300, 0)
    zone = replace(snap.field_features.safe_zones[0], box=UndistortedBoundingBox(*box))
    seq._latest_perception = replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))
    assert not seq._safe_zone_bbox_fully_visible(zone)
    assert not seq._safe_zone_required_points_visible(zone)


@pytest.mark.parametrize("invalid", ["moving", "stale", "before_stop", "invalid_telemetry"])
def test_top_zero_still_requires_stationary_fresh_control_and_capture(invalid):
    seq = setup_sequence()
    seq.config = replace(seq.config, safe_zone_bbox_edge_margin_px=12)
    feed_stationary(seq, 0, 700)
    capture = 400_000_000
    if invalid == "stale":
        capture = 0
        now = 900_000_000
        feed_stationary(seq, 705, 900)
    elif invalid == "before_stop":
        capture = 0
        feed_stationary(seq, 705, 710, count=100)
        feed_stationary(seq, 715, 900, count=100)
        now = 900_000_000
    else:
        now = 710_000_000
        sample = motion_sample(now, gyro=500_000) if invalid == "moving" else motion_sample(
            now, flags=SensorFlags(0))
        seq.observe_grasp_motion(sample)
    seq._latest_perception = top_edge_snapshot(1, capture, 300, 0)
    assert seq._safe_zone_required_points_visible(seq._latest_perception.field_features.safe_zones[0])
    assert not seq._collect_safe_zone_key_sample(now)
    assert seq.safe_zone_calibration_pose is None
