"""15:06 approach jitter: carpet overlap and delayed/missing K0."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.match import MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass
from rescue_vision.perception.types import UndistortedBoundingBox
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot
from test_match_approach_continuity import approach_sequence
from test_match_breakup_latency import safe_zone_features


@pytest.mark.parametrize("covered,excluded", [(0, False), (59.9, False), (60, True), (100, True)])
def test_overlap_uses_target_area_and_includes_threshold(covered, excluded):
    seq = approach_sequence()
    box = UndistortedBoundingBox(10, 10, 20, 20)
    # A large carpet makes IoU tiny even when it covers the whole target.
    zone = UndistortedBoundingBox(0, 0, 100, 10 + covered / 10)
    seq._latest_perception = replace(snapshot(1, 0), field_features=safe_zone_features(1, 0, zone))
    assert seq._target_overlaps_safe_zone_bbox(seq._selected_target()) is excluded
    assert seq._graspable_target_is_usable(seq._selected_target()) is not excluded
    decision = seq._step_formal_green_approach(0, 0.0)
    assert (decision.linear_velocity_m_s > 0) is not excluded
    if excluded:
        assert decision.state is MatchState.SEARCH_CLUSTER
        assert decision.reason == "approach_target_in_safe_zone_reselect"


@pytest.mark.parametrize("ratio", [0.3, 0.8])
def test_overlap_ratio_is_loaded_from_runtime_yaml(tmp_path, ratio):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"]["safe_zone_target_overlap_min_ratio"] = ratio
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    seq = approach_sequence()
    seq.config = load_runtime_config(path).match
    seq._latest_perception = replace(snapshot(1, 0), field_features=safe_zone_features(
        1, 0, UndistortedBoundingBox(0, 0, 100, 15)))
    assert seq._target_overlaps_safe_zone_bbox(seq._selected_target()) is (ratio <= 0.5)


@pytest.mark.parametrize("ratio", [0.0, -0.1, 1.01, float("nan")])
def test_invalid_overlap_ratio_reports_actual_value(ratio):
    seq = approach_sequence()
    with pytest.raises(ValueError, match="safe_zone_target_overlap_min_ratio.*got"):
        replace(seq.config, safe_zone_target_overlap_min_ratio=ratio)


def test_recorded_front_green_is_not_filtered_by_background_carpet():
    seq = approach_sequence()
    # Exact preannotation rectangles from frame 4509, 15:06 session.
    box = UndistortedBoundingBox(1093.6357, 101.9386, 1151.2935, 153.2402)
    zone = UndistortedBoundingBox(945.7028, 43.5120, 1390.5554, 116.4023)
    seq._tracker._tracks[1] = replace(seq._selected_target(), box=box)
    seq._latest_perception = replace(snapshot(1, 0), field_features=safe_zone_features(1, 0, zone))
    assert not seq._target_overlaps_safe_zone_bbox(seq._selected_target())
    assert seq._step_formal_green_approach(0, 0).linear_velocity_m_s > 0


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
def test_overlap_flicker_and_missing_k0_advance_to_near_handoff(poll_ms, frame_ms, delay_ms):
    seq = approach_sequence()
    seq._started = True
    seq.config = replace(seq.config, green_approach_speed_m_s=0.4, pickup_terminal_speed_gain_s_inv=4.0)
    seq._tracker._config = replace(seq._tracker._config, max_association_ground_mm=250)
    seq._perception_interval_ns = frame_ms * 1_000_000
    latest = snapshot(1, 0, observation(1, 0, GroundPoint(900, 0)))
    distance = 0.0
    distances = {ms: 0.0 for ms in range(0, delay_ms, poll_ms)}
    cached_seen = False
    task_id = seq.grasp_task.task_id
    for ms in range(delay_ms, 5001, poll_ms):
        now = ms * 1_000_000
        distances[ms] = distance
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now, count=round(distance * 1e5)))
        if ms >= delay_ms and (ms - delay_ms) % frame_ms == 0:
            capture_ms = ms - delay_ms
            frame = capture_ms // frame_ms + 2
            point = GroundPoint(900 - distances[capture_ms] * 1000, 0)
            member = replace(observation(frame, capture_ms * 1_000_000, point), result_timestamp_ns=now)
            if frame % 3 == 0:
                member = replace(member, ground_point=None)
            members = [member]
            if frame % 2:
                members.append(replace(observation(frame, capture_ms * 1_000_000,
                    GroundPoint(1100 - distances[capture_ms] * 1000, 250), box_x=50), result_timestamp_ns=now))
            # 4% / 30% coverage flicker must never erase the target core.
            zone = UndistortedBoundingBox(0, 0, 100, 10.4 if frame % 2 else 13)
            latest = replace(snapshot(frame, capture_ms * 1_000_000, *members),
                result_timestamp_ns=now, timing=None, field_features=replace(
                    safe_zone_features(frame, capture_ms * 1_000_000, zone), result_timestamp_ns=now))
        decision = seq.step(now, perception=latest, heading_rad=0,
            cumulative_distance_m=distance, left_speed_feedback_m_s=0.4, right_speed_feedback_m_s=0.4)
        if decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            assert ms < 4500
            assert seq.grasp_task.task_id == task_id
            break
        assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN, decision.reason
        assert decision.linear_velocity_m_s > 0, decision.reason
        assert seq.selected_track_id == 1
        cached_seen |= decision.reason.startswith("approach_green_with_recent_geometry")
        distance += decision.linear_velocity_m_s * poll_ms / 1000
    else:
        pytest.fail("approach never handed off to near-field grasp")
    assert cached_seen


@pytest.mark.parametrize("blocker", [TargetClass.BLUE_DANGER, TargetClass.BLACK_CORE])
def test_recent_geometry_accepts_navigation_contact_in_safe_zone_box(blocker):
    seq = approach_sequence()
    seq._step_formal_green_approach(0, 0)
    now = 100_000_000
    seq._record_pose_history(now, 0, 0)
    # The entry loses K0 while another object appears in its corridor.
    member = replace(observation(2, now, GroundPoint(900, 0)), ground_point=None)
    other = observation(2, now, GroundPoint(300, 0), target_class=blocker, box_x=50)
    seq._latest_perception = replace(snapshot(2, now, member, other),
        field_features=safe_zone_features(2, now, UndistortedBoundingBox(40, 0, 100, 100)))
    seq._update_tracker(now, seq._latest_perception)
    assert seq._target_is_fresh(seq._tracker.tracks[-1], now)
    decision = seq._step_formal_green_approach(now, 0)
    assert decision.linear_velocity_m_s > 0
    assert "recent_geometry" in decision.reason


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_missing_geometry_expires_and_reappearance_can_reselect(poll_ms):
    seq = approach_sequence()
    seq._step_formal_green_approach(0, 0)
    seq._tracker._tracks[1] = replace(seq._selected_target(), ground_point=None)
    deadline = seq._green_geometry_deadline_ns
    for ms in range(poll_ms, 1301, poll_ms):
        now = ms * 1_000_000
        seq._record_pose_history(now, 0, 0)
        decision = seq._step_formal_green_approach(now, 0)
        assert seq._green_geometry_deadline_ns == deadline
        if seq.state is MatchState.SEARCH_CLUSTER:
            break
        assert decision.linear_velocity_m_s > 0
    else:
        pytest.fail("old geometry kept the approach alive")
    assert ms <= 1010
    assert decision.angular_velocity_rad_s != 0
    assert not seq._near_field_failures
    seq._update_tracker(now, snapshot(3, now, observation(3, now, GroundPoint(900, 0))))
    seq._begin_green_transport(now, seq._tracker.tracks[0])
    decision = seq._step_formal_green_align(now)
    assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert seq._step_formal_green_approach(now, 0).linear_velocity_m_s > 0


def test_safe_zone_field_path_still_rejects_small_image_overlap():
    seq = approach_sequence()
    seq._fallback_field_position = FieldPoint(-300, 900)
    seq._latest_heading_rad = 1.5707963267948966
    seq._pose_history.clear()
    seq._record_pose_history(0, seq._latest_heading_rad, 0)
    seq._green_target_field_point = FieldPoint(-300, 1800)
    decision = seq._step_formal_green_approach(0, 0)
    assert decision.linear_velocity_m_s == 0


def test_recent_geometry_requires_measured_pose_and_does_not_claim_stationary():
    seq = approach_sequence()
    seq._step_formal_green_approach(0, 0)
    seq._tracker._tracks[1] = replace(seq._selected_target(), ground_point=None)
    seq.observe_grasp_motion(motion_sample(0, count=0))
    seq.observe_grasp_motion(motion_sample(100_000_000, count=1000, gyro=1_000_000))
    seq._pose_history.clear()
    decision = seq._step_formal_green_approach(100_000_000, 0.01)
    assert decision.linear_velocity_m_s == 0
    assert seq.grasp_stationary_since_ns(100_000_000) is None


def test_geometry_cache_uses_latest_measurement_and_keeps_capture_time():
    seq = approach_sequence()
    now = 100_000_000
    seq._record_pose_history(now, 0, 0)
    seq._update_tracker(now, snapshot(2, now, observation(2, now, GroundPoint(940, 0))))
    assert seq._selected_green_point(now).x == pytest.approx(940)
    seq._update_tracker(200_000_000, snapshot(3, 200_000_000,
        replace(observation(3, 200_000_000, GroundPoint(940, 0)), ground_point=None)))
    seq._record_pose_history(200_000_000, 0, 0)
    cached = seq._selected_green_point(200_000_000, allow_cached_geometry=True)
    assert cached.x == pytest.approx(940)
    assert seq._green_geometry_capture_ns == now
    assert seq._selected_green_point(200_000_000) is None
