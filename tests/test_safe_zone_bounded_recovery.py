"""Calibration leaves failed regions instead of restarting small view changes."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint, UndistortedPixel
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import SafeZoneColor, TargetClass, UndistortedBoundingBox
from test_match import observation, safe_zone_snapshot_for_pose
from test_gripper_width_sequence import motion_sample
from test_match_safe_zone_identity_recovery import unknown_zone
from test_match_safe_zone_latency import delayed_pair, feed_stationary, setup_sequence


def carrying_sequence():
    seq = setup_sequence()
    seq.config = replace(seq.config, safe_zone_calibration_confirmation_frames=1,
                         safe_zone_injured_target_field=FieldPoint(165, 1115))
    seq._transport_count = 1
    seq._transport_target_classes = (TargetClass.ORANGE_INJURED,)
    seq._cargo_capture_floor_ns = 0
    return seq


def test_identity_conflict_turns_toward_destination_despite_complete_bbox():
    seq = carrying_sequence()
    seq._safe_zone_phase = 'turning_for_safe_zone_calibration'
    seq._safe_zone_calibration_last_failure = 'destination_identity_mismatch:blue'
    seq._latest_perception = unknown_zone(delayed_pair(1, 400_000_000, 300))
    seq._latest_heading_rad = seq._raw_heading_rad = math.radians(-100)
    seq._latest_cumulative_distance_m = 0
    seq._latest_speed_feedback = (0, 0)
    feed_stationary(seq, 0, 700)
    seq._step_safe_zone_calibration_recovery(700_000_000)
    position, target = seq.estimated_field_position, seq._safe_zone_transport_endpoint()
    expected = math.atan2(target.y - position.y, target.x - position.x)
    assert seq._noncontact_controller.target_heading_rad == pytest.approx(expected)


@pytest.mark.parametrize('dt,delay,period', [(.005, .3, .25), (.01, .6, .4)])
def test_viewpoint_completion_without_new_frame_preserves_region_deadline(dt, delay, period):
    seq = carrying_sequence()
    seq._safe_zone_phase = 'turning_for_safe_zone_calibration'
    plant = MotionPlant(seq, heading=math.pi / 2, dt=dt,
                        latency_s=delay, frame_interval_s=period)
    plant.tick()
    deadline = seq._safe_zone_calibration_deadline_ns
    plant.until(lambda d: d.reason == 'safe_zone_viewpoint_changed_stop_before_calibration', seconds=4)
    assert seq._safe_zone_calibration_deadline_ns == deadline
    assert plant.latest is None
    assert abs(plant.heading - math.pi / 2) > .2


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_nonessential_clipped_bbox_and_corner_flicker_allow_first_valid_frame(poll_ms, delay_ms, period_ms):
    seq = carrying_sequence()
    latest = None
    for ms in range(0, 2001, poll_ms):
        feed_stationary(seq, ms, ms)
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            latest = delayed_pair((ms - delay_ms) // period_ms + 1,
                                  (ms - delay_ms) * 1_000_000, delay_ms)
            zone = replace(latest.field_features.safe_zones[0],
                           box=UndistortedBoundingBox(0, 0, 100, 100))
            latest = replace(latest, field_features=replace(latest.field_features, safe_zones=(zone,)))
        if latest is None:
            continue
        decision = seq.step(ms * 1_000_000, perception=latest, heading_rad=math.pi / 2,
                            cumulative_distance_m=0, left_speed_feedback_m_s=0,
                            right_speed_feedback_m_s=0)
        assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
        if seq.safe_zone_calibration_pose is not None:
            break
    assert seq._safe_zone_phase == 'align_d2_line'
    assert ms <= delay_ms + period_ms + 100
    assert seq.carried_target_count == 1


def test_selected_clipped_anchor_cannot_commit_even_with_complete_bbox():
    seq = carrying_sequence()
    feed_stationary(seq, 0, 700)
    snap = delayed_pair(1, 400_000_000, 300)
    zone = snap.field_features.safe_zones[0]
    zone = replace(zone, ground_anchor=replace(zone.ground_anchor, undistorted=UndistortedPixel(0, 50)))
    seq._latest_perception = replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))
    assert not seq._collect_safe_zone_key_sample(700_000_000)
    assert seq.safe_zone_calibration_pose is None


@pytest.mark.parametrize('dt,delay,period', [(.005, .3, .25), (.01, .6, .4)])
def test_persistent_failure_searches_then_new_valid_pair_resumes(dt, delay, period):
    from test_match_missing_zone_search import carrying_sequence, zone_scene
    seq = carrying_sequence()
    seq._safe_zone_phase = 'calibration_evidence_required'
    plant = MotionPlant(seq, heading=math.pi/2, dt=dt,
        latency_s=delay, frame_interval_s=period,
        perception=lambda frame,capture,pose: zone_scene(frame,capture,pose))
    plant.until(lambda d: seq._safe_zone_phase == 'searching_any_safe_zone', seconds=4)
    assert plant.decision.angular_velocity_rad_s > 0
    assert plant.distance == 0
    assert seq.carried_target_count == 1
    plant.perception = lambda frame,capture,pose: zone_scene(frame,capture,pose, SafeZoneColor.RED)
    plant.until(lambda d: seq._safe_zone_phase == 'align_d2_line', seconds=4)
    assert seq.safe_zone_calibration_pose is not None
    assert seq._transport_count == 1



def test_no_plan_window_matches_delay_and_two_capture_intervals():
    seq = carrying_sequence()
    seq._perception_interval_ns = 400_000_000
    seq._latest_perception = delayed_pair(1, 400_000_000, 600)
    feed_stationary(seq, 0, 1000)
    seq._begin_safe_zone_keypoint_reobserve(1_000_000_000)
    # Window is anchored to physical stationary evidence, not phase entry.
    since = seq._stationary_motion.stationary_since(1_000_000_000)
    assert seq._safe_zone_observation_deadline_ns == since + 1_400_000_000


def test_stopping_wait_reports_evidence_ages_and_attempt_deadline():
    seq = carrying_sequence()
    feed_stationary(seq, 0, 700)
    seq.observe_grasp_motion(motion_sample(705_000_000, flags=SensorFlags(0)))
    decision = seq.step(705_000_000, perception=delayed_pair(1, 400_000_000, 300),
                        heading_rad=math.pi / 2, cumulative_distance_m=0,
                        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    for text in ['vehicle_still_moving_before_calibration', 'confirmed=0/1', 'capture_age_ms=',
                 'ready_age_ms=', 'stationary_since_ns=', 'attempt_deadline_ns=']:
        assert text in decision.reason


def test_unknown_selection_uses_valid_destination_geometry_once_per_frame(monkeypatch):
    seq = carrying_sequence()
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi / 2
    snap = unknown_zone(delayed_pair(1, 400_000_000, 300))
    good = replace(snap.field_features.safe_zones[0], confidence=.7)
    bad = replace(good, confidence=.99, image_right_landmark=replace(
        good.image_right_landmark, ground=GroundPoint(437, -900)))
    seq._latest_perception = replace(snap, field_features=replace(snap.field_features, safe_zones=(bad, good)))
    original = seq._safe_zone_corner_localizer.localize
    calls = []
    def localize(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(seq._safe_zone_corner_localizer, 'localize', localize)
    for _ in range(100):
        assert seq._own_safe_zone_observation() is good
    assert len(calls) == 2


@pytest.mark.parametrize('invalid', ['danger', 'field_boundary', 'telemetry'])
def test_failed_region_cannot_reposition_through_real_risk_or_without_control(invalid):
    seq = carrying_sequence()
    seq._safe_zone_phase = 'repositioning_for_calibration'
    seq._safe_zone_calibration_reposition_target = FieldPoint(400, 700)
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi / 2
    seq._latest_cumulative_distance_m = 0
    seq._latest_speed_feedback = (0, 0)
    feed_stationary(seq, 0, 700)
    if invalid == 'danger':
        snap = delayed_pair(1, 400_000_000, 300)
        seq._latest_perception = replace(snap, observations=(observation(
            1, 400_000_000, GroundPoint(0, -300), target_class=TargetClass.BLUE_DANGER),))
    elif invalid == 'field_boundary':
        seq._safe_zone_calibration_reposition_target = FieldPoint(2000, 700)
    now = 2_000_000_000 if invalid == 'telemetry' else 700_000_000
    decision = seq._step_transport_release(now)
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert seq.safe_zone_calibration_pose is None
    assert seq.carried_target_count == 1
    if invalid != 'telemetry':
        assert 'path_blocked' in decision.reason
    else:
        assert 'feedback_unavailable' in decision.reason


@pytest.mark.parametrize('delay_ms', [300, 600])
def test_danger_check_uses_calibration_latency_budget(delay_ms):
    seq = carrying_sequence()
    feed_stationary(seq, 0, 1000)
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi / 2
    snap = delayed_pair(1, (1000 - delay_ms) * 1_000_000, delay_ms)
    seq._latest_perception = replace(snap, observations=(observation(
        1, snap.capture_timestamp_ns, GroundPoint(0, -300), target_class=TargetClass.BLUE_DANGER),))
    assert not seq._safe_zone_calibration_path_clear(1_000_000_000, FieldPoint(400, 700))
    assert seq._last_relocation_path_blocker == 'blocked_target:blue_danger'


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_failed_fit_does_not_spend_long_confirmation_budget_without_a_plan(poll_ms, delay_ms, period_ms):
    seq = carrying_sequence()
    seq.config = replace(seq.config, safe_zone_keypoint_reobserve_timeout_s=10)
    seq._perception_interval_ns = period_ms * 1_000_000
    latest = None
    for ms in range(0, 2501, poll_ms):
        feed_stationary(seq, ms, ms)
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            latest = delayed_pair((ms - delay_ms) // period_ms + 1,
                                  (ms - delay_ms) * 1_000_000, delay_ms)
            zone = latest.field_features.safe_zones[0]
            zone = replace(zone, image_left_landmark=replace(zone.image_left_landmark,
                           ground=GroundPoint(437, 900), undistorted=UndistortedPixel(50, 50), confidence=.9), image_right_landmark=replace(
                           zone.image_right_landmark, ground=GroundPoint(437, -900)))
            latest = replace(latest, field_features=replace(latest.field_features, safe_zones=(zone,)))
        if latest is None:
            continue
        decision = seq.step(ms * 1_000_000, perception=latest, heading_rad=math.pi / 2,
                            cumulative_distance_m=0, left_speed_feedback_m_s=0,
                            right_speed_feedback_m_s=0)
        assert seq.safe_zone_calibration_pose is None
        if decision.linear_velocity_m_s != 0:
            break
    assert decision.linear_velocity_m_s < 0
    assert ms <= delay_ms + 2 * period_ms + 100
    assert seq.carried_target_count == 1


@pytest.mark.parametrize('dt', [.005, .01])
def test_retreat_resumes_remaining_distance_after_danger_clears(dt):
    seq = carrying_sequence()
    seq._safe_zone_phase = 'retreating_after_calibration_failure'
    seq._safe_zone_calibration_retreat_base_distance_m = .3
    plant = MotionPlant(seq, heading=math.pi / 2, dt=dt)
    plant.distance = .3
    plant.until(lambda d: plant.distance < .26, seconds=2)
    snap = delayed_pair(1, plant.time_ns, 0)
    plant.latest = replace(snap, observations=(observation(
        1, plant.time_ns, GroundPoint(-200, 0), target_class=TargetClass.BLUE_DANGER),))
    blocked = plant.tick()
    assert blocked.linear_velocity_m_s == blocked.angular_velocity_rad_s == 0
    assert 'retreat_path_blocked:blocked_target:blue_danger' in blocked.reason
    assert seq._safe_zone_calibration_retreat_base_distance_m == .3
    plant.latest = delayed_pair(2, plant.time_ns, 0)
    plant.until(lambda d: seq._safe_zone_phase == 'calibration_evidence_required', seconds=3)
    assert .18 < plant.distance < .22
    assert seq.carried_target_count == 1
