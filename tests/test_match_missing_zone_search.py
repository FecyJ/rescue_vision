"""Contact recovery searches either zone after trying the nominal team heading."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D, normalize_angle
from rescue_vision.perception import SafeZoneColor, TargetClass
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.world import TeamColor
from noncontact_support import MotionPlant
from test_gripper_width_sequence import motion_sample
from test_match import field_to_ground, make_static_map, observation, safe_zone_snapshot_for_pose
from test_match_safe_zone_latency import feed_stationary, setup_sequence


def carrying_sequence():
    seq = setup_sequence()
    seq._safe_zone_search_enabled = True
    seq.config = replace(seq.config, safe_zone_calibration_confirmation_frames=1,
                         safe_zone_opponent_relocalization_enabled=False)
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    seq._transport_count = 1
    seq._cargo_capture_floor_ns = 0
    return seq


def zone_scene(frame, capture, pose, color=None):
    snap = safe_zone_snapshot_for_pose(frame, capture, pose)
    if color is None:
        return replace(snap, field_features=replace(snap.field_features, safe_zones=()))
    zone = snap.field_features.safe_zones[0]
    if color is SafeZoneColor.BLUE:
        landmarks = make_static_map().safe_zone_landmarks_for(TeamColor.BLUE)
        zone = replace(zone,
            ground_anchor=replace(zone.ground_anchor, ground=field_to_ground(pose, landmarks.ground_anchor_field)),
            image_left_landmark=replace(zone.image_left_landmark, ground=field_to_ground(pose, landmarks.near_field_corner_a)),
            image_right_landmark=replace(zone.image_right_landmark, ground=field_to_ground(pose, landmarks.near_field_corner_b)))
    zone = replace(zone, physical_color=color,
                   color_fractions=(.1, 0.) if color is SafeZoneColor.RED else (0., .1))
    return replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))


@pytest.mark.parametrize('dt,delay,period', [(.005,.3,.25), (.01,.6,.4)])
@pytest.mark.parametrize('team', [TeamColor.RED, TeamColor.BLUE])
def test_gap_tries_team_nominal_heading_before_continuous_search(dt, delay, period, team):
    seq = carrying_sequence()
    seq._motion_max_angular_rad_s = 3
    seq.config = replace(seq.config, safe_zone_fallback_max_angular_velocity_rad_s=3)
    seq._team_color = team
    seq._safe_zone_forward_y_sign = -1.0 if team is TeamColor.BLUE else 1.0
    nominal = seq._safe_zone_forward_heading_rad()
    seq.observe_heading_gap(1_000_000_000)
    plant = MotionPlant(seq, heading=0, dt=dt, latency_s=delay, frame_interval_s=period,
                        perception=lambda f,c,p: zone_scene(f,c,p))
    plant.until(lambda d: seq._safe_zone_phase == 'observing_nominal_safe_zone', seconds=10)
    assert abs(normalize_angle(plant.heading - nominal)) < .1
    assert seq._heading_requires_visual_correction
    plant.until(lambda d: seq._safe_zone_phase == 'searching_any_safe_zone', seconds=3)
    assert plant.decision.angular_velocity_rad_s == pytest.approx(1.6)
    assert all(d.linear_velocity_m_s == 0 for d in plant.records)
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
    assert seq._safe_zone_keypoint_reverse_base_distance_m is None
    assert seq.carried_target_count == 1


@pytest.mark.parametrize('dt,delay,period', [(.005,.3,.25), (.01,.6,.4)])
def test_missing_zone_search_finds_own_zone_and_resumes_original_calibration(dt, delay, period):
    seq = carrying_sequence()
    seq.observe_heading_gap(1_000_000_000)
    # Reported heading is off by 90 degrees; actual zone appears after real search.
    def perception(frame, capture, pose):
        visible = abs(normalize_angle(pose.heading_rad - math.pi)) < .6
        return zone_scene(frame, capture,
                          replace(pose, heading_rad=pose.heading_rad-math.pi/2),
                          SafeZoneColor.RED if visible else None)
    plant = MotionPlant(seq, heading=0, dt=dt, latency_s=delay, frame_interval_s=period,
                        perception=perception)
    plant.until(lambda d: seq._safe_zone_phase == 'align_d2_line', seconds=12)
    assert seq.safe_zone_calibration_pose is not None
    assert seq._safe_zone_calibration_pose.physical_color is SafeZoneColor.RED
    assert not seq._heading_requires_visual_correction
    assert all(d.linear_velocity_m_s == 0 for d in plant.records)


def test_opponent_zone_corrects_large_yaw_then_guides_own_search_without_switch():
    seq = carrying_sequence()
    seq._begin_safe_zone_acquisition(100_000_000)
    seq._safe_zone_phase = 'observing_nominal_safe_zone'
    seq._fallback_field_position = FieldPoint(0, -700)
    seq._raw_heading_rad = seq._latest_heading_rad = math.pi/2
    actual_pose = FieldPose2D(FieldPoint(0, -700), -math.pi/2)
    seq._latest_perception = zone_scene(1, 400_000_000, actual_pose, SafeZoneColor.BLUE)
    feed_stationary(seq, 0, 700)
    decision = seq.step(700_000_000, perception=seq._latest_perception,
                        heading_rad=math.pi/2, cumulative_distance_m=0,
                        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert 'safe_zone_search_relocalized:blue' in decision.reason
    assert seq._safe_zone_phase == 'turning_toward_own_safe_zone'
    assert seq._latest_heading_rad == pytest.approx(-math.pi/2)
    assert seq.safe_zone_calibration_pose is None
    assert abs(normalize_angle(seq._safe_zone_search_target_heading_rad - math.pi/2)) < .2
    assert seq.carried_target_count == 1
    assert seq._transport_count == 1


@pytest.mark.parametrize('dt,delay,period', [(.005,.3,.25), (.01,.6,.4)])
@pytest.mark.parametrize('own_color_unknown', [False, True])
def test_opponent_relocalization_turns_out_of_opponent_view_then_calibrates_own(
    dt, delay, period, own_color_unknown,
):
    from test_match_safe_zone_identity_recovery import unknown_zone

    seq = carrying_sequence()
    seq._fallback_field_position = FieldPoint(0, -700)
    seq.observe_heading_gap(1_000_000_000)

    def perception(frame, capture, pose):
        actual = replace(pose, heading_rad=normalize_angle(pose.heading_rad - math.pi))
        if abs(normalize_angle(actual.heading_rad + math.pi/2)) < .6:
            color = SafeZoneColor.BLUE
        elif abs(normalize_angle(actual.heading_rad - math.pi/2)) < .6:
            color = SafeZoneColor.RED
        else:
            color = None
        snapshot = zone_scene(frame, capture, actual, color)
        if own_color_unknown and color is SafeZoneColor.RED:
            snapshot = unknown_zone(snapshot)
            # Use the weak blue fraction logged before the 01:01 misdelivery.
            zone = replace(snapshot.field_features.safe_zones[0], color_fractions=(0.0, 0.0256))
            snapshot = replace(snapshot, field_features=replace(snapshot.field_features, safe_zones=(zone,)))
        return snapshot

    plant = MotionPlant(seq, heading=math.pi/2, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=perception)
    plant.until(lambda d: 'safe_zone_search_relocalized:blue' in d.reason, seconds=5)
    assert seq.safe_zone_calibration_pose is None
    if own_color_unknown:
        for _ in range(round(4 / dt)):
            plant.tick()
            assert seq.safe_zone_calibration_pose is None
            assert seq._safe_zone_phase != 'align_d2_line'
        assert any(d.angular_velocity_rad_s != 0 for d in plant.records)
        return
    plant.until(lambda d: seq._safe_zone_phase == 'align_d2_line', seconds=12)
    assert seq._safe_zone_calibration_pose.physical_color is SafeZoneColor.RED
    assert seq.carried_target_count == 1
    assert all(d.linear_velocity_m_s == 0 for d in plant.records)
    assert sum('safe_zone_search_relocalized:blue' in d.reason for d in plant.records) == 1


@pytest.mark.parametrize('invalid', ['old_capture', 'invalid_telemetry', 'motion'])
def test_search_never_localizes_from_pre_stop_or_invalid_motion(invalid):
    seq = carrying_sequence()
    seq._begin_safe_zone_acquisition(100_000_000)
    seq._safe_zone_phase = 'stopping_at_search_zone'
    feed_stationary(seq, 0, 700)
    capture = 50_000_000 if invalid == 'old_capture' else 400_000_000
    snap = zone_scene(1, capture, FieldPose2D(FieldPoint(0,700), math.pi/2), SafeZoneColor.RED)
    if invalid == 'invalid_telemetry':
        seq.observe_grasp_motion(motion_sample(710_000_000, flags=SensorFlags(0)))
        seq.observe_grasp_motion(motion_sample(720_000_000, flags=SensorFlags(0)))
    elif invalid == 'motion':
        seq.observe_grasp_motion(motion_sample(710_000_000, gyro=1000000))
    decision = seq.step(720_000_000, perception=snap, heading_rad=math.pi/2,
                        cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert seq.safe_zone_calibration_pose is None
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert seq._safe_zone_phase != 'align_d2_line'


def test_legacy_evidence_wait_has_active_exit_without_retreat():
    seq = carrying_sequence()
    seq._safe_zone_phase = 'calibration_evidence_required'
    plant = MotionPlant(seq, heading=math.pi/2, perception=lambda f,c,p: zone_scene(f,c,p))
    plant.until(lambda d: seq._safe_zone_phase == 'searching_any_safe_zone', seconds=4)
    assert plant.decision.angular_velocity_rad_s > 0
    assert plant.distance == 0


def test_search_rejects_same_bad_geometry_without_refitting_each_control_poll(monkeypatch):
    seq = carrying_sequence()
    seq._begin_safe_zone_acquisition(100_000_000)
    seq._safe_zone_phase = 'observing_nominal_safe_zone'
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi/2
    snap = zone_scene(1,400_000_000,FieldPose2D(FieldPoint(0,700),math.pi/2),SafeZoneColor.BLUE)
    zone = snap.field_features.safe_zones[0]
    snap = replace(snap, field_features=replace(snap.field_features, safe_zones=(replace(zone,
        ground_anchor=replace(zone.ground_anchor, ground=zone.image_left_landmark.ground)),)))
    seq._latest_perception = snap
    feed_stationary(seq,0,700)
    original = seq._safe_zone_corner_localizer.localize
    calls = []
    def localize(*args,**kwargs):
        calls.append(args)
        return original(*args,**kwargs)
    monkeypatch.setattr(seq._safe_zone_corner_localizer,'localize',localize)
    for _ in range(100):
        assert seq._localize_search_safe_zone(700_000_000,snap.field_features.safe_zones[0]) is None
    assert len(calls) == 2


def test_post_scan_reposition_uses_same_frame_with_nearby_blue():
    seq = carrying_sequence()
    seq._safe_zone_phase = 'waiting_for_safe_zone_search_path'
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi/2
    seq._latest_cumulative_distance_m = 0
    seq._latest_speed_feedback = (0,0)
    seq._latest_perception = replace(zone_scene(1,400_000_000,
        FieldPose2D(FieldPoint(0,700),math.pi/2)),observations=(observation(
        1,400_000_000,GroundPoint(0,0),target_class=TargetClass.BLUE_DANGER),))
    feed_stationary(seq,0,700)
    decision = seq._step_safe_zone_acquisition(700_000_000)
    assert seq._safe_zone_phase == 'repositioning_for_safe_zone_search'
    assert decision.linear_velocity_m_s != 0 or decision.angular_velocity_rad_s != 0


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("phase,done_reason", [
    ("waiting_for_safe_zone_search_path", "safe_zone_reposition_complete_start_nominal_search"),
    ("stopping_before_calibration_reposition", "safe_zone_reposition_complete_start_new_calibration"),
])
def test_d1_reposition_turns_in_place_then_drives_the_line(dt, delay, period, phase, done_reason):
    seq = carrying_sequence()
    seq.config = replace(seq.config, safe_zone_d1_to_d2_speed_m_s=1.0,
                         safe_zone_keypoint_reverse_speed_m_s=.1)
    target = seq._safe_zone_d1_target_for_offset(seq.config.safe_zone_calibration_start_offset_mm)
    start = FieldPoint(target.x - 270, target.y + 400)
    seq._fallback_field_position = start
    seq._safe_zone_phase = phase
    bearing = math.atan2(target.y - start.y, target.x - start.x)

    def scene(frame, capture, pose):
        snap = zone_scene(frame, capture, pose)
        if frame % 2:
            snap = replace(snap, observations=(observation(
                frame, capture, GroundPoint(210, 330), target_class=TargetClass.BLUE_DANGER),))
        return snap

    plant = MotionPlant(seq, heading=bearing + .55, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=scene)
    started = plant.until(lambda d: "safe_zone_calibration_reposition_align" in d.reason, seconds=1)
    deadline = seq._safe_zone_calibration_deadline_ns
    assert seq._safe_zone_calibration_reposition_target == target
    assert started.linear_velocity_m_s == 0
    assert started.angular_velocity_rad_s != 0
    first_forward = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=4)
    assert all(d.linear_velocity_m_s == 0 for d in plant.records[:-1])
    assert abs(normalize_angle(plant.heading - bearing)) <= seq.config.noncontact_heading_tolerance_rad
    assert max(abs(first_forward.angular_velocity_rad_s), abs(plant.angular)) < .07
    assert seq._safe_zone_calibration_deadline_ns == deadline
    plant.until(lambda d: d.linear_velocity_m_s >= .6, seconds=.5)
    plant.perception = None
    plant.pending.clear()
    last_frame = plant.latest
    arrived = plant.until(lambda d: d.reason == done_reason, seconds=4)
    assert plant.latest is last_frame
    assert arrived.timestamp_ns < deadline
    assert abs(plant.linear) <= seq._motion_profile.stop_wheel_speed_m_s
    position = seq.estimated_field_position
    assert math.hypot(position.x - target.x, position.y - target.y) <= 35
    assert abs(normalize_angle(plant.heading - bearing)) <= seq.config.noncontact_heading_tolerance_rad
    moving = [d for d in plant.records if abs(d.linear_velocity_m_s) > 0]
    assert max(abs(d.angular_velocity_rad_s) for d in moving) < .07
    assert max(d.linear_velocity_m_s for d in moving) <= 1.0
    assert seq.carried_target_count == 1
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("start,center_target", [
    (FieldPoint(0.0, 700.0), FieldPoint(0.0, 0.0)),
    (FieldPoint(650.0, 1200.0), FieldPoint(650.0, 0.0)),
])
def test_failed_local_reposition_drives_to_center_and_retries_with_original_cargo(
    dt, delay, period, start, center_target,
):
    seq = carrying_sequence()
    seq._motion_max_angular_rad_s = 2.0
    seq.config = replace(seq.config, cluster_relocate_speed_m_s=.5,
                         safe_zone_fallback_max_angular_velocity_rad_s=2.0)
    seq._fallback_field_position = start
    seq._safe_zone_phase = "waiting_for_safe_zone_search_path"
    step = seq.config.safe_zone_calibration_start_offset_mm - seq.config.safe_zone_calibration_min_offset_mm
    seq._safe_zone_search_failed_reposition_targets.update((
        seq._safe_zone_d1_target_for_offset(seq.config.safe_zone_calibration_min_offset_mm),
        seq._safe_zone_d1_target_for_offset(seq.config.safe_zone_calibration_start_offset_mm),
        FieldPoint(start.x - step, start.y), FieldPoint(start.x + step, start.y),
        FieldPoint(start.x, start.y - step),
    ))

    def scene(frame, capture, pose):
        snap = zone_scene(frame, capture, pose)
        return replace(snap, observations=(observation(
            frame, capture, field_to_ground(pose, FieldPoint(0.0, 350.0)),
            target_class=TargetClass.BLUE_DANGER),)) if frame % 2 else snap

    plant = MotionPlant(seq, heading=math.pi/2, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=scene)
    started = plant.until(lambda d: d.reason.startswith("safe_zone_center_retry_start:"), seconds=1)
    assert seq._safe_zone_calibration_reposition_target == center_target
    plant.until(lambda d: d.angular_velocity_rad_s != 0, seconds=1)
    plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=4)
    # Center completion and the transport retry must progress without a new frame.
    plant.perception = None
    plant.pending.clear()
    resumed = plant.until(lambda d: d.reason == "safe_zone_center_resume_transport", seconds=11)
    assert resumed.timestamp_ns - started.timestamp_ns < 12_000_000_000
    assert math.hypot(seq.estimated_field_position.x, seq.estimated_field_position.y) < 70.0
    assert seq._safe_zone_phase == "align_d1_line"
    assert seq.carried_target_count == 1
    assert seq._transport_target_classes == (TargetClass.GREEN_SUPPLY,)
    assert seq._transport_count == 1
    assert seq._inventory_last_delivery_ns is None
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
    plant.until(lambda d: d.state is MatchState.TRANSPORT_FORWARD and d.linear_velocity_m_s > 0, seconds=5)


def test_last_local_reposition_timeout_leaves_the_same_region_without_a_new_frame():
    seq = carrying_sequence()
    local_target = FieldPoint(0.0, 500.0)
    seq._safe_zone_phase = "repositioning_for_safe_zone_search"
    seq._safe_zone_calibration_reposition_target = local_target
    seq._safe_zone_search_failed_reposition_targets.update((
        seq._safe_zone_d1_target_for_offset(seq.config.safe_zone_calibration_min_offset_mm),
        seq._safe_zone_d1_target_for_offset(seq.config.safe_zone_calibration_start_offset_mm),
        FieldPoint(-200.0, 700.0), FieldPoint(200.0, 700.0),
    ))
    plant = MotionPlant(seq, heading=-math.pi / 2)
    plant.tick()
    assert seq._noncontact_key == "safe_zone_calibration_reposition"
    seq._noncontact_started_ns = plant.time_ns - round(seq._noncontact_budget_s * 1e9)
    assert "search_reposition_timed_out" in plant.tick().reason
    assert local_target in seq._safe_zone_search_failed_reposition_targets
    plant.until(lambda d: d.reason.startswith("safe_zone_center_retry_start:"), seconds=.2)
    assert seq._safe_zone_calibration_reposition_target == FieldPoint(0.0, 0.0)
    move = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=.2)
    assert move.gripper_posture is GripperPosture.CLOSED
    assert plant.latest is None


def test_any_zone_with_only_bbox_is_not_used_as_a_pose():
    seq = carrying_sequence()
    seq._begin_safe_zone_acquisition(100_000_000)
    seq._safe_zone_phase = 'observing_nominal_safe_zone'
    snap = zone_scene(1,400_000_000,FieldPose2D(FieldPoint(0,700),math.pi/2),SafeZoneColor.BLUE)
    zone = snap.field_features.safe_zones[0]
    zone = replace(zone, image_left_landmark=replace(zone.image_left_landmark,ground=None),
                   image_right_landmark=replace(zone.image_right_landmark,ground=None))
    seq._latest_perception = replace(snap,field_features=replace(snap.field_features,safe_zones=(zone,)))
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi/2
    feed_stationary(seq,0,700)
    before = seq._heading_offset_rad
    decision = seq._step_safe_zone_acquisition(700_000_000)
    assert seq._heading_offset_rad == before
    assert seq.safe_zone_calibration_pose is None
    assert 'search_observing_any_zone' in decision.reason
