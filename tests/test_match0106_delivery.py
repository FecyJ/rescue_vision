"""Calibrated delivery ownership, real cargo and opposing identity recovery."""
from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D, SafeZoneCornerLocalizer, SafeZoneCornerLocalizerConfig, normalize_angle
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import SafeZoneColor, UndistortedBoundingBox
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample
from test_match import observation, safe_zone_snapshot_for_pose, make_static_map, field_to_ground
from test_match_safe_zone_latency import feed_stationary
from rescue_vision.world import TeamColor
from test_near_gripper_control import G, K, O, B, near


def loaded_d2():
    flow=closed_transport()
    flow._breakup_static_map=make_static_map()
    flow._safe_zone_corner_localizer=SafeZoneCornerLocalizer(flow._breakup_static_map,
        SafeZoneCornerLocalizerConfig(max_observation_age_ms=800))
    flow._greedy_active=False
    flow._greedy_scan_attempted=True
    flow._transport_target_classes=(G,K)
    flow._supply_cargo_peak.retain((G,K))
    flow._cargo_capture_floor_ns=flow._near_gripper_closed_floor_ns=0
    flow._fallback_field_position=FieldPoint(-130,400)
    flow._latest_heading_rad=flow._raw_heading_rad=math.pi/2
    pose=FieldPose2D(flow._fallback_field_position,math.pi/2)
    snap=safe_zone_snapshot_for_pose(1,100_000_000,pose)
    result=flow._safe_zone_corner_localizer.localize(snap.field_features,prior_pose=pose)
    assert result.observation is not None
    flow._safe_zone_calibration_pose=result.observation
    flow._safe_zone_calibration_snapshot=snap
    flow._delivery_route_locked=True
    flow.state=MatchState.TRANSPORT_FORWARD
    flow._safe_zone_phase='forward_d2_line'
    flow._safe_zone_d2_capture_floor_ns=500_000_000
    flow._transport_forward_base_distance_m=0.
    flow._transport_forward_distance_m=.515
    flow._d2_line_heading_rad=math.pi/2
    return flow


def loaded_d1():
    flow = loaded_d2()
    flow._safe_zone_calibration_pose = None
    flow._safe_zone_calibration_snapshot = None
    flow._safe_zone_d2_capture_floor_ns = None
    flow._safe_zone_d1_capture_floor_ns = 500_000_000
    flow._delivery_route_locked = False
    flow._transport_target_classes = (K,)
    flow._supply_cargo_peak.reset()
    flow._supply_cargo_peak.retain((K,))
    flow._fallback_field_position = FieldPoint(-169.1, -513.2)
    flow._safe_zone_phase = 'forward_d1_line'
    flow._transport_forward_distance_m = .929
    flow._d1_line_heading_rad = math.pi/2
    flow._d1_line_start_position = flow._fallback_field_position
    return flow


def zone_scene(frame,capture,ready,pose,*,color=SafeZoneColor.RED,orange=False):
    snap=safe_zone_snapshot_for_pose(frame,capture,pose)
    zone=snap.field_features.safe_zones[0]
    if color is SafeZoneColor.BLUE:
        landmarks=make_static_map().safe_zone_landmarks_for(TeamColor.BLUE)
        zone=replace(zone,
            ground_anchor=replace(zone.ground_anchor,ground=field_to_ground(pose,landmarks.ground_anchor_field)),
            image_left_landmark=replace(zone.image_left_landmark,ground=field_to_ground(pose,landmarks.near_field_corner_a)),
            image_right_landmark=replace(zone.image_right_landmark,ground=field_to_ground(pose,landmarks.near_field_corner_b)))
    zone=replace(zone,physical_color=color,color_fractions=(.10,0.) if color is SafeZoneColor.RED else (0.,.10))
    items=()
    if orange:
        items=(observation(frame,capture,GroundPoint(1300-pose.position.y,pose.position.x-170),
            target_class=O),)
    return replace(snap,result_timestamp_ns=ready,timing=None,observations=items,
        field_features=replace(snap.field_features,result_timestamp_ns=ready,safe_zones=(zone,)))


def test_known_zone_orange_is_background_only_during_uninterrupted_supply_delivery():
    flow=loaded_d2()
    flow._last_timestamp_ns=900_000_000
    flow._record_pose_history(600_000_000,math.pi/2,0.)
    flow._latest_perception=zone_scene(2,600_000_000,900_000_000,
        FieldPose2D(flow._fallback_field_position,math.pi/2),orange=True)
    flow._latest_near_observation=near(900,(G,K,O),capture_ms=600)
    assert flow._near_cargo_conflict(900_000_000) is None
    assert flow._transport_target_classes==(G,K)
    assert 'safe_zone_background_orange_ignored=True' in flow.near_cargo_diagnostic(900_000_000)
    # Losing/re-numbering peripheral targets does not erase established zone evidence.
    flow._latest_perception=None
    assert flow._near_cargo_conflict(1_000_000_000) is None
    # A new actual acquisition must not inherit the old closed-load evidence.
    flow._near_gripper_closed_floor_ns=700_000_000
    flow._latest_near_observation=near(1100,(G,K,O),capture_ms=900)
    assert flow._near_cargo_conflict(1_100_000_000)=='near_cargo_injured_mixed_or_multiple'


@pytest.mark.parametrize('case',['blue','no_zone_evidence','before_calibration','carried_orange'])
def test_background_exclusion_keeps_actual_rule_violations(case):
    flow=loaded_d2()
    flow._last_timestamp_ns=900_000_000
    if case=='carried_orange':flow._transport_target_classes=(O,)
    flow._latest_near_observation=near(900,(G,K,B) if case=='blue' else (O,O) if case=='carried_orange' else (G,K,O),capture_ms=600)
    if case!='no_zone_evidence':
        flow._record_pose_history(600_000_000,math.pi/2,0.)
        flow._latest_perception=zone_scene(2,600_000_000,900_000_000,
            FieldPose2D(flow._fallback_field_position,math.pi/2),orange=True)
    if case=='before_calibration':
        flow._safe_zone_calibration_pose=None
        flow._delivery_route_locked=False
    reason=flow._near_cargo_conflict(900_000_000)
    assert reason=='near_cargo_blue_danger' if case=='blue' else reason=='near_cargo_injured_mixed_or_multiple'


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms',[(5,300,250),(10,600,400)])
def test_slow_zone_background_cannot_release_legal_green_black_and_delivery_moves(poll_ms,delay_ms,period_ms):
    flow=loaded_d2()
    latest=None
    speed=distance=0.
    moved=seen=False
    for ms in range(700,2500,poll_ms):
        distance+=speed*poll_ms/1000
        if ms%10==0:flow.observe_grasp_motion(motion_sample(ms*1_000_000,count=10000+round(distance*10000)))
        if ms>=700+delay_ms and (ms-700-delay_ms)%period_ms==0:
            capture=(ms-delay_ms)*1_000_000
            captured_pose=flow._pose_at(capture)
            pose=FieldPose2D(captured_pose.position,captured_pose.heading_rad)
            latest=zone_scene(ms//period_ms,capture,ms*1_000_000,pose,orange=not seen or ms//period_ms%2==0)
            seen=True
        cargo=near(ms,(G,K,O) if seen else (G,K),capture_ms=ms-delay_ms)
        d=flow.step(ms*1_000_000,perception=latest,near_observation=cargo,heading_rad=math.pi/2,
            cumulative_distance_m=distance,left_speed_feedback_m_s=speed,right_speed_feedback_m_s=speed)
        assert d.state is not MatchState.MISGRASP_OPEN,d.reason
        assert flow._transport_target_classes==(G,K)
        moved|=bool(d.linear_velocity_m_s)
        speed=d.linear_velocity_m_s
        if seen and moved and flow._safe_zone_phase!='forward_d2_line':break
    assert seen and moved


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms',[(5,300,250),(10,600,400)])
@pytest.mark.parametrize('phase,enabled', [('d1', False), ('d1', True), ('d2', False)])
def test_opponent_cannot_interrupt_d1_or_disabled_d2(poll_ms,delay_ms,period_ms,phase,enabled):
    flow=loaded_d1() if phase=='d1' else loaded_d2()
    flow.config=replace(flow.config, safe_zone_opponent_relocalization_enabled=enabled)
    carried=flow._transport_target_classes
    latest=None
    speed=.2
    distance=0.
    moved_with_opponent=False
    seen=0
    for ms in range(700,2000,poll_ms):
        distance+=speed*poll_ms/1000
        if ms%10==0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000,count=10000+round(distance*10000)))
        if ms>=700+delay_ms and (ms-700-delay_ms)%period_ms==0:
            latest=zone_scene(ms//period_ms,(ms-delay_ms)*1_000_000,ms*1_000_000,
                FieldPose2D(FieldPoint(0,-700),-math.pi/2),color=SafeZoneColor.BLUE)
            seen+=1
        d=flow.step(ms*1_000_000,perception=latest,near_observation=near(ms,carried,capture_ms=ms-delay_ms),
            heading_rad=math.pi/2,cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed,right_speed_feedback_m_s=speed)
        assert flow._safe_zone_phase==f'forward_{phase}_line',d.reason
        assert flow._safe_zone_calibration_last_failure is None
        assert flow._transport_target_classes==carried
        assert d.gripper_posture is GripperPosture.CLOSED
        assert flow.estimated_field_position.y>-600  # Opponent fit would jump to -700.
        moved_with_opponent|=latest is not None and d.linear_velocity_m_s>0
        speed=d.linear_velocity_m_s
    assert seen>=2 and moved_with_opponent
    assert f'opponent_relocalization_enabled={enabled}' in flow.safe_zone_diagnostic(latest)


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms',[(5,300,250),(10,600,400)])
def test_explicit_opponent_relocalizes_stopped_cargo_then_actually_restarts_own_route(poll_ms,delay_ms,period_ms):
    flow=loaded_d2()
    flow.config=replace(flow.config, safe_zone_opponent_relocalization_enabled=True)
    carried=flow._transport_target_classes
    latest=None
    speed=.2
    distance=0.
    conflict=relocalized=moved=False
    for ms in range(700,4000,poll_ms):
        distance+=speed*poll_ms/1000
        if ms%10==0:flow.observe_grasp_motion(motion_sample(ms*1_000_000,count=10000+round(distance*10000)))
        if ms>=700+delay_ms and (ms-700-delay_ms)%period_ms==0:
            latest=zone_scene(ms//period_ms,(ms-delay_ms)*1_000_000,ms*1_000_000,
                FieldPose2D(FieldPoint(0,-700),-math.pi/2),color=SafeZoneColor.BLUE)
        d=flow.step(ms*1_000_000,perception=latest,near_observation=near(ms,carried,capture_ms=ms-delay_ms),
            heading_rad=math.pi/2,cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed,right_speed_feedback_m_s=speed)
        assert d.gripper_posture is GripperPosture.CLOSED
        assert d.state is not MatchState.MISGRASP_OPEN
        assert flow._transport_target_classes==carried
        conflict|=flow._safe_zone_phase=='stopping_for_destination_identity'
        relocalized|=d.reason.startswith('safe_zone_identity_relocalized:blue')
        if relocalized and (d.linear_velocity_m_s or d.angular_velocity_rad_s):
            moved=True
            break
        speed=d.linear_velocity_m_s
    assert conflict and relocalized and moved
    assert flow.estimated_field_position.y<0
    assert flow._delivery_route_locked


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_color_conflict_reuses_d1_pose_and_motion_without_a_stopped_image(poll_ms, delay_ms, period_ms):
    flow = loaded_d2()
    flow.config = replace(flow.config, safe_zone_opponent_relocalization_enabled=True,
                          safe_zone_calibration_confirmation_frames=1)
    static_map = make_static_map()
    red, blue = static_map.safe_zone_landmarks

    def shift_blue(point):
        return FieldPoint(point.x + 25, point.y + 20)

    blue = replace(blue, ground_anchor_field=shift_blue(blue.ground_anchor_field),
                   near_field_corner_a=shift_blue(blue.near_field_corner_a),
                   near_field_corner_b=shift_blue(blue.near_field_corner_b))
    flow._breakup_static_map = replace(static_map, safe_zone_landmarks=(red, blue))
    flow._safe_zone_corner_localizer = SafeZoneCornerLocalizer(flow._breakup_static_map,
        flow._safe_zone_corner_localizer.config)
    start = FieldPose2D(flow.estimated_field_position, math.pi / 2)
    flow._safe_zone_calibration_snapshot = None
    flow._latest_cumulative_distance_m = flow._fallback_last_distance_m = 0.0
    flow._latest_perception = zone_scene(1, 300_000_000, 600_000_000, start)
    feed_stationary(flow, 0, 600)
    assert flow._collect_safe_zone_key_sample(600_000_000)
    assert flow._lock_safe_zone_calibration_plan(600_000_000)
    original = flow.safe_zone_calibration_pose
    opposite_start = shift_blue(FieldPoint(-start.position.x, -start.position.y))
    expected_heading = start.heading_rad + .37
    before_turn_m = after_turn_m = 0.0
    conflict_ms = None
    latest = None
    carried = flow.carried_target_classes
    for ms in range(700, 3200, poll_ms):
        now = ms * 1_000_000
        if ms <= 900:
            speed, heading = .24, start.heading_rad
            before_turn_m += speed * poll_ms / 1000
        elif ms <= 1050:
            speed = 0.0
            heading = start.heading_rad + .37 * (ms - 900) / 150
        else:
            heading = expected_heading
            speed = .22
            if conflict_ms is not None:
                speed = .10 if ms <= conflict_ms + period_ms + 50 else 0.0
            after_turn_m += speed * poll_ms / 1000
        distance = before_turn_m + after_turn_m
        if ms % 10 == 0:
            invalid_stop_feedback = (conflict_ms is not None and speed == 0.0
                                     and ms <= conflict_ms + period_ms + 100)
            flow.observe_grasp_motion(motion_sample(now, count=round(distance * 10000),
                gyro=2_500_000 if 900 < ms < 1050 else 0,
                flags=SensorFlags(0) if invalid_stop_feedback else None))
        capture_ms = ms - delay_ms
        if capture_ms >= 1100 and (capture_ms - 1100) % period_ms == 0:
            snap = zone_scene(2 + (capture_ms - 1100) // period_ms, capture_ms * 1_000_000, now,
                FieldPose2D(FieldPoint(100, -550), -math.pi / 2), color=SafeZoneColor.BLUE)
            latest = snap if capture_ms == 1100 else replace(snap, field_features=replace(snap.field_features, safe_zones=()))
        decision = flow.step(now, perception=latest, near_observation=near(ms, carried, capture_ms=capture_ms),
            heading_rad=heading, cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        if flow._safe_zone_phase == 'stopping_for_destination_identity' and conflict_ms is None:
            conflict_ms = ms
        if decision.reason.startswith('safe_zone_identity_relocalized:blue,source=d1_odometry'):
            break
        assert flow.safe_zone_calibration_pose is original
    else:
        pytest.fail('D2 did not recover using the saved D1 fit')

    assert conflict_ms == 1100 + delay_ms
    assert latest.field_features.safe_zones == ()
    assert speed == 0.0 and conflict_ms + period_ms + 100 < ms <= conflict_ms + period_ms + 220
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert flow.carried_target_classes == carried
    expected_x = opposite_start.x - 1000 * after_turn_m * math.cos(expected_heading)
    expected_y = opposite_start.y - 1000 * (before_turn_m + after_turn_m * math.sin(expected_heading))
    assert flow.estimated_field_position.x == pytest.approx(expected_x)
    assert flow.estimated_field_position.y == pytest.approx(expected_y)
    assert flow._latest_heading_rad == pytest.approx(normalize_angle(expected_heading + math.pi))
    assert flow._pose_at(now).position == flow.estimated_field_position
    before_turn = flow._pose_at(900_000_000).position
    assert before_turn.x == pytest.approx(opposite_start.x)
    assert before_turn.y == pytest.approx(opposite_start.y - 1000 * before_turn_m)
    assert flow._safe_zone_phase == 'align_d1_line'
    assert flow._safe_zone_d1_opposite_fit is None
    decision = flow.step(now + poll_ms * 1_000_000, perception=latest, heading_rad=heading,
        cumulative_distance_m=distance, left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
    assert decision.angular_velocity_rad_s != 0.0


@pytest.mark.parametrize('case',['old_turn_frame','stale','missing','unknown','bad_geometry'])
@pytest.mark.parametrize('phase', ['d1', 'd2'])
def test_identity_watch_does_not_interrupt_for_old_turn_or_missing_evidence(case,phase):
    flow=loaded_d1() if phase=='d1' else loaded_d2()
    flow.config=replace(flow.config, safe_zone_opponent_relocalization_enabled=True)
    now=1_500_000_000
    capture=400_000_000 if case=='old_turn_frame' else 100_000_000 if case=='stale' else 1_000_000_000
    scene=zone_scene(2,capture,now,FieldPose2D(FieldPoint(0,-700),-math.pi/2),color=SafeZoneColor.BLUE)
    if case=='missing':scene=replace(scene,field_features=replace(scene.field_features,safe_zones=()))
    if case=='unknown':
        from rescue_vision.perception.field_feature_types import FieldFeatureQuality
        zone=replace(scene.field_features.safe_zones[0],physical_color=SafeZoneColor.UNKNOWN,
            quality=frozenset({FieldFeatureQuality.IDENTITY_UNRESOLVED}))
        scene=replace(scene,field_features=replace(scene.field_features,safe_zones=(zone,)))
    if case == 'bad_geometry':
        zone = scene.field_features.safe_zones[0]
        zone = replace(zone, ground_anchor=replace(zone.ground_anchor, ground=None))
        scene = replace(scene, field_features=replace(scene.field_features, safe_zones=(zone,)))
    flow._latest_perception=scene
    assert flow._maybe_recover_destination_identity(now) is None
    assert flow._safe_zone_phase==f'forward_{phase}_line'


def test_destination_identity_cannot_relocalize_committed_timed_push():
    flow = loaded_d2()
    flow.config = replace(flow.config, safe_zone_opponent_relocalization_enabled=True)
    now = 1_500_000_000
    scene = zone_scene(2, 1_000_000_000, now,
        FieldPose2D(FieldPoint(0, -700), -math.pi/2), color=SafeZoneColor.BLUE)
    push = flow.step(950_000_000, perception=None, heading_rad=math.pi/2,
                     cumulative_distance_m=0.)
    assert push.state is MatchState.TRANSPORT_FORWARD
    flow._safe_zone_phase = "forward_final_closed"
    push = flow.step(960_000_000, perception=None, heading_rad=math.pi/2,
                     cumulative_distance_m=0.)
    assert push.linear_velocity_m_s > 0
    decision = flow.step(now, perception=scene, heading_rad=math.pi/2,
                         cumulative_distance_m=.2)
    assert decision.state is MatchState.TRANSPORT_FORWARD
    assert decision.linear_velocity_m_s > 0
    assert flow._safe_zone_phase == "forward_final_closed"


@pytest.mark.parametrize('phase', ['d1', 'd2'])
def test_start_of_forward_segment_sets_its_capture_floor(phase):
    flow=loaded_d1() if phase=='d1' else loaded_d2()
    flow._safe_zone_phase=f'align_{phase}_line'
    flow._fallback_field_position=(flow._safe_zone_d1_target() if phase=='d1'
                                   else flow._safe_zone_d2_target())
    decision=flow._step_align_red_zone(900_000_000,None,math.pi/2,0.)
    assert decision.state is MatchState.TRANSPORT_FORWARD
    assert getattr(flow,f'_safe_zone_{phase}_capture_floor_ns')==900_000_000


@pytest.mark.parametrize("prior_y,heading,expected_color", [
    (700, math.pi / 2, SafeZoneColor.RED),
    (-700, -math.pi / 2, SafeZoneColor.BLUE),
])
@pytest.mark.parametrize("fractions", [(0.04, 0.0), (0.0, 0.04), (0.0, 0.0), None])
def test_unknown_fits_both_colors_even_when_pixels_support_only_one(
    prior_y, heading, expected_color, fractions,
):
    from rescue_vision.perception.field_feature_types import FieldFeatureQuality

    flow = loaded_d2()
    snap = zone_scene(
        2, 600_000_000, 900_000_000,
        FieldPose2D(FieldPoint(0, -700), -math.pi / 2), color=SafeZoneColor.BLUE,
    )
    zone = replace(
        snap.field_features.safe_zones[0], physical_color=SafeZoneColor.UNKNOWN,
        color_fractions=fractions, quality=frozenset({FieldFeatureQuality.IDENTITY_UNRESOLVED}),
    )
    result = flow._safe_zone_corner_localizer.localize(
        replace(snap.field_features, safe_zones=(zone,)),
        prior_pose=FieldPose2D(FieldPoint(0, prior_y), heading), approach_from_field=True,
    )
    assert result.observation is not None
    assert result.observation.physical_color is expected_color
    assert zone.physical_color is SafeZoneColor.UNKNOWN


@pytest.mark.parametrize('case',['invalid_telemetry','moving','old_frame'])
def test_identity_recovery_does_not_apply_pose_before_valid_stopped_new_capture(case):
    flow=loaded_d2()
    flow.config=replace(flow.config, safe_zone_opponent_relocalization_enabled=True)
    flow._safe_zone_phase='stopping_for_destination_identity'
    flow._safe_zone_calibration_pose=None
    flow._safe_zone_calibration_deadline_ns=3_000_000_000
    for ms in range(500,901,10):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000,
            count=ms*10 if case=='moving' else 0,gyro=500000 if case=='moving' else 0,
            flags=SensorFlags(0) if case=='invalid_telemetry' else SensorFlags(13)))
    capture=400_000_000 if case=='old_frame' else 600_000_000
    flow._latest_perception=zone_scene(2,capture,900_000_000,FieldPose2D(FieldPoint(0,-700),-math.pi/2),color=SafeZoneColor.BLUE)
    before=flow.estimated_field_position
    d=flow._maybe_recover_destination_identity(900_000_000)
    assert d.linear_velocity_m_s==0.
    assert flow.estimated_field_position==before
    assert flow._safe_zone_phase=='stopping_for_destination_identity'


def test_unconfirmed_conflict_resumes_d2_using_original_calibration():
    flow=loaded_d2()
    flow.config=replace(flow.config, safe_zone_opponent_relocalization_enabled=True)
    flow._safe_zone_phase='stopping_for_destination_identity'
    original_pose = flow._safe_zone_calibration_pose
    flow._safe_zone_calibration_last_failure='destination_identity_mismatch:blue'
    flow._safe_zone_calibration_deadline_ns=3_000_000_000
    flow._safe_zone_observation_deadline_ns=800_000_000
    flow.state=MatchState.TRANSPORT_RELEASE
    flow._latest_speed_feedback=(0.,0.)
    for ms in range(500,901,10):flow.observe_grasp_motion(motion_sample(ms*1_000_000))
    flow._latest_heading_rad=0.
    d=flow._maybe_recover_destination_identity(900_000_000)
    assert d.reason == 'safe_zone_destination_conflict_unconfirmed_resume_d2'
    assert flow._safe_zone_phase == 'align_d2_line'
    assert flow._safe_zone_calibration_pose is original_pose
    # A delayed shot from the previous approach cannot stop the new alignment.
    flow._latest_perception=zone_scene(3,750_000_000,1_050_000_000,
        FieldPose2D(FieldPoint(0,-700),-math.pi/2),color=SafeZoneColor.BLUE)
    assert flow._maybe_recover_destination_identity(1_050_000_000) is None
    d = flow._step_align_red_zone(1_050_000_000, None, 0.0, 0.0)
    assert d.angular_velocity_rad_s != 0
    assert flow._safe_zone_phase == 'align_d2_line'
