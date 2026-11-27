from __future__ import annotations

from dataclasses import replace
from collections import deque
import math
from pathlib import Path

import pytest
import yaml

from noncontact_support import MotionPlant
from rescue_vision.app.d3_delivery import maybe_begin_d3_delivery
from rescue_vision.app.near_field_grasp import GraspSelection
from rescue_vision.config import load_runtime_config
from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint, UndistortedPixel
from rescue_vision.perception import TargetClass, UndistortedBoundingBox
from rescue_vision.perception.field_feature_types import (
    FieldFeatureDetectionResult, FieldPoseKeypoint, SafeZoneColor, SafeZonePoseObservation,
)
from rescue_vision.world import TeamColor
from test_breakup_planner import plans, target as breakup_target
from test_d3_delivery import d3_sequence
from test_gripper_width_sequence import motion_sample
from test_match import field_to_ground, observation, runtime_config, snapshot
from test_match_breakup import frozen_plan, sequence as breakup_sequence
from test_match_near_field import _preparation, _sequence
from test_near_field_grasp import selector, target


def with_complete_entrance(scene, color, *, anchor, left, right):
    points = tuple(FieldPoseKeypoint(UndistortedPixel(u, 77), ground, .95)
                   for u, ground in ((45, anchor), (15, left), (75, right)))
    zone = SafeZonePoseObservation(UndistortedBoundingBox(12, 2, 80, 80), *points,
                                   color, .95, frozenset())
    return replace(scene, field_features=FieldFeatureDetectionResult(
        scene.frame_sequence, scene.capture_timestamp_ns, scene.result_timestamp_ns,
        (100, 100), (zone,), None,
    ))


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms,team,injured", [
    (5, 250, 300, TeamColor.RED, False), (10, 400, 600, TeamColor.BLUE, True),
])
@pytest.mark.parametrize("local_hit", [True, False])
def test_d3_observed_entrance_overrides_disagreeing_field_strip(poll_ms, frame_ms, delay_ms, team, injured, local_hit):
    runtime = load_runtime_config("configs/runtime.match.yaml")
    cargo = TargetClass.ORANGE_INJURED if injured else TargetClass.GREEN_SUPPLY
    blocker = TargetClass.ORANGE_INJURED if injured else TargetClass.BLUE_DANGER
    flow = d3_sequence(team, (cargo,))
    flow._safe_zone_corner_localizer = runtime.build_safe_zone_corner_localizer()
    landmarks = runtime.world.static_map.safe_zone_landmarks_for(team)
    sign = 1 if team is TeamColor.RED else -1
    center_x = sign * (165 if injured else -165)
    point = FieldPoint(center_x + (0 if local_hit else sign * 200), landmarks.ground_anchor_field.y - sign * 100)

    def scene(frame, stamp, odometry_pose):
        pose = replace(odometry_pose, position=FieldPoint(odometry_pose.position.x + sign * 200,
                                                         odometry_pose.position.y))
        observations = [observation(frame, stamp, field_to_ground(pose, point), target_class=blocker)]
        if frame % 2 == 0:
            observations.append(observation(frame, stamp, GroundPoint(560, 240), box_x=38))
        return with_complete_entrance(snapshot(frame, stamp, *observations), SafeZoneColor(team.value),
            anchor=field_to_ground(pose, landmarks.ground_anchor_field),
            left=field_to_ground(pose, landmarks.near_field_corner_a),
            right=field_to_ground(pose, landmarks.near_field_corner_b))

    plant = MotionPlant(flow, heading=sign * math.pi / 2, dt=poll_ms / 1000, perception=scene,
                        latency_s=delay_ms / 1000, frame_interval_s=frame_ms / 1000)
    flow._safe_zone_phase = "test_wait_for_perception"
    plant.until(lambda _: plant.latest is not None, seconds=1)
    flow._safe_zone_phase = "align_d2_line"
    decision = plant.tick()
    if local_hit:
        assert "d3_delivery_triggered:" in decision.reason
        assert "trigger_coordinates=entrance" in decision.reason
    else:
        assert flow._d3_delivery is None
    plant.until(lambda item: item.linear_velocity_m_s > 0, seconds=4)
    assert (flow._d3_delivery is not None) is local_hit


@pytest.mark.parametrize("offset,depth,hit", [(50, 200, True), (51, 200, False), (0, 0, False)])
def test_rotated_d3_strip_uses_metric_edges_without_a_capture_pose(offset, depth, hit):
    runtime = load_runtime_config("configs/runtime.match.yaml")
    flow = d3_sequence()
    flow._safe_zone_corner_localizer = runtime.build_safe_zone_corner_localizer()
    c, s = math.cos(.31), math.sin(.31)

    def rotated(x, y):
        return GroundPoint(c * x - s * y, s * x + c * y)

    capture = 1_000_000_000
    block = observation(1, capture, rotated(600 - depth, 165 - offset), target_class=TargetClass.BLUE_DANGER)
    scene = with_complete_entrance(snapshot(1, capture, block), SafeZoneColor.RED,
                                  anchor=rotated(600, 0), left=rotated(600, 330), right=rotated(600, -330))
    flow._latest_perception = scene
    flow._update_tracker(capture, scene)
    assert flow._pose_at(capture) is None
    assert (maybe_begin_d3_delivery(flow, capture) is not None) is hit


@pytest.mark.parametrize("entry_mm,map_y,box_x,purple,excluded", [
    (550, 850, 30, True, False), (350, 450, 75, True, True), (350, 850, 30, False, True),
])
def test_visible_entrance_precedes_map_and_box_for_grasp_candidates(entry_mm, map_y, box_x, purple, excluded):
    runtime = load_runtime_config("configs/runtime.match.yaml")
    flow = _sequence(transports=1, config=runtime.match)
    flow._safe_zone_corner_localizer = runtime.build_safe_zone_corner_localizer()
    flow._fallback_field_position = FieldPoint(0, map_y)
    flow._latest_heading_rad = math.pi / 2
    capture = 1_000_000_000
    point = GroundPoint(400, 0)
    member = replace(observation(1, capture, point, box_x=box_x), near_side_purple_fence_checked=True,
                     near_side_purple_fence_visible=purple)
    blue = replace(observation(1, capture, point, box_x=box_x, target_class=TargetClass.BLUE_DANGER),
                   near_side_purple_fence_checked=True, near_side_purple_fence_visible=True)
    raw = snapshot(1, capture, member, blue)
    scene = with_complete_entrance(raw, SafeZoneColor.RED, anchor=GroundPoint(entry_mm, 0),
                                  left=GroundPoint(entry_mm, 330), right=GroundPoint(entry_mm, -330))
    fallback = frozenset() if excluded else frozenset({0})
    assert flow.grasp_excluded_observation_indices(raw) == fallback
    assert flow.grasp_excluded_observation_indices(scene) == (frozenset({0}) if excluded else frozenset())
    flow._last_timestamp_ns = capture + 801_000_000
    stale = replace(scene, dropped_stale_age_ms=801.0)
    assert flow.grasp_excluded_observation_indices(stale) == fallback


def test_visible_entrance_replaces_drifted_path_boundary_but_keeps_robot_frame_aim():
    runtime = load_runtime_config("configs/runtime.match.yaml")
    flow = _sequence(transports=1, config=runtime.match)
    flow._safe_zone_corner_localizer = runtime.build_safe_zone_corner_localizer()
    origin, heading = FieldPoint(0, -780), -math.pi / 2
    flow._fallback_field_position, flow._latest_heading_rad = origin, heading
    flow._last_timestamp_ns = 1_000_000_000
    flow._record_pose_history(flow._last_timestamp_ns, heading, 0.0)
    scene = with_complete_entrance(snapshot(1, flow._last_timestamp_ns), SafeZoneColor.BLUE,
                                  anchor=GroundPoint(800, 0), left=GroundPoint(800, 330), right=GroundPoint(800, -330))
    assert flow._safe_zone_path_blocked(heading, .4, grasping=True)
    flow._latest_perception = scene
    observed = flow._observed_grasp_zone(scene, flow._last_timestamp_ns)
    assert observed is not None and observed.entrance is not None
    assert flow._safe_zone_path_blocked(heading, .4, grasping=True) is False
    assert flow._safe_zone_path_blocked(heading + math.pi, 2.0, grasping=True)  # Other zone on the map.
    assert not flow._near_field_segment_clear(heading, .8, grasping=True)  # Endpoint beyond the physical field.

    targets = [breakup_target(1, 270, 10), breakup_target(2, 300, 50)]
    assert not plans(targets, origin=origin, heading_rad=heading, approach=False)
    corrected = plans(targets, origin=origin, heading_rad=heading, approach=False, observed_zone=observed)
    reference = plans(targets, origin=FieldPoint(0, -320), heading_rad=heading, approach=False)
    assert corrected and reference
    assert (corrected[0].aim, corrected[0].heading_rad) == (
        reference[0].aim, reference[0].heading_rad,
    )
    assert corrected[0].forward_distance_mm < reference[0].forward_distance_mm


@pytest.mark.parametrize("poll_ms,period_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
@pytest.mark.parametrize("entry_mm,reason", [
    (80, "breakup_origin_in_safe_zone_margin"),
    (440, "breakup_observed_safe_zone_stop_and_reselect"),
])
def test_observed_blue_entrance_rejects_push_through_it_when_odometry_is_behind(
    poll_ms, period_ms, delay_ms, entry_mm, reason,
):
    runtime = load_runtime_config("configs/runtime.match.yaml")
    flow = _sequence(transports=1, config=runtime.match)
    flow._safe_zone_corner_localizer = runtime.build_safe_zone_corner_localizer()
    flow._started = True
    flow._fallback_field_position = FieldPoint(0, -430)
    heading = -math.pi / 2
    capture = period_ms * 1_000_000
    publish = (period_ms + delay_ms) * 1_000_000
    points = tuple(FieldPoseKeypoint(UndistortedPixel(u, 400), GroundPoint(entry_mm, y), .95)
                   for u, y in ((1150, 0), (800, 330), (1500, -330)))
    zone = SafeZonePoseObservation(UndistortedBoundingBox(600, 200, 1700, 450), *points,
                                   SafeZoneColor.BLUE, .95, frozenset())
    features = FieldFeatureDetectionResult(2, capture, publish, (2304, 1296), (zone,), None)
    scene = replace(snapshot(2, capture), field_features=features, result_timestamp_ns=publish, timing=None)
    for ms in range(0, period_ms + delay_ms + poll_ms, poll_ms):
        now = ms * 1_000_000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now))
        flow._record_pose_history(now, heading, 0)
    flow._latest_perception = scene
    flow._latest_heading_rad = heading
    context = flow.grasp_recovery_context(scene)
    assert context is not None and context.observed_zone is not None

    targets = [breakup_target(1, 270, 10), breakup_target(2, 300, 0)]
    options = dict(config=runtime.match, origin=context.origin, heading_rad=heading,
                   approach=False, compensate_contact_gap=True)
    assert plans(targets, **options)
    rejected = []
    assert not plans(targets, observed_zone=context.observed_zone, rejections=rejected, **options)
    if entry_mm == 80:
        assert any("reason=breakup_origin_in_safe_zone_margin" in line for line in rejected)
    else:
        assert any("observed_safe_zone" in line or "edge_target_requires_direct_grasp" in line
                   for line in rejected)
    stroke_mm = 330 if entry_mm == 440 else 200
    assert flow._observed_grasp_path_blocked(publish, heading, stroke_mm)
    if entry_mm == 440:
        assert not flow._observed_grasp_path_blocked(publish, heading, 200)
    clipped = replace(scene, frame_sequence=3, field_features=None)
    assert flow._observed_grasp_zone(clipped, publish + poll_ms * 1_000_000) is context.observed_zone
    flow.state = MatchState.BREAKUP_FORWARD
    frozen_plan(flow, forward=stroke_mm, approach=0, heading=heading)
    blocked = flow.step(publish + poll_ms * 1_000_000, perception=clipped, heading_rad=heading,
                        cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert blocked.state is MatchState.SEARCH_CLUSTER
    assert blocked.reason == reason
    assert blocked.soft_brake


@pytest.mark.parametrize("poll_ms,stroke_mm", [(5, 303.2), (10, 200)])
def test_short_breakup_converges_with_delayed_wheels(poll_ms, stroke_mm):
    flow = breakup_sequence()
    flow.state = MatchState.BREAKUP_FORWARD
    frozen_plan(flow, forward=stroke_mm, approach=0)
    step_s = poll_ms / 1000
    # Command lag and deceleration use the 16:55 wheel-speed trace scale.
    wheel_commands = deque([0.0] * round(0.09 / step_s))
    speed = distance = peak = 0.0
    for ms in range(0, 4000, poll_ms):
        now = ms * 1_000_000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now, count=round(distance * 100000)))
        decision = flow.step(now, perception=None, heading_rad=0, cumulative_distance_m=distance,
                             left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        wheel_commands.append(decision.linear_velocity_m_s)
        delayed = wheel_commands.popleft()
        speed += min(4.0 * step_s, max(-2.5 * step_s, delayed - speed))
        distance += speed * step_s
        peak = max(peak, distance)
        if decision.state is MatchState.SEARCH_CLUSTER:
            break
    assert decision.state is MatchState.SEARCH_CLUSTER, decision.reason
    assert stroke_mm - 1 <= peak * 1000 <= stroke_mm + flow.config.breakup_braking_margin_mm


@pytest.mark.parametrize("margin,blocked", [(None, True), (170, True), (0, False)])
def test_safe_zone_path_margin_loads_and_controls_vehicle_path(tmp_path, margin, blocked):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"].update(robot_footprint_radius_mm=160.0, safety_margin_mm=10.0,
                        breakup_gripper_offset_mm=200.0)
    raw["match"].pop("safe_zone_path_margin_mm")
    if margin is not None:
        raw["match"]["safe_zone_path_margin_mm"] = margin
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    flow = load_runtime_config(path).build_match_sequence()
    flow._fallback_field_position = FieldPoint(0, 0)
    flow._latest_heading_rad = -math.pi / 2

    assert flow._near_field_segment_clear(-math.pi / 2, 1.0) is not blocked
    assert flow._near_field_segment_clear(-math.pi / 2, 1.13) is False
    assert not flow._ground_in_safe_zone(GroundPoint(1000, 0), 0, for_candidate=True)
    assert flow._robot_path_clearance_mm() == 210.0


def test_grasp_field_and_zone_margins_are_independently_configurable(tmp_path):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"].update(grasp_field_clearance_mm=100.0, grasp_safe_zone_margin_mm=0.0,
                        side_grasp_clearance_mm=50.0, side_grasp_safe_zone_margin_mm=0.0,
                        robot_footprint_radius_mm=300.0, breakup_gripper_offset_mm=400.0,
                        safety_margin_mm=50.0)
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    flow = load_runtime_config(path).build_match_sequence()
    flow._fallback_field_position = FieldPoint(0, 0)

    def verdict():
        field = flow._near_field_static_path(0.0, 1.37, grasping=True)
        zone = flow._near_field_static_path(math.pi / 2, 1.12, grasping=True)
        scene = flow._side_grasp_scene(0)
        return (field.field_boundary, zone.safe_zone,
                scene.travel_blocker(FieldPoint(0, 0), FieldPoint(1370, 0)),
                scene.travel_blocker(FieldPoint(0, 0), FieldPoint(0, 1120)))

    baseline = flow.config
    assert verdict() == (False, False, None, None)
    flow.config = replace(baseline, grasp_field_clearance_mm=140)
    assert verdict() == (True, False, None, None)
    flow.config = replace(baseline, side_grasp_clearance_mm=140)
    assert verdict() == (False, False, "field_boundary", None)
    flow.config = replace(baseline, grasp_safe_zone_margin_mm=25)
    assert verdict() == (False, True, None, None)
    flow.config = replace(baseline, side_grasp_safe_zone_margin_mm=25)
    assert verdict() == (False, False, None, "safe_zone")


@pytest.mark.parametrize("extension,margin,blocked", [(150, 10, False), (200, 10, True), (150, 50, True)])
def test_observed_grasp_zone_uses_its_own_forward_extension_and_margin(extension, margin, blocked):
    runtime = load_runtime_config("configs/runtime.match.yaml")
    flow = _sequence(config=runtime_config(
        grasp_observed_safe_zone_forward_extension_mm=extension,
        grasp_observed_safe_zone_margin_mm=margin,
        safety_margin_mm=80,
    ))
    flow._safe_zone_corner_localizer = runtime.build_safe_zone_corner_localizer()
    now = 1_000_000_000
    flow._fallback_field_position = FieldPoint(0, 0)
    flow._latest_heading_rad = 0.0
    flow._last_timestamp_ns = now
    flow._record_pose_history(now, 0.0, 0.0)
    flow._latest_perception = with_complete_entrance(
        snapshot(1, now), SafeZoneColor.RED, anchor=GroundPoint(800, 0),
        left=GroundPoint(800, 330), right=GroundPoint(800, -330))
    assert flow._complete_observed_grasp_zone() is not None
    assert flow._observed_grasp_path_blocked(now, 0.0, 600) is blocked


@pytest.mark.parametrize("margin", [-1, True, float("inf"), "170"])
def test_safe_zone_path_margin_requires_nonnegative_finite_mm(tmp_path, margin):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"]["safe_zone_path_margin_mm"] = margin
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))

    with pytest.raises(ValueError, match="match.safe_zone_path_margin_mm"):
        load_runtime_config(path)


def test_breakup_start_margin_loads_and_defaults_to_200_mm(tmp_path):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    assert raw["match"].pop("breakup_safe_zone_start_margin_mm") == 200.0
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert load_runtime_config(path).match.breakup_safe_zone_start_margin_mm == 200.0

    raw["match"]["breakup_safe_zone_start_margin_mm"] = 180
    path.write_text(yaml.safe_dump(raw))
    assert load_runtime_config(path).match.breakup_safe_zone_start_margin_mm == 180.0


@pytest.mark.parametrize("state", [MatchState.BREAKUP_SETTLE, MatchState.MISGRASP_SETTLE])
def test_near_safe_zone_resumes_search_without_waiting_for_breakup_frames(state):
    flow = _sequence(config=runtime_config(safe_zone_calibration_stop_confirm_time_s=0.01))
    flow._started = True
    flow._fallback_field_position = FieldPoint(0, 980)
    flow.state = state
    if state is MatchState.BREAKUP_SETTLE:
        flow._breakup_proposal = frozen_plan(flow, approach=0, heading=0.3)
        flow._breakup_frozen_plan = flow._breakup_proposal
        flow._breakup_alignment_done = False
    for ms in range(0, 51, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))

    decision = flow.step(50_000_000, perception=None, heading_rad=0, cumulative_distance_m=0)
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason == "breakup_origin_in_safe_zone_margin"
    assert flow._breakup_plan is None
    assert not flow._misgrasp_breakup_active
    decision = flow.step(55_000_000, perception=None, heading_rad=0, cumulative_distance_m=0)
    assert decision.angular_velocity_rad_s != 0


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
@pytest.mark.parametrize("direct", [True, False])
def test_near_safe_zone_accepts_delayed_grasp_and_skips_delayed_recovery(
    poll_ms, frame_ms, delay_ms, direct,
):
    flow = _sequence(transports=1, max_observation_age_ms=1000, config=runtime_config(
        green_max_age_ms=1000, safe_zone_calibration_stop_confirm_time_s=0.01,
    ))
    flow._started = True
    flow._fallback_field_position = FieldPoint(0, -970)
    heading = 0.0
    capture = frame_ms * 1_000_000
    publish_ms = frame_ms + delay_ms
    publish = publish_ms * 1_000_000
    ready = publish + 20_000_000
    member = target(x=300, cls=TargetClass.ORANGE_INJURED, timestamp=capture, frame=2)
    scene = replace(snapshot(2, capture, member.observation), result_timestamp_ns=publish, timing=None)
    plan = selector().select((member,), policy=flow.near_field_policy).plan
    assert plan is not None
    preparation = replace(
        _preparation(plan, session_id=flow.near_field_session_id, timestamp_ns=capture),
        result_timestamp_ns=publish, prepared_timestamp_ns=ready,
    )
    if not direct:
        recovery = plans([breakup_target(1, 290, 0), breakup_target(2, 320, 0)], approach=False)[0]
        preparation = replace(preparation, selection=GraspSelection(None, ("blocked_target:2",)),
                              recovery_checked=True, recovery_plan=recovery)

    for ms in range(0, publish_ms + 20 + poll_ms, poll_ms):
        now = ms * 1_000_000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now))
        if now < publish:
            flow._record_pose_history(now, heading, 0.0)
            continue
        if now == publish:
            assert flow.grasp_scene_capture_valid(scene, now)
            flow.record_grasp_planning_submission(scene, now)
        clear = flow.near_field_plan_path_clear(plan, heading) if direct and now == ready else None
        decision = flow.step(
            now, perception=scene, heading_rad=heading, cumulative_distance_m=0.0,
            left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0,
            near_field_preparation=preparation if now == ready else None,
            near_field_path_clear=clear,
        )
        if now < ready:
            assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, decision.reason
    if direct:
        assert decision.reason.startswith("near_field_opening:"), decision.reason
        assert decision.gripper_angles_deg is not None
    else:
        assert decision.state is MatchState.RELOCATE_FORWARD, decision.reason
        assert "breakup_origin_in_safe_zone_margin" in flow.near_field_last_failure_diagnostic


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
@pytest.mark.parametrize("crosses_boundary,far_evidence", [
    (False, None), (True, None), (True, "inside"), (True, "outside"), (True, "full_outside"),
    (False, "full_clear"),
    (True, "different_target"),
    (True, "danger_intrusion"),
])
def test_delayed_grasp_checks_actual_safe_zone_boundary(
    poll_ms, frame_ms, delay_ms, crosses_boundary, far_evidence,
):
    flow = _sequence(transports=1, max_observation_age_ms=1000, config=runtime_config(
        safe_zone_path_margin_mm=170, green_max_age_ms=1000,
    ))
    flow._near_field_grasp_config = replace(flow._near_field_grasp_config, target_final_x_mm=162)
    full_entrance = far_evidence in {"full_outside", "full_clear"}
    if far_evidence == "outside" or full_entrance:
        runtime = load_runtime_config("configs/runtime.match.yaml")
        flow._safe_zone_corner_localizer = runtime.build_safe_zone_corner_localizer()
    flow._fallback_field_position = FieldPoint(0, -540)
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER
    heading = -math.pi / 2
    orange = TargetClass.ORANGE_INJURED
    distance = speed = 0.0
    captured = {}
    latest = None
    drove = False
    entrance_offset = -45 if far_evidence == "inside" else 200 if far_evidence == "full_clear" else 45

    def with_entrance(scene, entrance_x):
        if full_entrance:
            return with_complete_entrance(scene, SafeZoneColor.BLUE, anchor=GroundPoint(entrance_x, 0),
                                          left=GroundPoint(entrance_x, 330), right=GroundPoint(entrance_x, -330))
        points = tuple(FieldPoseKeypoint(UndistortedPixel(u, 23), GroundPoint(entrance_x, y), .95)
                       for u, y in ((40, 0), (5, 330), (75, -330)))
        zone = SafeZonePoseObservation(UndistortedBoundingBox(0, 1, 80, 30), *points,
                                       SafeZoneColor.BLUE, .95, frozenset())
        return replace(scene, field_features=FieldFeatureDetectionResult(
            scene.frame_sequence, scene.capture_timestamp_ns, scene.result_timestamp_ns,
            (100, 100), (zone,), None,
        ))

    for ms in range(0, 5500, poll_ms):
        now = ms * 1_000_000
        distance += speed * poll_ms / 1000
        if ms % frame_ms == 0:
            captured[ms] = GroundPoint(575 - distance * 1000, 0)
        capture_ms = ms - delay_ms
        if capture_ms in captured:
            frame = capture_ms // frame_ms + 1
            capture = capture_ms * 1_000_000
            member = observation(frame, capture, captured[capture_ms], target_class=orange)
            members = [replace(member, near_side_purple_fence_checked=True) if far_evidence else member]
            if frame % 2 == 0:
                members.append(observation(frame, capture, GroundPoint(500, 200), box_x=50))
            latest = replace(snapshot(frame, capture, *members), result_timestamp_ns=now, timing=None)
            if far_evidence:
                latest = with_entrance(latest, captured[capture_ms].x + entrance_offset)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now, count=round(distance * 100000)))
        decision = flow.step(now, perception=latest, heading_rad=heading,
                             cumulative_distance_m=distance,
                             left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        speed = decision.linear_velocity_m_s
        drove |= speed > 0.0
        if decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            break
    assert drove
    assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, (decision.reason, distance)
    assert flow.estimated_field_position.y == pytest.approx(-665, abs=5)

    orange_range = 1115 + flow.estimated_field_position.y
    capture_ms = ((ms + 100 + frame_ms - 1) // frame_ms) * frame_ms
    capture = capture_ms * 1_000_000
    frame = capture_ms // frame_ms + 1
    member_range = orange_range - 115 if far_evidence == "different_target" else orange_range
    orange_member = target(x=member_range, cls=orange, timestamp=capture, frame=frame)
    if far_evidence:
        orange_member = replace(orange_member, handoff_matched=True)
    plan = selector().select((orange_member,), policy=flow.near_field_policy).plan
    assert plan is not None
    if crosses_boundary:
        plan = replace(plan, forward_distance_mm=470)
    if not full_entrance:
        assert flow._safe_zone_path_blocked(heading, plan.forward_distance_mm / 1000) is True
    published_ms = capture_ms + delay_ms
    newer_frame_ms = published_ms + frame_ms
    ready_ms = (newer_frame_ms if far_evidence == "danger_intrusion" else published_ms) + 20
    prepared = replace(
        _preparation(plan, session_id=flow.near_field_session_id, timestamp_ns=capture),
        result_timestamp_ns=published_ms * 1_000_000,
        prepared_timestamp_ns=ready_ms * 1_000_000,
    )
    for stopped_ms in range(ms + poll_ms, ready_ms + poll_ms, poll_ms):
        now = stopped_ms * 1_000_000
        if stopped_ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now, count=round(distance * 100000)))
        if stopped_ms == published_ms:
            latest = replace(snapshot(frame, capture, orange_member.observation),
                             result_timestamp_ns=now, timing=None)
            if far_evidence == "outside" or full_entrance:
                latest = with_entrance(latest, orange_range + entrance_offset)
            assert flow.grasp_scene_capture_valid(latest, now)
            flow.record_grasp_planning_submission(latest, now)
        if stopped_ms == newer_frame_ms and far_evidence == "danger_intrusion":
            capture_ns = capture + frame_ms * 1_000_000
            latest = replace(snapshot(frame + 1, capture_ns,
                observation(frame + 1, capture_ns, GroundPoint(orange_range, 0), target_class=orange),
                observation(frame + 1, capture_ns, GroundPoint(280, 0), target_class=TargetClass.BLUE_DANGER,
                            box_x=50)), result_timestamp_ns=now, timing=None)
        ready = stopped_ms == ready_ms
        if far_evidence == "danger_intrusion":
            flow.grasp_planning_pending = published_ms <= stopped_ms < ready_ms
        clear = flow.near_field_plan_path_clear(plan, heading) if ready else None
        decision = flow.step(now, perception=latest, heading_rad=heading,
                             cumulative_distance_m=distance,
                             left_speed_feedback_m_s=0, right_speed_feedback_m_s=0,
                             near_field_preparation=prepared if ready else None,
                             near_field_path_clear=False if ready and far_evidence == "full_clear" else clear)
        if not ready:
            assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, decision.reason
            assert decision.gripper_angles_deg is None
    if far_evidence == "danger_intrusion":
        assert clear is True
        assert flow.near_field_active_plan is None
        assert decision.linear_velocity_m_s == 0 and decision.gripper_angles_deg is None
    elif far_evidence == "full_outside":
        assert decision.reason.endswith("grasp_observed_safe_zone_blocked")
        assert flow.near_field_active_plan is None
        assert decision.linear_velocity_m_s == 0 and decision.gripper_angles_deg is None
    elif crosses_boundary and far_evidence != "outside":
        assert clear is False
        assert "reason=static_path_blocked" in flow.near_field_last_failure_diagnostic
        assert decision.state is MatchState.RELOCATE_FORWARD
        assert decision.linear_velocity_m_s == 0 and decision.gripper_angles_deg is None
    else:
        assert clear is True
        assert decision.reason.startswith("near_field_opening:"), decision.reason
        assert decision.gripper_angles_deg is not None
        if far_evidence == "full_clear":
            assert flow.near_field_active_plan.forward_distance_mm == plan.forward_distance_mm
            assert flow.near_field_active_plan.members == plan.members
    if far_evidence == "outside":
        assert flow.grasp_task.outside_zone_grasp
        assert flow._observed_grasp_path_blocked(now, heading, plan.forward_distance_mm)
        assert flow.near_field_plan_path_clear(plan, heading) is True
        assert flow._near_field_path_clear(replace(plan, forward_distance_mm=700), heading) is False
        for moving_ms in range(ready_ms + poll_ms, ready_ms + 500, poll_ms):
            now = moving_ms * 1_000_000
            if moving_ms % 10 == 0:
                flow.observe_grasp_motion(motion_sample(now, count=round(distance * 100000)))
            decision = flow.step(now, perception=latest, heading_rad=heading,
                                 cumulative_distance_m=distance,
                                 left_speed_feedback_m_s=0, right_speed_feedback_m_s=0,
                                 near_field_path_clear=flow.near_field_plan_path_clear(plan, heading))
            assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, decision.reason
            if decision.linear_velocity_m_s > 0:
                break
        assert decision.linear_velocity_m_s > 0, decision.reason


def test_approach_allows_handoff_path_that_only_enters_zone_margin():
    flow = _sequence(transports=1, config=runtime_config(safe_zone_path_margin_mm=170))
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER
    orange = observation(1, 0, GroundPoint(1450, 350), target_class=TargetClass.ORANGE_INJURED)
    decision = flow.step(0, perception=snapshot(1, 0, orange),
                         heading_rad=-math.pi / 2, cumulative_distance_m=0.0)
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert "orange_injured,accepted" in flow.approach_seed_diagnostic(0)


def test_black_supplementary_grasp_from_2132_log_stops_before_blue_zone():
    flow = _sequence(transports=4, config=runtime_config(safe_zone_path_margin_mm=100))
    flow._fallback_field_position = FieldPoint(226.99, -780.15)
    heading = -1.3874
    flow._latest_heading_rad = heading
    flow._greedy_active = True
    member = target(x=391.66, cls=TargetClass.BLACK_CORE)
    plan = selector().select((member,), policy=flow.near_field_policy).plan
    assert plan is not None
    plan = replace(plan, forward_distance_mm=316.46)

    assert flow._safe_zone_path_blocked(heading, 0.31646) is True
    assert flow.near_field_plan_path_clear(plan, heading) is True


def test_field_edge_target_stays_eligible_while_vehicle_path_must_stay_in_bounds():
    flow = _sequence(transports=1, config=load_runtime_config("configs/runtime.match.yaml").match)
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER
    flow._fallback_field_position = FieldPoint(1250, 0)
    heading = math.pi / 2
    # The block is 50 mm inside the east wall. The approach seed is already in range.
    member = observation(1, 0, GroundPoint(300, -200), target_class=TargetClass.BLACK_CORE)
    flow.step(0, perception=snapshot(1, 0, member), heading_rad=heading, cumulative_distance_m=0)

    assert "black_core,accepted" in flow.approach_seed_diagnostic(0)
    assert flow._near_field_segment_clear(heading, 0.2, grasping=True) is True
    assert flow._near_field_segment_clear(0, 0.2, grasping=True) is True
    assert flow._near_field_segment_clear(0, 0.3, grasping=True) is False
