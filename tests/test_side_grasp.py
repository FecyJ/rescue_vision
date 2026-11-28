from __future__ import annotations

from dataclasses import replace
import math

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.breakup_planner import ObservedSafeZone
from rescue_vision.app.gripper_width_sequence import GraspPreparationSession
from rescue_vision.app.match import MatchState
from rescue_vision.app.near_field_grasp import GraspTargetTracker
from rescue_vision.app.safe_zone_geometry import SafeZoneEntrance
from rescue_vision.app.side_grasp import SideGraspScene, advance, axis_side_grasp_route, bearing, distance
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import TargetClass
from rescue_vision.tracking import TrackingConfig
from rescue_vision.world.static_map import TeamColor
from test_gripper_width_sequence import motion_sample
from test_match import field_to_ground, observation, snapshot
from test_match_near_field import _preparation, _sequence
from test_near_field_grasp import selector, target


@pytest.fixture
def grasp_scene():
    runtime = load_runtime_config("configs/runtime.match.yaml")
    return SideGraspScene(runtime.world.static_map, (-1500, 1500, -1500, 1500),
                          None, 100, 20, (), 170, safe_zone_margin_mm=0.0)


@pytest.mark.parametrize("side", (-1, 1))
@pytest.mark.parametrize("team", (-1, 1))
def test_fixed_route_first_x_then_y_on_both_sides_of_both_zones(grasp_scene, side, team):
    start = FieldPoint(0, team*700)
    goal = FieldPoint(side*365, team*1300)
    route = axis_side_grasp_route(grasp_scene, start, goal, 410)
    assert route.waypoint == FieldPoint(side*365, team*700)
    assert route.handoff == FieldPoint(side*365, team*890)
    assert grasp_scene.travel_blocker(start, route.waypoint) is None
    assert grasp_scene.travel_blocker(route.waypoint, route.handoff) is None
    assert grasp_scene.travel_blocker(route.handoff, FieldPoint(side*365, team*1230)) is None


@pytest.mark.parametrize("team,entrance_y", [(1, 1140), (-1, 1120)])
def test_front_strip_excludes_only_the_entrance_width_and_configured_depth(grasp_scene, team, entrance_y):
    front_y = team*(entrance_y-70)
    assert grasp_scene.target_in_front_of_safe_zone(FieldPoint(0, front_y), 70)
    assert grasp_scene.target_in_front_of_safe_zone(FieldPoint(330, front_y), 70)
    assert not grasp_scene.target_in_front_of_safe_zone(FieldPoint(-331, front_y), 70)
    assert not grasp_scene.target_in_front_of_safe_zone(FieldPoint(331, front_y), 70)
    assert not grasp_scene.target_in_front_of_safe_zone(FieldPoint(0, front_y-team), 70)
    assert not grasp_scene.target_in_front_of_safe_zone(FieldPoint(0, team*(entrance_y+1)), 70)


def test_visible_safe_zone_front_strip_uses_entrance_geometry(grasp_scene):
    zone = ObservedSafeZone(
        FieldPose2D(FieldPoint(50, 650), 0.0),
        TeamColor.RED,
        entrance=SafeZoneEntrance(GroundPoint(-300, 550), 1.0, 0.0, 660, 330, 300),
    )
    scene = replace(grasp_scene, observed_zone=zone)
    assert not grasp_scene.target_in_front_of_safe_zone(FieldPoint(380, 1190), 70)
    assert scene.target_in_front_of_safe_zone(FieldPoint(380, 1190), 70)
    assert not scene.target_in_front_of_safe_zone(FieldPoint(420, 1190), 70)
    assert not scene.target_in_front_of_safe_zone(FieldPoint(-270, 1190), 70)
    assert not scene.target_in_front_of_safe_zone(FieldPoint(250, 1100), 70)
    assert scene.target_in_front_of_safe_zone(FieldPoint(0, -1100), 70)


def test_raw_safe_zone_and_field_border_remain_checked(grasp_scene):
    assert grasp_scene.travel_blocker(FieldPoint(450, 1230), FieldPoint(300, 1230)) == "safe_zone"
    assert grasp_scene.travel_blocker(FieldPoint(450, 1100), FieldPoint(450, 1410)) == "field_boundary"
    assert grasp_scene.travel_blocker(FieldPoint(450, 1250), FieldPoint(340, 1250)) is None


def test_far_projection_can_approach_without_a_feasible_predicted_grasp_endpoint(grasp_scene):
    start = FieldPoint(1.8, 2.9)
    # Frame 6620 in the 03:23 match, projected with the nearby logged pose.
    route = axis_side_grasp_route(grasp_scene, start, FieldPoint(-401, 1633), 410)
    assert route.waypoint == FieldPoint(-401, start.y)
    assert route.handoff == FieldPoint(-401, 1223)
    assert grasp_scene.travel_blocker(start, route.waypoint) is None
    assert grasp_scene.travel_blocker(route.waypoint, route.handoff) is None
    assert grasp_scene.travel_blocker(route.handoff, FieldPoint(-401, 1527)) == "field_boundary"


def test_projection_past_the_field_is_clamped_to_a_bounded_observation_point(grasp_scene):
    route = axis_side_grasp_route(grasp_scene, FieldPoint(750, 750), FieldPoint(1700, 1990), 410)
    assert route.waypoint == FieldPoint(1400, 750)
    assert route.handoff == FieldPoint(1400, 1400)


def side_grasp_plant(poll_ms, frame_ms, delay_ms, *, scenario="green", front_x=0):
    runtime = load_runtime_config("configs/runtime.match.yaml")
    category = TargetClass.GREEN_SUPPLY
    start, goal = FieldPoint(0, 780), FieldPoint(460, 1300)
    if scenario == "direct":
        start = FieldPoint(630, 940)
    elif scenario == "far_clear":
        start, goal = FieldPoint(600, 500), FieldPoint(480, 1210)
    elif scenario == "front":
        start, goal = FieldPoint(front_x, 750), FieldPoint(front_x, 1090)
    elif scenario == "outside_edge":
        start, goal = FieldPoint(-600, 800), FieldPoint(650, 1450)
    elif scenario == "near_x_contact":
        start, goal = FieldPoint(900, 1340), FieldPoint(1240, 1450)
    elif scenario == "blocked_x":
        start, goal = FieldPoint(-600, 1260), FieldPoint(650, 1280)
    elif scenario == "orange_0357":
        # Reconstructed lane from the logged landing at (548, 1041) mm.
        # The later projected orange from saved frame 992 is (603, 1544) mm.
        start, goal = FieldPoint(34, 250), FieldPoint(548, 1451)
        category = TargetClass.ORANGE_INJURED
    elif scenario == "green_1243":
        # Logged near-field rejection pose and K0 from adjacent saved frame 1010.
        start, goal = FieldPoint(-474.5, 1164.9), FieldPoint(-695.9, 1514.7)
    elif scenario == "far_projection":
        start, goal = FieldPoint(1.8, 2.9), FieldPoint(-401, 1633)
    elif scenario == "orange":
        # Frame 5652 in the 02:49 match, projected with the nearby logged pose.
        start, goal = FieldPoint(1.55, -7.18), FieldPoint(-362, 1412)
        category = TargetClass.ORANGE_INJURED
    clearance = 50 if scenario in {"outside_edge", "near_x_contact", "orange_0357", "green_1243"} else 100
    flow = _sequence(transports=1, config=replace(
        runtime.match, side_grasp_clearance_mm=clearance,
        grasp_field_clearance_mm=0.0 if scenario == "front" else 210.0,
        grasp_safe_zone_margin_mm=167.5 if scenario == "front" else 0.0,
        edge_grasp_margin_y_mm=70.0,
    ), max_observation_age_ms=runtime.processing.max_observation_age_ms)
    engine = selector(target_final_x_mm=162, single_green_target_final_x_scale=.65,
                      orange_target_final_x_mm=runtime.near_field_grasp.orange_target_final_x_mm)
    # The recorded orange approaches used the 80 × 40 mm first-stage footprint
    # provided by selector(), including the narrow gap beside the safe zone.
    flow.configure_side_grasp(engine)
    flow._fallback_field_position = start
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER
    flash = {"danger": None, "drop_target": False, "target": goal, "second": None}

    def perception(frame, stamp, pose):
        observations = []
        if not flash["drop_target"] or frame % 3 == 0:
            observations.append(observation(frame, stamp, field_to_ground(pose, flash["target"]), target_class=category))
        if flash["second"] is not None:
            observations.append(observation(frame, stamp, field_to_ground(pose, flash["second"]), box_x=82))
        if frame % 2 == 0:
            observations.append(observation(frame, stamp, field_to_ground(pose, FieldPoint(-780, 510)),
                                            target_class=TargetClass.BLUE_DANGER, box_x=36))
        if flash["danger"] is not None:
            observations.append(observation(frame, stamp, field_to_ground(pose, flash["danger"]),
                                            target_class=TargetClass.BLUE_DANGER, box_x=61))
        return snapshot(frame, stamp, *observations)

    plant = MotionPlant(flow, heading=bearing(start, goal), dt=poll_ms/1000, perception=perception,
                        frame_interval_s=frame_ms/1000, latency_s=delay_ms/1000)
    return plant, flash, category, engine


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms,scenario", [
    (5, 250, 300, "green"), (10, 400, 600, "green"),
    (10, 400, 600, "orange"), (10, 400, 600, "far_projection"),
])
def test_axis_approach_advances_and_hands_off_for_normal_pickup(poll_ms, frame_ms, delay_ms, scenario):
    plant, flash, category, engine = side_grasp_plant(poll_ms, frame_ms, delay_ms, scenario=scenario)
    flow = plant.sequence
    plant.until(lambda decision: "approach_selected" in decision.reason, seconds=3)
    # Measured stop and route commitment remain independent of new images.
    before, perception = plant.latest, plant.perception
    plant.perception = None
    plant.pending.clear()
    committed = plant.until(lambda decision: "commit:waypoint=" in decision.reason, seconds=2)
    assert "x_turn" in committed.reason
    assert plant.latest is before
    first = flow.grasp_task.side_grasp.route
    plant.perception = perception
    plant.next_capture_ns = plant.time_ns+plant.interval_ns
    flash["drop_target"] = True

    if scenario == "far_projection":
        plant.until(lambda item: "side_grasp_x_drive" in item.reason and item.linear_velocity_m_s > 0, seconds=4)
        flash["target"] = FieldPoint(-401, 1350)

    handoff = plant.until(lambda decision: "handoff_same_target" in decision.reason, seconds=15)
    assert handoff.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert all(item.linear_velocity_m_s >= 0 for item in plant.records)
    for axis in ("x", "y"):
        assert any(item.linear_velocity_m_s > 0 and f"side_grasp_{axis}_drive" in item.reason
                   for item in plant.records)
    assert sum("approach_selected" in item.reason for item in plant.records) == 1
    assert flow.grasp_task.side_grasp.route is first
    assert flow.near_field_handoff_prior.target_class is category
    if scenario == "far_projection":
        assert distance(flow.estimated_field_position, flash["target"]) > 190
        assert flow.estimated_field_position.y < first.handoff.y

    flash["drop_target"] = False
    plant.until(lambda _: (plant.latest is not None
                            and any(item.target_class is category for item in plant.latest.observations)
                            and flow.grasp_scene_capture_valid(plant.latest, plant.time_ns)), seconds=2)
    capture = plant.latest
    relative = next(item.ground_point for item in capture.observations if item.target_class is category)
    member = replace(target(frame=capture.frame_sequence, timestamp=capture.capture_timestamp_ns,
                            x=relative.x, y=relative.y, width=40,
                            depth=80 if category is TargetClass.ORANGE_INJURED else 40,
                            cls=category), handoff_matched=True)
    plan = engine.select((member,), align=False).plan
    assert plan is not None
    assert flow.near_field_plan_path_clear(plan, plant.heading) is True
    now = plant.time_ns+poll_ms*1_000_000
    flow.observe_grasp_motion(motion_sample(now, count=round(plant.distance*10000)))
    grab = flow.step(
        now, perception=capture, heading_rad=plant.heading, cumulative_distance_m=plant.distance,
        left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0,
        near_field_path_clear=False,
        near_field_preparation=replace(
            _preparation(plan, session_id=flow.near_field_session_id,
                         timestamp_ns=capture.capture_timestamp_ns),
            prepared_timestamp_ns=now, result_timestamp_ns=capture.result_timestamp_ns,
        ),
    )
    assert flow.near_field_active_plan is not None, grab.reason
    plant.time_ns = now
    plant.decision = grab
    push = plant.until(lambda item: item.linear_velocity_m_s > 0 or
                       item.state is not MatchState.TRANSPORT_NEAR_FIELD_GRASP, seconds=3)
    assert push.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, push.reason
    assert push.linear_velocity_m_s > 0
    closed = plant.until(lambda _: flow.carried_target_classes == (category,), seconds=7)
    assert closed.gripper_angles_deg == (90, 90)


def test_dynamic_danger_aborts_and_same_area_cannot_repeat_the_route():
    plant, flash, _, _ = side_grasp_plant(10, 250, 300)
    plant.until(lambda decision: "commit:waypoint=" in decision.reason, seconds=3)
    flow = plant.sequence
    flash["danger"] = flow.grasp_task.side_grasp.route.waypoint
    aborted = plant.until(lambda decision: "side_grasp_aborted" in decision.reason, seconds=3)
    assert "danger_sweep" in aborted.reason
    assert aborted.linear_velocity_m_s == 0
    flash["danger"] = None
    for _ in range(100):
        plant.tick()
    assert sum("approach_selected" in item.reason for item in plant.records) == 1


def test_ordinary_edge_grasp_hands_off_without_an_axis_approach():
    plant, _, _, _ = side_grasp_plant(10, 250, 300, scenario="direct")
    plant.until(lambda decision: decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, seconds=3)
    assert all(item.state is not MatchState.TRANSPORT_SIDE_GRASP for item in plant.records)


def test_committed_route_is_aborted_when_drive_feedback_is_lost():
    plant, _, _, _ = side_grasp_plant(10, 250, 300)
    plant.until(lambda decision: "commit:waypoint=" in decision.reason, seconds=3)
    decision = plant.sequence.interrupt_side_grasp_for_motion_loss(plant.time_ns+1)
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.linear_velocity_m_s == 0.0
    assert "critical_motion_feedback_unavailable" in decision.reason


@pytest.mark.parametrize("cargo", (False, True))
def test_actual_near_field_stroke_rejection_routes_the_appropriate_task(cargo):
    runtime = load_runtime_config("configs/runtime.match.yaml")
    flow = _sequence(transports=1, config=replace(
        runtime.match, grasp_field_clearance_mm=240.0, grasp_safe_zone_margin_mm=0.0))
    engine = selector(target_final_x_mm=162, single_green_target_final_x_scale=.65)
    engine.target_geometry = runtime.perception.target_ground_geometry
    flow.configure_side_grasp(engine)
    flow._fallback_field_position = FieldPoint(400, 1250)
    goal = FieldPoint(565, 1300)
    heading = bearing(flow.estimated_field_position, goal)
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER

    def perception(frame, stamp, pose):
        return snapshot(frame, stamp, observation(frame, stamp, field_to_ground(pose, goal)))

    plant = MotionPlant(flow, heading=heading, perception=perception, latency_s=.3, frame_interval_s=.25)
    plant.until(lambda item: item.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, seconds=2)
    plant.until(lambda _: flow.grasp_scene_capture_valid(plant.latest, plant.time_ns), seconds=2)
    capture = plant.latest
    relative = capture.observations[0].ground_point
    member = replace(target(frame=capture.frame_sequence, timestamp=capture.capture_timestamp_ns,
                            x=relative.x, y=relative.y, width=40, depth=40), handoff_matched=True)
    plan = engine.select((member,), align=False).plan
    assert plan is not None
    assert flow._near_field_path_clear(plan, plant.heading) is False
    if cargo:
        flow._greedy_active = True
        flow._greedy_started_ns = plant.time_ns
        flow._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    now = plant.time_ns+10_000_000
    flow.observe_grasp_motion(motion_sample(now))
    result = flow.step(
        now, perception=capture, heading_rad=plant.heading, cumulative_distance_m=plant.distance,
        left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0, near_field_path_clear=False,
        near_field_preparation=replace(
            _preparation(plan, session_id=flow.near_field_session_id,
                         timestamp_ns=capture.capture_timestamp_ns),
            prepared_timestamp_ns=now, result_timestamp_ns=capture.result_timestamp_ns,
        ),
    )
    if cargo:
        assert result.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
        assert flow.grasp_task is None
    else:
        assert result.state is MatchState.TRANSPORT_SIDE_GRASP
        assert "approach_selected:trigger=field_boundary" in result.reason


def test_axis_approach_cannot_start_while_vehicle_is_still_moving():
    plant, _, _, _ = side_grasp_plant(10, 400, 600)
    plant.until(lambda decision: "approach_selected" in decision.reason, seconds=3)
    for _ in range(30):
        plant.linear = 0.16
        decision = plant.tick()
        assert "commit:waypoint=" not in decision.reason
        assert decision.linear_velocity_m_s == 0.0
    committed = plant.until(lambda decision: "commit:waypoint=" in decision.reason, seconds=2)
    route = plant.sequence.grasp_task.side_grasp.route
    assert committed.linear_velocity_m_s == 0.0
    assert route.waypoint.y == pytest.approx(plant.sequence.estimated_field_position.y)


def test_missing_target_at_handoff_exits_after_the_observation_window():
    plant, flash, _, _ = side_grasp_plant(10, 400, 600)
    plant.until(lambda item: "commit:waypoint=" in item.reason, seconds=3)
    perception = plant.perception
    plant.perception = None
    plant.pending.clear()
    decision = plant.until(lambda item: "side_grasp_aborted" in item.reason, seconds=15)
    assert "handoff_geometry_unavailable" in decision.reason
    assert decision.linear_velocity_m_s == 0
    assert any(item.linear_velocity_m_s > 0 and "side_grasp_y_drive" in item.reason
               for item in plant.records)
    plant.perception = perception
    plant.next_capture_ns = plant.time_ns
    plant.until(lambda _: "side_grasp_geometry_unchanged" in plant.sequence.approach_seed_diagnostic(
        plant.time_ns), seconds=2)
    flash["second"] = FieldPoint(740, 990)
    plant.until(lambda item: item.state in {MatchState.TRANSPORT_ALIGN_GREEN,
        MatchState.TRANSPORT_NEAR_FIELD_GRASP, MatchState.TRANSPORT_APPROACH_GREEN}, seconds=4)
    assert sum("approach_selected" in item.reason for item in plant.records) == 1


def test_far_edge_target_keeps_straight_approach_when_direct_path_is_clear():
    plant, _, _, _ = side_grasp_plant(10, 250, 300, scenario="far_clear")
    plant.until(lambda item: item.linear_velocity_m_s > 0
                and item.state is MatchState.TRANSPORT_APPROACH_GREEN, seconds=6)
    assert all(item.state is not MatchState.TRANSPORT_SIDE_GRASP for item in plant.records)


def test_far_edge_approach_checks_y_only_when_it_is_the_active_leg():
    plant, flash, _, _ = side_grasp_plant(10, 250, 300)
    flash["danger"] = FieldPoint(460, 1030)
    plant.until(lambda item: "approach_selected" in item.reason, seconds=3)
    plant.until(lambda item: "side_grasp_x_drive" in item.reason and item.linear_velocity_m_s > 0, seconds=4)
    aborted = plant.until(lambda item: "side_grasp_aborted" in item.reason, seconds=8)
    assert "y_drive:danger_sweep" in aborted.reason
    assert aborted.linear_velocity_m_s == 0.0


def submit_side_plan(plant, engine, *, opening_obstacle=False, include_group=False):
    flow = plant.sequence
    plant.until(lambda _: plant.latest is not None
                and flow.grasp_scene_capture_valid(plant.latest, plant.time_ns)
                and any(item.target_class is flow.grasp_task.entry_class for item in plant.latest.observations),
                seconds=2)
    capture = plant.latest
    members = []
    for item in capture.observations:
        if item.target_class is not flow.grasp_task.entry_class:
            continue
        point = item.ground_point
        members.append(replace(
            target(i=len(members)+1, frame=capture.frame_sequence, timestamp=capture.capture_timestamp_ns,
                   x=point.x, y=point.y, cls=item.target_class,
                   depth=80 if item.target_class is TargetClass.ORANGE_INJURED else 40),
            handoff_matched=not members))
        if not include_group:
            break
    if opening_obstacle:
        # To the side of the forward corridor but close to the left jaw as
        # it rotates out from closed. A short reverse moves the jaw away.
        members.append(target(i=len(members)+1, frame=capture.frame_sequence,
                              timestamp=capture.capture_timestamp_ns,
                              x=100, y=65, cls=TargetClass.BLUE_DANGER))
    session = GraspPreparationSession(
        GraspTargetTracker(TrackingConfig(1, 45.0, 0.1, 500.0, 1.0, 0.1).build_tracker(),
            engine.projector, engine.config),
        engine,
    )
    planner_capture = replace(capture, observations=tuple(member.observation for member in members))
    prepared = session.update(planner_capture, locked_ids=None, policy=flow.near_field_policy,
        session_id=flow.near_field_session_id, handoff_prior=flow.near_field_handoff_prior, require_handoff=True)
    assert prepared.ready and prepared.confirmation_progress == (1, 1), prepared.selection.rejections
    now = plant.time_ns+round(plant.dt*1e9)
    flow.observe_grasp_motion(motion_sample(now, count=round(plant.distance*10000)))
    decision = flow.step(
        now, perception=capture, heading_rad=plant.heading, cumulative_distance_m=plant.distance,
        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0,
        near_field_preparation=replace(prepared, prepared_timestamp_ns=now), near_field_path_clear=False,
    )
    plant.time_ns = now
    plant.decision = decision
    return decision, prepared


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
def test_dogleg_extends_y_for_in_field_range_error_and_closes(poll_ms, frame_ms, delay_ms):
    plant, flash, _, engine = side_grasp_plant(poll_ms, frame_ms, delay_ms)
    plant.until(lambda d: "side_grasp_x_drive" in d.reason and d.linear_velocity_m_s > 0, seconds=5)
    flash["target"] = FieldPoint(460, 1450)
    plant.until(lambda d: "extend_y_to_near_range" in d.reason, seconds=13)
    plant.until(lambda d: "handoff_same_target" in d.reason, seconds=4)
    decision, _ = submit_side_plan(plant, engine)
    assert decision.linear_velocity_m_s > 0, decision.reason
    # The asynchronous result above was consumed with the same last capture.
    # Once opening is committed no further camera result drives the stroke.
    plant.perception = None
    plant.pending.clear()
    closed = plant.until(lambda _: plant.sequence.carried_target_count > 0, seconds=7)
    assert closed.gripper_angles_deg == (90, 90)


def test_dogleg_off_zone_edge_uses_exact_track_in_group_and_closes():
    plant, flash, _, engine = side_grasp_plant(10, 250, 300, scenario="outside_edge")
    flash["second"] = FieldPoint(695, 1450)
    plant.until(lambda d: "handoff_same_target" in d.reason, seconds=17)
    assert plant.sequence.grasp_task.outside_zone_handoff is None
    decision, prepared = submit_side_plan(plant, engine, include_group=True)
    assert decision.linear_velocity_m_s > 0, decision.reason
    assert len(prepared.selection.plan.members) == 2
    closed = plant.until(lambda _: plant.sequence.carried_target_count > 0, seconds=7)
    assert closed.gripper_angles_deg == (90, 90)


def test_dogleg_rejects_x_through_zone_before_turn_and_keeps_searching():
    plant, flash, _, _ = side_grasp_plant(10, 250, 300, scenario="blocked_x")
    aborted = plant.until(lambda d: "side_grasp_aborted:stop:route:safe_zone" in d.reason, seconds=2)
    assert aborted.soft_brake
    assert not any(d.angular_velocity_rad_s or d.linear_velocity_m_s for d in plant.records
                   if d.state is MatchState.TRANSPORT_SIDE_GRASP)
    flash["second"] = FieldPoint(-150, 720)
    selected = plant.until(lambda d: d.state in {MatchState.TRANSPORT_ALIGN_GREEN,
                                                MatchState.TRANSPORT_APPROACH_GREEN}, seconds=7)
    assert selected.selected_track_id is not None
    plant.until(lambda d: d.state is MatchState.TRANSPORT_APPROACH_GREEN
                and d.linear_velocity_m_s > 0, seconds=5)
    assert sum("approach_selected" in d.reason for d in plant.records) == 1


def test_long_x_leg_steers_through_heading_disturbance():
    plant, _, _, engine = side_grasp_plant(5, 250, 300, scenario="outside_edge")
    plant.until(lambda d: "side_grasp_x_drive" in d.reason and d.linear_velocity_m_s > 0, seconds=5)
    plant.heading += 0.035  # >20 mm predicted drift on this 1.25 m leg.
    plant.until(lambda d: "handoff_same_target" in d.reason, seconds=14)
    decision, _ = submit_side_plan(plant, engine)
    assert decision.linear_velocity_m_s > 0, decision.reason
    closed = plant.until(lambda _: plant.sequence.carried_target_count == 1, seconds=7)
    assert closed.gripper_angles_deg == (90, 90)


def test_dogleg_handoff_ignores_old_plan_with_invalid_motion_evidence():
    plant, _, category, engine = side_grasp_plant(10, 400, 600)
    plant.until(lambda d: "handoff_same_target" in d.reason, seconds=14)
    old = plant.latest
    item = next(obs for obs in old.observations if obs.target_class is category)
    point = item.ground_point
    plan = engine.select((replace(target(frame=old.frame_sequence, timestamp=old.capture_timestamp_ns,
                                         x=min(point.x, 400), y=point.y), handoff_matched=True),),
                         align=False).plan
    assert plan is not None
    flow = plant.sequence
    now = plant.time_ns+10_000_000
    flow.observe_grasp_motion(motion_sample(now, flags=SensorFlags.LEFT_ENCODER_VALID))
    result = flow.step(now, perception=old, heading_rad=plant.heading, cumulative_distance_m=plant.distance,
                       left_speed_feedback_m_s=0, right_speed_feedback_m_s=0,
                       near_field_preparation=_preparation(plan, session_id=flow.near_field_session_id,
                                                           timestamp_ns=old.capture_timestamp_ns))
    assert result.linear_velocity_m_s == 0 and flow.near_field_active_plan is None


def test_close_block_gets_clearance_before_x_and_closes():
    plant, _, _, engine = side_grasp_plant(10, 250, 300, scenario="near_x_contact")
    plant.heading += 0.35
    plant.distance = 1.0
    retreat = plant.until(lambda d: "side_grasp_pre_x_backoff" in d.reason
                          and d.linear_velocity_m_s < 0, seconds=3)
    sideways = plant.until(lambda d: "side_grasp_x_drive" in d.reason
                            and d.linear_velocity_m_s > 0, seconds=9)
    assert sideways.timestamp_ns > retreat.timestamp_ns
    assert plant.sequence.estimated_field_position.y < 1260
    plant.until(lambda d: "handoff_same_target" in d.reason, seconds=8)
    decision, _ = submit_side_plan(plant, engine)
    assert decision.linear_velocity_m_s > 0, decision.reason
    closed = plant.until(lambda _: plant.sequence.carried_target_count == 1, seconds=6)
    assert closed.gripper_angles_deg == (90, 90)


def test_dogleg_backs_away_from_blue_in_opening_sweep_then_closes():
    plant, flash, _, engine = side_grasp_plant(10, 250, 300)
    plant.until(lambda d: "handoff_same_target" in d.reason, seconds=14)
    position = plant.sequence.estimated_field_position
    flash["danger"] = advance(advance(position, plant.heading, 100), plant.heading+math.pi/2, 65)
    plant.until(lambda _: len(plant.latest.observations) >= 2
                and any(item.target_class is TargetClass.BLUE_DANGER
                        and 60 < item.ground_point.x < 130 for item in plant.latest.observations), seconds=2)
    decision, _ = submit_side_plan(plant, engine, opening_obstacle=True)
    assert "retreat_before_open" in decision.reason
    moved = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=2)
    assert moved.gripper_angles_deg == (90, 90)
    # The adjacent block has moved clear before the new stationary observation.
    flash["danger"] = FieldPoint(-780, 510)
    plant.until(lambda d: "opening_retreat_settled_reobserve" in d.reason, seconds=4)
    decision, _ = submit_side_plan(plant, engine)
    assert decision.linear_velocity_m_s > 0, decision.reason
    closed = plant.until(lambda _: plant.sequence.carried_target_count == 1, seconds=7)
    assert closed.gripper_angles_deg == (90, 90)


@pytest.mark.parametrize("trim_limit_mm", [0.0, 20.0])
def test_0357_orange_reconstruction_respects_field_trim_limit(trim_limit_mm):
    plant, flash, _, engine = side_grasp_plant(10, 400, 600, scenario="orange_0357")
    plant.sequence.config = replace(plant.sequence.config, side_grasp_max_field_trim_mm=trim_limit_mm)
    plant.until(lambda d: "side_grasp_x_drive" in d.reason and d.linear_velocity_m_s > 0, seconds=6)
    flash["target"] = FieldPoint(603, 1544)
    plant.until(lambda d: "extend_y_to_near_range" in d.reason, seconds=14)
    plant.until(lambda d: "handoff_same_target" in d.reason, seconds=4)
    decision, prepared = submit_side_plan(plant, engine)
    if trim_limit_mm == 0.0:
        assert "side_grasp_aborted:handoff:field_boundary" in decision.reason
        assert decision.linear_velocity_m_s == 0.0
        return
    assert decision.linear_velocity_m_s > 0, decision.reason
    assert "side_grasp_field_trim_mm=" in decision.reason
    assert plant.sequence.near_field_active_plan.forward_distance_mm < prepared.selection.plan.forward_distance_mm
    closed = plant.until(lambda _: plant.sequence.carried_target_classes == (TargetClass.ORANGE_INJURED,),
                         seconds=7)
    assert closed.gripper_angles_deg == (90, 90)


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms,front_x", [
    (5, 250, 300, 0),
    (10, 400, 600, 0),
    (10, 400, 600, -380),
    (5, 250, 300, 380),
])
def test_blocked_grasp_in_front_of_safe_zone_routes_by_entrance_width(poll_ms, frame_ms, delay_ms, front_x):
    plant, _, _, engine = side_grasp_plant(poll_ms, frame_ms, delay_ms, scenario="front", front_x=front_x)
    flow = plant.sequence
    # Keep the pre-aligned target in the jaw envelope while awaiting the first frame.
    flow.config = replace(flow.config, cluster_search_angular_velocity_rad_s=-0.2,
                          cluster_search_empty_angular_velocity_rad_s=-0.2)
    plant.until(lambda d: d.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, seconds=3)
    plant.until(lambda _: flow.grasp_scene_capture_valid(plant.latest, plant.time_ns), seconds=2)
    capture = plant.latest
    point = capture.observations[0].ground_point
    member = replace(target(frame=capture.frame_sequence, timestamp=capture.capture_timestamp_ns,
                            x=point.x, y=point.y), handoff_matched=True)
    direct = engine.select((member,), align=False).plan
    assert direct is not None and flow.near_field_plan_path_clear(direct, plant.heading) is False
    now = plant.time_ns+poll_ms*1_000_000
    flow.observe_grasp_motion(motion_sample(now))
    decision = flow.step(
        now, perception=capture, heading_rad=plant.heading, cumulative_distance_m=plant.distance,
        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0, near_field_path_clear=False,
        near_field_preparation=replace(
            _preparation(direct, session_id=flow.near_field_session_id, timestamp_ns=capture.capture_timestamp_ns),
            prepared_timestamp_ns=now, result_timestamp_ns=capture.result_timestamp_ns),
    )
    assert decision.linear_velocity_m_s == 0.0
    plant.time_ns, plant.decision = now, decision
    if front_x == 0:
        assert decision.reason == "rotation_budget_relocate_center_start"
        assert decision.state is MatchState.RELOCATE_FORWARD
        plant.until(lambda d: d.linear_velocity_m_s > 0.0, seconds=5)
        assert all(d.state is not MatchState.TRANSPORT_SIDE_GRASP for d in plant.records)
    else:
        assert "approach_selected:trigger=safe_zone" in decision.reason
        assert decision.state is MatchState.TRANSPORT_SIDE_GRASP
        plant.until(lambda d: "handoff_same_target" in d.reason, seconds=4)


def test_1243_wall_reconstruction_direct_stroke_rejection_reaches_closure_via_dogleg():
    plant, _, _, engine = side_grasp_plant(10, 250, 300, scenario="green_1243")
    plant.until(lambda d: d.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, seconds=3)
    flow = plant.sequence
    plant.until(lambda _: flow.grasp_scene_capture_valid(plant.latest, plant.time_ns), seconds=2)
    capture = plant.latest
    point = capture.observations[0].ground_point
    member = replace(target(frame=capture.frame_sequence, timestamp=capture.capture_timestamp_ns,
                            x=point.x, y=point.y), handoff_matched=True)
    direct = engine.select((member,), align=False).plan
    assert direct is not None and flow.near_field_plan_path_clear(direct, plant.heading) is False
    now = plant.time_ns+10_000_000
    flow.observe_grasp_motion(motion_sample(now))
    decision = flow.step(
        now, perception=capture, heading_rad=plant.heading, cumulative_distance_m=plant.distance,
        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0, near_field_path_clear=False,
        near_field_preparation=replace(
            _preparation(direct, session_id=flow.near_field_session_id, timestamp_ns=capture.capture_timestamp_ns),
            prepared_timestamp_ns=now, result_timestamp_ns=capture.result_timestamp_ns),
    )
    assert "approach_selected:trigger=field_boundary" in decision.reason
    plant.time_ns, plant.decision = now, decision
    plant.until(lambda d: "side_grasp_x_drive" in d.reason and d.linear_velocity_m_s > 0, seconds=6)
    plant.until(lambda d: "handoff_same_target" in d.reason, seconds=6)
    decision, _ = submit_side_plan(plant, engine)
    assert decision.linear_velocity_m_s > 0, decision.reason
    closed = plant.until(lambda _: flow.carried_target_classes == (TargetClass.GREEN_SUPPLY,), seconds=7)
    assert closed.gripper_angles_deg == (90, 90)


def test_dogleg_brakes_for_blue_entering_after_opening():
    plant, flash, _, engine = side_grasp_plant(10, 250, 300)
    plant.until(lambda d: "handoff_same_target" in d.reason, seconds=14)
    decision, _ = submit_side_plan(plant, engine)
    assert decision.linear_velocity_m_s > 0, decision.reason
    flash["danger"] = advance(plant.sequence.estimated_field_position, plant.heading, 240)
    blocked = plant.until(lambda d: "side_grasp_aborted" in d.reason, seconds=2)
    assert "danger_sweep" in blocked.reason
    assert blocked.soft_brake and blocked.linear_velocity_m_s == 0
    assert not plant.sequence.carried_target_classes
