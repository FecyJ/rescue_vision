from __future__ import annotations

from dataclasses import replace
import math

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import MatchState
from rescue_vision.app.side_grasp import SideGraspScene, axis_side_grasp_route, bearing, distance
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.perception import TargetClass
from test_gripper_width_sequence import motion_sample
from test_match import field_to_ground, observation, snapshot
from test_match_near_field import _preparation, _sequence
from test_near_field_grasp import selector, target


@pytest.fixture
def grasp_scene():
    runtime = load_runtime_config("configs/runtime.match.yaml")
    return SideGraspScene(runtime.world.static_map, (-1500, 1500, -1500, 1500),
                          None, 100, 20, (), 170)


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


def side_grasp_plant(poll_ms, frame_ms, delay_ms, *, scenario="green"):
    runtime = load_runtime_config("configs/runtime.match.yaml")
    category = TargetClass.GREEN_SUPPLY
    start, goal = FieldPoint(0, 780), FieldPoint(460, 1300)
    if scenario == "direct":
        start = FieldPoint(630, 940)
    elif scenario == "far_clear":
        start, goal = FieldPoint(600, 500), FieldPoint(480, 1210)
    elif scenario == "far_projection":
        start, goal = FieldPoint(1.8, 2.9), FieldPoint(-401, 1633)
    elif scenario == "orange":
        # Frame 5652 in the 02:49 match, projected with the nearby logged pose.
        start, goal = FieldPoint(1.55, -7.18), FieldPoint(-362, 1412)
        category = TargetClass.ORANGE_INJURED
    flow = _sequence(transports=1, config=replace(runtime.match, side_grasp_clearance_mm=100),
                     max_observation_age_ms=runtime.processing.max_observation_age_ms)
    engine = selector(target_final_x_mm=162, single_green_target_final_x_scale=.65,
                      orange_target_final_x_mm=runtime.near_field_grasp.orange_target_final_x_mm)
    if scenario == "orange":
        engine.target_geometry = runtime.perception.target_ground_geometry
    flow.configure_side_grasp(engine)
    flow._fallback_field_position = start
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER
    flash = {"danger": None, "drop_target": False, "target": goal}

    def perception(frame, stamp, pose):
        observations = []
        if not flash["drop_target"] or frame % 3 == 0:
            observations.append(observation(frame, stamp, field_to_ground(pose, flash["target"]), target_class=category))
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
    flow = _sequence(transports=1, config=runtime.match)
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
    plant, _, _, _ = side_grasp_plant(10, 400, 600)
    plant.until(lambda item: "commit:waypoint=" in item.reason, seconds=3)
    plant.perception = None
    plant.pending.clear()
    decision = plant.until(lambda item: "side_grasp_aborted" in item.reason, seconds=15)
    assert "handoff_geometry_unavailable" in decision.reason
    assert decision.linear_velocity_m_s == 0
    assert any(item.linear_velocity_m_s > 0 and "side_grasp_y_drive" in item.reason
               for item in plant.records)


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
