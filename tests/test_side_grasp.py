from __future__ import annotations

from concurrent.futures import Future
from dataclasses import replace
import math
from pathlib import Path

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import MatchState
from rescue_vision.perception import TargetClass
from rescue_vision.app.breakup_planner import check_static_path
from rescue_vision.app.side_grasp import (
    SideGraspScene, advance, bearing, distance, plan_side_grasp, terminal_stroke_mm,
)
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D
from test_gripper_width_sequence import motion_sample
from test_match import field_to_ground, observation, snapshot
from test_match_near_field import _preparation, _sequence
from test_near_field_grasp import selector, target


@pytest.fixture
def grasp_scene():
    runtime = load_runtime_config("configs/runtime.match.yaml")
    return SideGraspScene(runtime.world.static_map, (-1500, 1500, -1500, 1500),
                          None, 170, 20, .03, (), 170)


@pytest.mark.parametrize("side", (-1, 1))
@pytest.mark.parametrize("team", (-1, 1))
def test_short_waypoint_for_both_sides_of_both_zones(grasp_scene, side, team):
    start = FieldPoint(side*410, team*1200)
    goal = FieldPoint(side*590, team*1280)
    heading = bearing(start, goal)
    # The configured clearance overlaps the old approach pose. The robot
    # can leave that margin moving outward and reach the same target.
    assert grasp_scene.travel_blocker(start, goal) == "safe_zone"
    result = plan_side_grasp(
        grasp_scene, FieldPose2D(start, heading), goal, 304,
        handoff_range_mm=410, budget_s=3,
    )
    assert result.reason == "ready"
    route = result.route
    assert route is not None
    assert route.distance_mm < 200
    assert distance(start, route.waypoint) > grasp_scene.tolerance_mm
    assert distance(route.end, goal) == pytest.approx(106)
    assert grasp_scene.travel_blocker(start, route.waypoint, allow_exit=True) is None
    assert grasp_scene.travel_blocker(route.waypoint, route.handoff) is None


def test_waypoint_and_terminal_use_vehicle_clearance(grasp_scene):
    near_corner = FieldPoint(480, 1260)
    assert grasp_scene.travel_blocker(near_corner, near_corner) == "safe_zone"
    start, end = FieldPoint(670, 1220), FieldPoint(560, 1220)
    assert grasp_scene.travel_blocker(start, end) is None
    dangerous = replace(grasp_scene, danger=((FieldPoint(480, 1220), 25),))
    assert dangerous.travel_blocker(start, end) == "danger_sweep"


def test_terminal_stroke_mm_keeps_k0_depth_independent_of_handoff_distance():
    engine = selector()
    item = observation(1, 1, GroundPoint(400, 0))
    close = terminal_stroke_mm(engine, item, engine.default_policy, 200)
    far = terminal_stroke_mm(engine, item, engine.default_policy, 410)
    assert close is not None and far is not None
    assert far - close == pytest.approx(210)


def test_no_waypoint_can_reach_a_terminal_pose_outside_the_field(grasp_scene):
    result = plan_side_grasp(
        grasp_scene, FieldPose2D(FieldPoint(410, 1200), 1.25), FieldPoint(540, 1490),
        304, handoff_range_mm=410, budget_s=3,
    )
    assert result.route is None
    assert result.reason == "no_waypoint_in_field"


def test_latest_match_rejected_stroke_reaches_field_clearance(grasp_scene):
    # Constants from the 00:41 run, lines 1653–1654. The summarized log
    # provides no capture-pose entrance fit with which to replay a route.
    start, heading, stroke = FieldPoint(410.638, 1202.210), 1.25501577, 289.47
    path = check_static_path(grasp_scene.static_map, start, advance(start, heading, stroke),
                             grasp_scene.bounds, grasp_scene.clearance_mm, 0.0)
    assert path.field_boundary
    assert path.clear is False


class DeferredPlanner:
    def __init__(self):
        self.submissions = 0

    def submit(self, fn, *args, **kwargs):
        self.submissions += 1
        self.result = Future()
        self.calculate = lambda: self.result.set_result(fn(*args, **kwargs))
        return self.result


def side_grasp_plant(poll_ms, frame_ms, delay_ms, *, direct=False, orange_clearance_mm=None):
    runtime = load_runtime_config("configs/runtime.match.yaml")
    config = runtime.match
    category = TargetClass.GREEN_SUPPLY
    start = FieldPoint(760, 940) if direct else FieldPoint(0, 1000)
    goal = FieldPoint(550, 1250)
    if orange_clearance_mm is not None:
        # Frame 5652 of the 02:49 match, projected using the logged pose.
        config = replace(config, side_grasp_clearance_mm=orange_clearance_mm)
        start, goal = FieldPoint(1.55, -7.18), FieldPoint(-362, 1412)
        category = TargetClass.ORANGE_INJURED
    flow = _sequence(transports=1, config=config,
                     max_observation_age_ms=runtime.processing.max_observation_age_ms)
    planner = DeferredPlanner()
    engine = selector(target_final_x_mm=162, single_green_target_final_x_scale=.65,
                      orange_target_final_x_mm=runtime.near_field_grasp.orange_target_final_x_mm)
    if orange_clearance_mm is not None:
        engine.target_geometry = runtime.perception.target_ground_geometry
    flow.configure_side_grasp(engine, planner)
    flow._fallback_field_position = start
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER
    flash = {"danger": None, "drop_target": False}

    def perception(frame, stamp, pose):
        observations = []
        if not flash["drop_target"] or frame % 3 == 0:
            observations.append(observation(frame, stamp, field_to_ground(pose, goal), target_class=category))
        if frame % 2 == 0:
            observations.append(observation(frame, stamp, field_to_ground(pose, FieldPoint(-700, 510)),
                                            target_class=TargetClass.BLUE_DANGER, box_x=36))
        if flash["danger"] is not None:
            observations.append(observation(frame, stamp, field_to_ground(pose, flash["danger"]),
                                            target_class=TargetClass.BLUE_DANGER, box_x=61))
        return snapshot(frame, stamp, *observations)

    plant = MotionPlant(flow, heading=bearing(flow.estimated_field_position, goal), dt=poll_ms/1000,
                        perception=perception, frame_interval_s=frame_ms/1000, latency_s=delay_ms/1000)
    return plant, planner, flash


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms,orange_clearance_mm", [
    (5, 250, 300, None), (10, 400, 600, None), (10, 400, 600, 100.0),
])
def test_async_route_commits_once_and_hands_off_to_the_same_target(
    poll_ms, frame_ms, delay_ms, orange_clearance_mm,
):
    plant, planner, flash = side_grasp_plant(poll_ms, frame_ms, delay_ms,
                                             orange_clearance_mm=orange_clearance_mm)
    category = (TargetClass.GREEN_SUPPLY if orange_clearance_mm is None else TargetClass.ORANGE_INJURED)
    plant.until(lambda decision: "planning:submitted" in decision.reason, seconds=2)
    flow = plant.sequence
    for _ in range(round(0.12/plant.dt)):
        plant.tick()
    assert not any(item.linear_velocity_m_s > 0 for item in plant.records)
    before = plant.latest
    perception = plant.perception
    plant.perception = None
    plant.pending.clear()
    planner.calculate()
    committed = plant.until(lambda decision: "first_turn:commit" in decision.reason, seconds=1)
    assert "waypoint=" in committed.reason
    first = flow.grasp_task.side_grasp.route
    assert first is not None
    assert plant.latest is before
    plant.perception = perception
    plant.next_capture_ns = plant.time_ns+plant.interval_ns
    flash["drop_target"] = True
    handoff = plant.until(lambda decision: "handoff_same_target" in decision.reason, seconds=15)
    assert handoff.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert any(item.linear_velocity_m_s > 0 for item in plant.records)
    assert all(item.linear_velocity_m_s >= 0 for item in plant.records)
    assert planner.submissions == 1
    assert flow.grasp_task.side_grasp.route is first
    assert flow.near_field_handoff_prior.target_class is category

    flash["drop_target"] = False
    plant.until(lambda _: (plant.latest is not None
                            and any(item.target_class is category
                                    for item in plant.latest.observations)
                            and flow.grasp_scene_capture_valid(plant.latest, plant.time_ns)), seconds=2)
    capture = plant.latest
    relative = next(item.ground_point for item in capture.observations
                    if item.target_class is category)
    member = replace(target(frame=capture.frame_sequence, timestamp=capture.capture_timestamp_ns,
                            x=relative.x, y=relative.y, width=40,
                            depth=80 if category is TargetClass.ORANGE_INJURED else 40,
                            cls=category), handoff_matched=True)
    engine = flow._side_grasp_selector
    plan = engine.select((member,), align=False).plan
    assert plan is not None
    if orange_clearance_mm is not None:
        assert not flow._near_field_static_path(plant.heading, plan.forward_distance_mm/1000, grasping=True).clear
        assert flow.near_field_plan_path_clear(plan, plant.heading) is True
    now = plant.time_ns+poll_ms*1_000_000
    flow.observe_grasp_motion(motion_sample(now, count=round(plant.distance*10000)))
    grab = flow.step(
        now, perception=capture, heading_rad=plant.heading, cumulative_distance_m=plant.distance,
        left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0,
        near_field_path_clear=orange_clearance_mm is None,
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

    if orange_clearance_mm is not None:
        start_retreat = plant.until(lambda item: item.state is MatchState.TRANSPORT_EDGE_RETREAT, seconds=6)
        assert start_retreat.linear_velocity_m_s == 0.0
        rear = plant.until(lambda item: item.linear_velocity_m_s < 0, seconds=2)
        assert rear.state is MatchState.TRANSPORT_EDGE_RETREAT
        d1 = plant.until(lambda item: "edge_grasp_retreat_complete_start_d1" in item.reason, seconds=4)
        assert d1.state is MatchState.TRANSPORT_ALIGN_RED_ZONE


def test_dynamic_danger_aborts_a_committed_route_before_driving():
    plant, planner, flash = side_grasp_plant(10, 250, 300)
    plant.until(lambda decision: "planning:submitted" in decision.reason, seconds=2)
    planner.calculate()
    plant.until(lambda decision: "first_turn:commit" in decision.reason, seconds=1)
    flow = plant.sequence
    route = flow.grasp_task.side_grasp.route
    flash["danger"] = route.waypoint
    aborted = plant.until(lambda decision: "side_grasp_aborted" in decision.reason, seconds=3)
    assert "danger_sweep" in aborted.reason
    assert aborted.linear_velocity_m_s == 0
    for _ in range(100):
        plant.tick()
    assert planner.submissions == 1


def test_plan_timeout_uses_geometric_target_memory_across_new_frames():
    plant, planner, _ = side_grasp_plant(10, 250, 300)
    plant.until(lambda decision: "planning:submitted" in decision.reason, seconds=2)
    decision = plant.until(lambda decision: "side_grasp_aborted" in decision.reason, seconds=2)
    assert "planning_timeout" in decision.reason
    assert planner.result.cancelled()
    for _ in range(100):
        plant.tick()
    assert planner.submissions == 1


def test_ordinary_edge_grasp_does_not_submit_waypoint_search():
    plant, planner, _ = side_grasp_plant(10, 250, 300, direct=True)
    plant.until(lambda decision: decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, seconds=3)
    assert planner.submissions == 0


def test_committed_route_is_aborted_when_drive_feedback_is_lost():
    plant, planner, _ = side_grasp_plant(10, 250, 300)
    plant.until(lambda decision: "planning:submitted" in decision.reason, seconds=2)
    planner.calculate()
    plant.until(lambda decision: "first_turn:commit" in decision.reason, seconds=1)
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
    planner = DeferredPlanner()
    flow.configure_side_grasp(engine, planner)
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
        assert planner.submissions == 0
    else:
        assert "planning:submitted:direct_blocker=field_boundary" in result.reason
        assert planner.submissions == 1
        planner.calculate()
        assert planner.result.result().route is not None


def test_ready_route_cannot_commit_with_a_moving_start_pose():
    plant, planner, _ = side_grasp_plant(10, 400, 600)
    plant.until(lambda decision: "planning:submitted" in decision.reason, seconds=2)
    planner.calculate()
    for _ in range(30):
        plant.linear = 0.16
        decision = plant.tick()
        assert "first_turn:commit" not in decision.reason
        assert decision.linear_velocity_m_s == 0.0
    aborted = plant.until(lambda decision: "side_grasp_aborted" in decision.reason, seconds=2)
    assert "planning_pose_" in aborted.reason


def test_narrow_terminal_window_is_close_to_independent_fine_search(grasp_scene):
    scene = replace(grasp_scene, clearance_mm=260)
    origin = FieldPoint(410, 1000)
    block = FieldPoint(650, 1305.2)
    depth = 65.3
    result = plan_side_grasp(
        scene, FieldPose2D(origin, 0.0), block, 410-depth,
        handoff_range_mm=410, minimum_opening_range_mm=230, budget_s=2,
    )
    assert result.route is not None

    # The field inset forces the terminal heading into a narrow interval
    # around +y. Search this interval independently at a finer resolution.
    lengths = []
    for i in range(-24, 25):
        angle = math.pi/2 + i*.002
        end = advance(block, angle, -depth)
        if end.y > 1240:
            continue
        for opening_range in range(230, 411, 3):
            waypoint = advance(block, angle, -opening_range)
            if scene.travel_blocker(origin, waypoint, allow_exit=True):
                continue
            first_heading = bearing(origin, waypoint)
            travel = distance(origin, waypoint)
            turn_error = min(scene.heading_tolerance_rad, math.atan2(scene.tolerance_mm/2, travel))
            if any(scene.travel_blocker(origin, advance(origin, first_heading+error, travel),
                                        allow_exit=True) for error in (-turn_error, turn_error)):
                continue
            if scene.travel_blocker(waypoint, end):
                continue
            lengths.append(distance(origin, waypoint)+opening_range-depth)
    assert lengths
    assert result.route.distance_mm <= min(lengths)+scene.tolerance_mm



def test_original_clearance_rejects_the_reconstructed_orange():
    plant, planner, _ = side_grasp_plant(10, 400, 600, orange_clearance_mm=190)
    plant.until(lambda item: "planning:submitted" in item.reason, seconds=2)
    planner.calculate()
    assert planner.result.result().reason == "no_waypoint_in_field"


def test_yaml_can_override_side_grasp_clearance(tmp_path):
    source = Path("configs/runtime.match.yaml").read_text()
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(source.replace("side_grasp_clearance_mm: 190.0", "side_grasp_clearance_mm: 100.0"))
    assert load_runtime_config(config_path).match.side_grasp_clearance_mm == 100.0
