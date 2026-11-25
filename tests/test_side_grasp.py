from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.breakup_planner import check_static_path
from rescue_vision.app.side_grasp import (
    SideGraspScene, advance, bearing, distance, plan_side_grasp, terminal_geometry,
)
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D
from test_match import observation
from test_near_field_grasp import selector


@pytest.fixture
def grasp_scene():
    runtime = load_runtime_config("configs/runtime.match.yaml")
    return SideGraspScene(runtime.world.static_map, (-1500, 1500, -1500, 1500),
                          None, 170, 10, 20, .03, ())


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
        grasp_scene, FieldPose2D(start, heading), goal, (304, 175, 55, -55),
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


def test_waypoint_must_fit_closed_turn_and_terminal_jaw(grasp_scene):
    near_corner = FieldPoint(480, 1260)
    assert grasp_scene.travel_blocker(near_corner, near_corner) == "safe_zone"
    start, end = FieldPoint(670, 1220), FieldPoint(560, 1220)
    assert grasp_scene.grasp_blocker(start, end, math.pi, 175, 55, -55) is None
    assert grasp_scene.grasp_blocker(start, end, math.pi, 240, 55, -55) == "jaw_safe_zone"
    dangerous = replace(grasp_scene, danger=((FieldPoint(480, 1220), 25),))
    assert dangerous.grasp_blocker(start, end, math.pi, 175, 55, -55) == "danger_sweep"


def test_terminal_geometry_keeps_k0_depth_independent_of_handoff_distance():
    engine = selector()
    item = observation(1, 1, GroundPoint(400, 0))
    close = terminal_geometry(engine, item, engine.default_policy, 200)
    far = terminal_geometry(engine, item, engine.default_policy, 410)
    assert close is not None and far is not None
    assert far[0] - close[0] == pytest.approx(210)
    assert close[1:] == pytest.approx(far[1:])


def test_no_waypoint_can_reach_a_terminal_pose_outside_the_field(grasp_scene):
    result = plan_side_grasp(
        grasp_scene, FieldPose2D(FieldPoint(410, 1200), 1.25), FieldPoint(540, 1490),
        (304, 175, 55, -55), handoff_range_mm=410, budget_s=3,
    )
    assert result.route is None
    assert result.reason == "no_waypoint_in_field"


def test_latest_match_rejected_stroke_reaches_field_clearance(grasp_scene):
    # Constants from the 00:41 run, lines 1653–1654. The summarized log
    # provides no capture-pose entrance fit with which to replay a route.
    start, heading, stroke = FieldPoint(410.638, 1202.210), 1.25501577, 289.47
    path = check_static_path(grasp_scene.static_map, start, advance(start, heading, stroke),
                             grasp_scene.bounds, grasp_scene.robot_clearance_mm, 0.0)
    assert path.field_boundary
    assert path.clear is False
