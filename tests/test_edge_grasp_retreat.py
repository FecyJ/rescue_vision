from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import pytest
import yaml

from noncontact_support import MotionPlant
from rescue_vision.app.breakup_planner import ObservedSafeZone
from rescue_vision.app.gripper_width_sequence import (
    GripperWidthPickupDecision, GripperWidthPickupResult, GripperWidthPickupState,
)
from rescue_vision.app.match import MatchState
from rescue_vision.app.safe_zone_geometry import SafeZoneEntrance
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D
from rescue_vision.perception import TargetClass
from rescue_vision.world import TeamColor
from test_match_near_field import _sequence
from test_near_field_grasp import selector, target


def close_pickup(*, side=1, x=380, distance_m=.1, greedy=False, poll_ms=10,
                 heading_rad=None, position_y=None, capture_position=None, config=None,
                 observed_zone=None):
    runtime = load_runtime_config("configs/runtime.match.yaml")
    config = runtime.match if config is None else config
    flow = _sequence(transports=1, config=replace(config, edge_grasp_retreat_distance_m=distance_m))
    flow._started = True
    flow._fallback_field_position = FieldPoint(x, side*1090 if position_y is None else position_y)
    heading = side*math.pi/2 if heading_rad is None else heading_rad
    plant = MotionPlant(flow, heading=heading, dt=poll_ms/1000)
    plant.distance = 1.0  # Keep the simulated encoder count positive while reversing.
    flow._latest_heading_rad = heading
    actual_position = flow._fallback_field_position
    if capture_position is not None:
        flow._fallback_field_position = capture_position
    flow._record_pose_history(plant.time_ns, heading, plant.distance)
    flow._fallback_field_position = actual_position
    if observed_zone is not None:
        flow._last_timestamp_ns = plant.time_ns
        flow._safe_zone_corner_localizer = runtime.build_safe_zone_corner_localizer()
        flow._grasp_zone_observation = (plant.time_ns, observed_zone)
    if greedy:
        flow._greedy_active = True
        flow._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    category = TargetClass.GREEN_SUPPLY if greedy else TargetClass.ORANGE_INJURED
    member = target(x=120, y=0, width=40, depth=40, cls=category, timestamp=plant.time_ns)
    pickup = flow._near_field_pickup
    pickup.active_plan = selector().select((member,), align=False).plan
    assert pickup.active_plan is not None
    pickup.state = GripperWidthPickupState.VERIFY_CARGO
    angles = (91., 89.)
    pickup.result = GripperWidthPickupResult((member.track_id,), (category.value,), plant.time_ns, angles)
    decision = GripperWidthPickupDecision(plant.time_ns, pickup.state, 0.0, 0.0, angles, True, "close")
    plant.decision = flow._near_field_decision(plant.time_ns, decision)
    return plant


@pytest.mark.parametrize("side,greedy,retreat_m,poll_ms", [(1, False, .1, 5), (-1, True, .16, 10)])
def test_edge_pickup_waits_for_closure_reverses_and_stops_before_d1(side, greedy, retreat_m, poll_ms):
    plant = close_pickup(side=side, greedy=greedy, distance_m=retreat_m, poll_ms=poll_ms)
    assert plant.decision.state is MatchState.TRANSPORT_EDGE_RETREAT
    started_ns = plant.time_ns
    reverse = plant.until(lambda decision: decision.linear_velocity_m_s < 0, seconds=2)
    assert reverse.timestamp_ns >= started_ns + plant.sequence._gripper_full_travel_time_ns
    d1 = plant.until(lambda decision: decision.state is not MatchState.TRANSPORT_EDGE_RETREAT, seconds=4)
    assert d1.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert plant.sequence._safe_zone_phase == "align_d1_line"
    assert "edge_grasp_retreat_complete_start_d1" in d1.reason
    assert 1.0-plant.distance == pytest.approx(retreat_m, abs=.02)
    assert not any(decision.angular_velocity_rad_s for decision in plant.records)
    assert all(decision.gripper_angles_deg == (91., 89.) for decision in plant.records)
    assert plant.sequence.grasp_stationary_since_ns(plant.time_ns) is not None
    assert plant.sequence._edge_grasp_delivery_committed
    if greedy:
        assert plant.sequence.carried_target_classes == (TargetClass.GREEN_SUPPLY, TargetClass.GREEN_SUPPLY)

    turn = plant.until(lambda decision: decision.angular_velocity_rad_s != 0.0, seconds=3)
    assert turn.timestamp_ns > d1.timestamp_ns
    assert turn.linear_velocity_m_s == 0.0


@pytest.mark.parametrize("retreat_clearance,grasp_clearance,blocked", [(60, 400, False), (210, 0, True)])
def test_reverse_checks_its_own_field_clearance(retreat_clearance, grasp_clearance, blocked):
    config = replace(load_runtime_config("configs/runtime.match.yaml").match,
                     grasp_field_clearance_mm=grasp_clearance, side_grasp_clearance_mm=grasp_clearance,
                     edge_grasp_retreat_field_clearance_mm=retreat_clearance)
    # The selected orange is beside the zone. The vehicle backs up towards the outer fence.
    plant = close_pickup(x=-1290, position_y=1200, heading_rad=0.0,
                         capture_position=FieldPoint(-450, 1200), config=config)
    assert_retreat_path(plant, blocked)


@pytest.mark.parametrize("retreat_margin,grasp_margin,blocked", [(0, 100, False), (60, 0, True)])
def test_reverse_checks_its_own_safe_zone_margin(retreat_margin, grasp_margin, blocked):
    config = replace(load_runtime_config("configs/runtime.match.yaml").match,
                     grasp_safe_zone_margin_mm=grasp_margin, side_grasp_safe_zone_margin_mm=grasp_margin,
                     edge_grasp_margin_x_mm=70, edge_grasp_retreat_field_clearance_mm=100,
                     edge_grasp_retreat_safe_zone_margin_mm=retreat_margin)
    # The 100 mm reverse ends 40 mm beyond the zone's right edge.
    plant = close_pickup(x=470, position_y=1250, heading_rad=0.0,
                         capture_position=FieldPoint(260, 1250), config=config)
    assert_retreat_path(plant, blocked)


def assert_retreat_path(plant, blocked):
    assert plant.decision.state is MatchState.TRANSPORT_EDGE_RETREAT
    finished = plant.until(lambda item: item.state is not MatchState.TRANSPORT_EDGE_RETREAT, seconds=4)
    reason = "path_blocked" if blocked else "complete"
    assert f"edge_grasp_retreat_{reason}_start_d1" in finished.reason
    assert plant.sequence._safe_zone_phase == "align_d1_line"
    assert any(item.linear_velocity_m_s < 0.0 for item in plant.records) is not blocked
    assert finished.angular_velocity_rad_s == 0.0


@pytest.mark.parametrize("x,distance_m", [(650, .1), (380, 0.)])
def test_nonedge_or_disabled_distance_goes_directly_to_delivery(x, distance_m):
    plant = close_pickup(x=x, distance_m=distance_m)
    assert plant.decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE



@pytest.mark.parametrize("k0,x_margin,y_margin,path_margin,expected", [
    (FieldPoint(324, 1032), 70, 70, 300, MatchState.TRANSPORT_ALIGN_RED_ZONE),
    (FieldPoint(324, 1032), 70, 108, 0, MatchState.TRANSPORT_EDGE_RETREAT),
    (FieldPoint(450, 1200), 70, 200, 300, MatchState.TRANSPORT_ALIGN_RED_ZONE),
    (FieldPoint(450, 1200), 120, 70, 0, MatchState.TRANSPORT_EDGE_RETREAT),
])
def test_edge_grasp_map_margins_are_independent_of_each_other_and_path(k0, x_margin, y_margin, path_margin, expected):
    config = replace(load_runtime_config("configs/runtime.match.yaml").match,
                     edge_grasp_margin_x_mm=x_margin, edge_grasp_margin_y_mm=y_margin,
                     safe_zone_path_margin_mm=path_margin)
    plant = close_pickup(config=config, capture_position=FieldPoint(k0.x, k0.y - 120))
    assert plant.decision.state is expected


@pytest.mark.parametrize("k0,expected", [
    (FieldPoint(200, 700), MatchState.TRANSPORT_EDGE_RETREAT),
    (FieldPoint(320, 1130), MatchState.TRANSPORT_ALIGN_RED_ZONE),
])
def test_edge_grasp_observed_margins_follow_entrance_axes(k0, expected):
    config = replace(load_runtime_config("configs/runtime.match.yaml").match,
                     edge_grasp_margin_x_mm=50, edge_grasp_margin_y_mm=120)
    # The observed entrance is rotated relative to the map: depth follows field X.
    observed_zone = ObservedSafeZone(
        FieldPose2D(FieldPoint(200, 700), 0.0), TeamColor.RED,
        entrance=SafeZoneEntrance(GroundPoint(100, 330), 0.0, -1.0, 660, 330, 360),
    )
    plant = close_pickup(
        config=config, observed_zone=observed_zone, capture_position=FieldPoint(k0.x, k0.y - 120),
    )
    assert plant.decision.state is expected


def test_edge_grasp_parameters_can_be_set_in_yaml(tmp_path):
    source = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    source["match"].update(edge_grasp_margin_x_mm=0.0, edge_grasp_margin_y_mm=110.0,
                           edge_grasp_retreat_distance_m=0.14,
                           edge_grasp_retreat_field_clearance_mm=145.0,
                           edge_grasp_retreat_safe_zone_margin_mm=35.0)
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(yaml.safe_dump(source))
    config = load_runtime_config(config_path).match
    assert (config.edge_grasp_margin_x_mm, config.edge_grasp_margin_y_mm) == (0.0, 110.0)
    assert config.edge_grasp_retreat_distance_m == .14
    assert config.edge_grasp_retreat_field_clearance_mm == 145.0
    assert config.edge_grasp_retreat_safe_zone_margin_mm == 35.0


def test_omitted_boundary_parameters_have_independent_defaults(tmp_path):
    source = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    match = source["match"]
    match.update(grasp_field_clearance_mm=145.0, grasp_safe_zone_margin_mm=35.0,
                 side_grasp_clearance_mm=105.0)
    del match["edge_grasp_retreat_field_clearance_mm"]
    del match["edge_grasp_retreat_safe_zone_margin_mm"]
    del match["side_grasp_safe_zone_margin_mm"]
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(yaml.safe_dump(source))
    config = load_runtime_config(config_path).match
    assert config.edge_grasp_retreat_field_clearance_mm == 280.0
    assert config.edge_grasp_retreat_safe_zone_margin_mm == 0.0
    assert config.side_grasp_safe_zone_margin_mm == 0.0
