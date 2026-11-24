"""D1 按载荷分区触发侧面交付，慢感知期间仍完成推入和退出。"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import pytest
import yaml

from noncontact_support import MotionPlant
from rescue_vision.app.d3_delivery import (
    D3DeliverySession, delivery_gate_obstructions, maybe_begin_d3_delivery,
)
from rescue_vision.app.gate_clearance import GateObject
from rescue_vision.app.match import GripperPosture, MatchState, configure_match_team_color
from rescue_vision.config import load_runtime_config
from rescue_vision.config.d3_delivery import D3DeliveryConfig
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import normalize_angle
from rescue_vision.perception import TargetClass
from rescue_vision.world import TeamColor
from test_gripper_width_sequence import motion_sample
from test_match import field_to_ground, observation, runtime_config, snapshot
from test_match_near_field import _sequence


GREEN, BLACK, BLUE, ORANGE = (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE,
                             TargetClass.BLUE_DANGER, TargetClass.ORANGE_INJURED)
MAP = load_runtime_config("configs/runtime.match.yaml").world.static_map


@pytest.mark.parametrize("team,sign", [(TeamColor.RED, 1), (TeamColor.BLUE, -1)])
@pytest.mark.parametrize("injured", [False, True])
@pytest.mark.parametrize("x,depth,cls,expected", [
    (-330, 100, BLUE, True), (0, 100, BLUE, False), (-165, 200, BLUE, True),
    (-165, 201, BLUE, False), (-165, 0, BLUE, False), (-165, -20, BLUE, False),
    (-331, 100, BLUE, False), (-1, 100, BLUE, True), (1, 100, BLUE, False),
    (165, 100, BLUE, False),
    (-165, 100, GREEN, False), (-165, 100, BLACK, False),
    (-165, 200, ORANGE, True), (-165, 201, ORANGE, False),
    (-165, 0, ORANGE, False), (-165, -20, ORANGE, False),
    (0, 100, ORANGE, False), (165, 100, ORANGE, False),
])
def test_trigger_strip_uses_cargo_half_actual_front_and_team(team, sign, injured, x, depth, cls, expected):
    front = MAP.safe_zone_landmarks_for(team).ground_anchor_field.y
    obj = GateObject(cls, FieldPoint(sign * (-x if injured else x), front - sign * depth), 30)
    matches = expected and (cls is not ORANGE or injured)
    assert bool(delivery_gate_obstructions((obj,), MAP, team, 200, injured=injured)) is matches
    if matches and depth == 200:
        assert not delivery_gate_obstructions((obj,), MAP, team, 199, injured=injured)


def d3_sequence(team=TeamColor.RED, classes=(GREEN,)):
    sign = -1 if team is TeamColor.BLUE else 1
    seq = _sequence(transports=1, config=runtime_config(
        d3_delivery=D3DeliveryConfig(enabled=True), required_transports=3,
        action_settle_time_s=0.0, green_max_age_ms=1800,
        safe_zone_fallback_heading_tolerance_rad=.02,
        safe_zone_d1_to_d2_speed_m_s=.7, safe_zone_fallback_max_angular_velocity_rad_s=1.5,
        safe_zone_d2_to_final_speed_m_s=.5, safe_zone_d2_to_final_duration_s=.8,
        safe_zone_d2_to_final_open_delay_s=.2, return_backup_speed_m_s=.5,
        safe_zone_exit_distance_m=1.2,
    ))
    seq._team_color = team
    seq._safe_zone_forward_y_sign = sign
    seq._started = True
    seq._fallback_field_position = FieldPoint(sign * (-100 if classes == (ORANGE,) else 100), sign * 415)
    seq._transport_target_classes = classes
    seq._safe_zone_calibration_pose = object()
    seq.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    seq._safe_zone_phase = "align_d2_line"
    return seq


def test_formal_config_enables_d3_and_team_transform_is_applied_once():
    config = load_runtime_config("configs/runtime.match.yaml")
    assert config.match.d3_delivery.enabled
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())["match"]["d3_delivery"]
    assert config.match.d3_delivery.red_material_point_field == FieldPoint(-630, 1260)
    assert config.match.d3_delivery.red_material_dogleg_point_field == FieldPoint(-630, 1260)
    assert config.match.d3_delivery.red_material_trigger_x_range_mm == tuple(raw["red_material_trigger_x_range_mm"])
    assert config.match.d3_delivery.red_injured_trigger_x_range_mm == tuple(raw["red_injured_trigger_x_range_mm"])
    assert config.build_match_sequence().config.d3_delivery == config.match.d3_delivery
    blue = configure_match_team_color(config, TeamColor.BLUE)
    red = configure_match_team_color(blue, TeamColor.RED)
    assert blue.match.d3_delivery == red.match.d3_delivery == config.match.d3_delivery


@pytest.mark.parametrize("team,sign", [(TeamColor.RED, 1), (TeamColor.BLUE, -1)])
@pytest.mark.parametrize("classes,cls,red_x,expected", [
    ((BLACK, GREEN), BLUE, -251, False), ((BLACK, GREEN), BLUE, -250, True),
    ((GREEN,), BLUE, -45, True), ((GREEN,), BLUE, -44, False),
    ((GREEN,), BLUE, 165, False), ((GREEN,), ORANGE, 165, False),
    ((ORANGE,), BLUE, -165, False), ((ORANGE,), BLUE, 34, False),
    ((ORANGE,), ORANGE, 35, True), ((ORANGE,), ORANGE, 275, True),
    ((ORANGE,), ORANGE, 276, False),
])
def test_configured_ranges_restrict_each_cargo_gate(monkeypatch, team, sign, classes, cls, red_x, expected):
    seq = d3_sequence(team, classes)
    seq.config = replace(seq.config, d3_delivery=replace(
        seq.config.d3_delivery,
        red_material_trigger_x_range_mm=(-250, -45),
        red_injured_trigger_x_range_mm=(35, 275),
    ))
    seq._latest_perception = snapshot(1, 1)
    front = MAP.safe_zone_landmarks_for(team).ground_anchor_field.y
    obj = GateObject(cls, FieldPoint(sign * red_x, front - sign * 100), 30)
    monkeypatch.setattr("rescue_vision.app.d3_delivery._objects", lambda *_: (obj,))
    assert (maybe_begin_d3_delivery(seq, 1) is not None) is expected


@pytest.mark.parametrize("injured", [False, True])
def test_wide_configured_range_cannot_cross_physical_gate(injured):
    opposite_x = -165 if injured else 165
    objects = tuple(GateObject(BLUE, FieldPoint(x, 1040), 30) for x in (opposite_x, 0, -opposite_x))
    matches = delivery_gate_obstructions(
        objects, MAP, TeamColor.RED, 200, injured=injured, red_x_range_mm=(-500, 500),
    )
    assert matches == (objects[-1],)


@pytest.mark.parametrize("team,sign", [(TeamColor.RED, 1), (TeamColor.BLUE, -1)])
@pytest.mark.parametrize("classes,side", [((GREEN,), 1), ((ORANGE,), -1)])
@pytest.mark.parametrize("dogleg", [False, True])
def test_nondefault_yaml_point_reaches_each_delivery_route(tmp_path, monkeypatch, team, sign, classes, side, dogleg):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"]["d3_delivery"]["red_material_point_field_mm"] = [-710, 1250]
    raw["match"]["d3_delivery"]["red_material_dogleg_point_field_mm"] = [-650, 1230]
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = configure_match_team_color(load_runtime_config(path), team)
    seq = config.build_match_sequence()
    seq._transport_target_classes = classes
    seq._safe_zone_calibration_pose = object()
    seq.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    seq._safe_zone_phase = "align_d2_line"
    seq._latest_perception = snapshot(1, 1)
    start = FieldPoint(sign * side * 100, sign * 415)
    seq._fallback_field_position = start
    risk_targets = []

    def risk(_seq, _now_ns, position, target):
        assert position == start
        risk_targets.append(target)
        return "danger" if dogleg else None

    monkeypatch.setattr("rescue_vision.app.d3_delivery._segment_risk", risk)
    front = config.world.static_map.safe_zone_landmarks_for(team).ground_anchor_field.y
    monkeypatch.setattr("rescue_vision.app.d3_delivery._objects", lambda *_: (
        GateObject(BLUE, FieldPoint(-sign * side * 165, front - sign * 100), 30),))
    decision = maybe_begin_d3_delivery(seq, 1)
    assert decision is not None
    assert risk_targets == [FieldPoint(-sign * side * 710, sign * 1250)]
    expected = FieldPoint(-sign * side * (650 if dogleg else 710), sign * (1230 if dogleg else 1250))
    assert seq._d3_delivery.point == expected
    assert seq._d3_delivery.approach_point == (FieldPoint(expected.x, start.y) if dogleg else None)
    assert seq._safe_zone_d2_target() == (seq._d3_delivery.approach_point or expected)
    assert f"route={'dogleg' if dogleg else 'direct'}" in decision.reason
    assert f"target=({expected.x:.1f},{expected.y:.1f})" in decision.reason


def test_omitted_dogleg_override_uses_configured_direct_point(tmp_path, monkeypatch):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"]["d3_delivery"].pop("red_material_dogleg_point_field_mm")
    raw["match"]["d3_delivery"]["red_material_point_field_mm"] = [-710, 1250]
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    seq = d3_sequence()
    seq.config = replace(seq.config, d3_delivery=load_runtime_config(path).match.d3_delivery)
    seq._latest_perception = snapshot(1, 1)
    monkeypatch.setattr("rescue_vision.app.d3_delivery._objects",
        lambda *_: (GateObject(BLUE, FieldPoint(-165, 1040), 30),))
    monkeypatch.setattr("rescue_vision.app.d3_delivery._segment_risk", lambda *_: "danger")
    assert maybe_begin_d3_delivery(seq, 1) is not None
    assert seq._d3_delivery.point == FieldPoint(-710, 1250)
    assert seq._d3_delivery.approach_point == FieldPoint(-710, 415)


@pytest.mark.parametrize("key,value", [
    ("enabled", "yes"), ("front_depth_mm", 0), ("exit_distance_m", -1),
    ("return_turn_deg", 50.0), ("return_forward_distance_m", True),
    ("red_material_point_field_mm", [0]), ("red_material_point_field_mm", [0, "bad"]),
    ("red_material_dogleg_point_field_mm", [0]),
    ("red_material_dogleg_point_field_mm", [0, float("nan")]),
    ("red_material_dogleg_point_field_mm", [True, 1230]),
    ("red_material_dogleg_point_field_mm", None),
    ("red_material_trigger_x_range_mm", [-20, -330]),
    ("red_material_trigger_x_range_mm", [-20, -20]),
    ("red_material_trigger_x_range_mm", [-330]),
    ("red_injured_trigger_x_range_mm", [20, float("inf")]),
    ("red_injured_trigger_x_range_mm", [True, 330]),
    ("red_injured_trigger_x_range_mm", None),
    ("unknown_option", 1),
])
def test_d3_yaml_rejects_invalid_config(tmp_path, key, value):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"]["d3_delivery"][key] = value
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="d3_delivery"):
        load_runtime_config(path)


@pytest.mark.parametrize("point", [(0, 1230), FieldPoint(True, 1230), FieldPoint(0, float("inf"))])
def test_d3_dogleg_config_requires_finite_field_point(point):
    with pytest.raises(ValueError, match="red_material_dogleg_point_field"):
        D3DeliveryConfig(red_material_dogleg_point_field=point)


@pytest.mark.parametrize("classes,phase,calibrated,enabled,expected", [
    ((GREEN,), "align_d2_line", True, True, True),
    ((BLACK, GREEN), "align_d2_line", True, True, True),
    ((ORANGE,), "align_d2_line", True, True, True),
    ((ORANGE, GREEN), "align_d2_line", True, True, False),
    ((BLUE,), "align_d2_line", True, True, False),
    ((GREEN,), "align_d1_line", True, True, False),
    ((GREEN,), "forward_d2_line", True, True, False),
    ((GREEN,), "align_d2_line", False, True, False),
    ((GREEN,), "align_d2_line", True, False, False),
])
def test_only_calibrated_legal_cargo_d1_can_trigger(monkeypatch, classes, phase, calibrated, enabled, expected):
    seq = d3_sequence(classes=classes)
    seq.config = replace(seq.config, d3_delivery=replace(seq.config.d3_delivery, enabled=enabled))
    seq._safe_zone_phase = phase
    seq._safe_zone_calibration_pose = object() if calibrated else None
    seq._latest_perception = snapshot(1, 1)
    x_mm = 165 if classes == (ORANGE,) else -165
    monkeypatch.setattr("rescue_vision.app.d3_delivery._objects",
        lambda *_: (GateObject(BLUE, FieldPoint(x_mm, 1040), 30),))
    assert (maybe_begin_d3_delivery(seq, 1) is not None) is expected


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
def test_d1_inspection_uses_existing_d3_gate_trigger(dt, delay, period):
    from rescue_vision.localization import SafeZoneCornerLocalizer
    from rescue_vision.perception import SafeZoneColor
    from test_match import make_static_map
    from test_match_missing_zone_search import zone_scene

    seq = d3_sequence(classes=(GREEN, GREEN, BLACK))
    localizer = SafeZoneCornerLocalizer(make_static_map())
    seq._safe_zone_corner_localizer = SafeZoneCornerLocalizer(make_static_map(), replace(
        localizer.config, max_observation_age_ms=800))
    seq._safe_zone_calibration_pose = None
    seq._safe_zone_phase = "stopping_before_calibration"
    seq.state = MatchState.TRANSPORT_RELEASE
    front = MAP.safe_zone_landmarks_for(TeamColor.RED).ground_anchor_field.y
    obstacle = FieldPoint(-165, front - 100)

    def scene(frame, capture, pose):
        target = seq.config.d3_delivery.red_material_point_field
        near = math.hypot(pose.position.x - target.x, pose.position.y - target.y) < 80
        snap = zone_scene(frame, capture, pose, SafeZoneColor.RED if near else None)
        return replace(snap, observations=(observation(
            frame, capture, field_to_ground(pose, obstacle), target_class=BLUE),))

    plant = MotionPlant(seq, heading=math.pi/2, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=scene)
    plant.until(lambda d: d.reason.startswith("d3_delivery_triggered:"), seconds=4)
    assert seq._safe_zone_calibration_pose is None
    assert seq._safe_zone_inspecting_delivery
    assert seq._d3_delivery.approach_point is not None
    plant.until(lambda d: d.reason == "d3_side_approach_complete_start_d3_line", seconds=10)
    plant.until(lambda d: d.reason == "safe_zone_inspection_confirmed_start_delivery", seconds=15)
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
    assert seq._safe_zone_calibration_pose.physical_color is SafeZoneColor.RED
    assert seq._safe_zone_calibration_pose.capture_timestamp_ns >= seq._safe_zone_stop_since_ns
    push = plant.until(lambda d: "safe_zone_final_forward_open_loop" in d.reason, seconds=6)
    assert push.linear_velocity_m_s > 0


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize("classes,blocker", [
    ((GREEN,), BLUE), ((BLACK, GREEN), BLUE), ((ORANGE,), BLUE), ((ORANGE,), ORANGE),
])
def test_full_route_push_reverse_absolute_heading_forward_then_search(dt, delay, period, team, classes, blocker):
    seq = d3_sequence(team, classes)
    seq.config = replace(seq.config, d3_delivery=replace(
        seq.config.d3_delivery, red_material_dogleg_point_field=FieldPoint(-650, 1230)))
    sign = -1 if team is TeamColor.BLUE else 1
    front = MAP.safe_zone_landmarks_for(team).ground_anchor_field.y
    side = -1 if classes == (ORANGE,) else 1
    entrance_block = FieldPoint(-sign * side * 165, front - sign * 100)

    def scene(frame, stamp, pose):
        targets = [observation(frame, stamp, field_to_ground(pose, entrance_block), target_class=blocker)]
        if frame % 2:
            targets.append(observation(frame, stamp, GroundPoint(1200, 1000), target_class=GREEN))
        return snapshot(frame, stamp, *targets)

    plant = MotionPlant(seq, heading=sign * math.pi / 2, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=scene)
    # Remain at calibrated D1 until the delayed first result arrives.
    seq._safe_zone_phase = "test_wait_for_perception"
    plant.until(lambda _: plant.latest is not None, seconds=1)
    seq._safe_zone_phase = "align_d2_line"
    triggered = plant.until(lambda d: d.reason.startswith("d3_delivery_triggered:"), seconds=.1)
    assert f"{blocker.value}@(" in triggered.reason
    session = seq._d3_delivery
    if blocker is BLUE:
        assert "route=dogleg" in triggered.reason
        assert session.point == FieldPoint(-sign * side * 650, sign * 1230)
        assert session.approach_point is not None
        plant.until(lambda d: d.reason == "d3_side_approach_complete_start_d3_line", seconds=12)
        assert seq._safe_zone_d2_target() == session.point
    else:
        assert "route=direct" in triggered.reason
        assert session.point == FieldPoint(sign * 630, sign * 1260)
        assert session.approach_point is None
    arrived = plant.until(lambda d: seq._safe_zone_phase == "align_y_at_d2", seconds=12)
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
    position = seq.estimated_field_position
    assert position.x == pytest.approx(session.point.x, abs=60)
    assert position.y == pytest.approx(session.point.y, abs=60)
    assert seq._transport_count == 1

    # Once at D3, all remaining progress works with no new perception results.
    plant.perception = None
    plant.pending.clear()
    frozen_frame = plant.latest
    push = plant.until(lambda d: "safe_zone_final_forward_open_loop" in d.reason, seconds=8)
    assert abs(normalize_angle(plant.heading - session.push_heading_rad)) < .06
    push_start = push.timestamp_ns
    reverse = plant.until(lambda d: d.reason == "safe_zone_exit_reverse_open_loop", seconds=3)
    assert reverse.gripper_posture is GripperPosture.PARALLEL
    assert seq._safe_zone_exit_open_loop_until_ns == reverse.timestamp_ns + 600_000_000
    forwards = [d for d in plant.records if "safe_zone_final_forward_open_loop" in d.reason]
    assert all(d.linear_velocity_m_s == .5 for d in forwards)
    assert forwards[-1].timestamp_ns < push_start + 800_000_000
    braking = next(d for d in plant.records if "safe_zone_final_forward_waiting_for_stop" in d.reason)
    assert braking.timestamp_ns == push_start + 800_000_000
    assert seq._transport_count == 2
    closing = plant.until(lambda d: d.reason.startswith("d3_exit_stopped_start_closing,"), seconds=3)
    assert closing.gripper_posture is GripperPosture.CLOSED
    assert closing.linear_velocity_m_s == closing.angular_velocity_rad_s == 0.
    plant.until(lambda d: seq._return_phase == "d3_return_turn", seconds=3)
    return_heading = -sign * math.pi / 2
    assert session.return_heading_rad == return_heading
    plant.until(lambda d: d.reason.startswith("d3_return_turn_complete_start_forward,"), seconds=5)
    assert normalize_angle(plant.heading - return_heading) == pytest.approx(0., abs=.06)
    start_distance = plant.distance
    start_y = seq.estimated_field_position.y
    final = plant.until(lambda d: d.state is MatchState.SEARCH_CLUSTER, seconds=6)
    assert final.reason.startswith("d3_return_forward_complete,")
    assert plant.distance - start_distance == pytest.approx(.8, abs=.04)
    assert seq.estimated_field_position.y == pytest.approx(start_y - sign * 800., abs=40.)
    half_start = next(i for i, d in enumerate(plant.records)
                      if d.gripper_posture is GripperPosture.TRANSPORT)
    reverse_start = plant.records.index(reverse)
    close_start = plant.records.index(closing)
    assert all(d.gripper_posture is GripperPosture.TRANSPORT and d.gripper_angles_deg is None
               for d in plant.records[half_start:reverse_start])
    assert all(d.gripper_posture is GripperPosture.PARALLEL and d.gripper_angles_deg is None
               for d in plant.records[reverse_start:close_start])
    assert all(d.gripper_posture is GripperPosture.CLOSED and d.gripper_angles_deg is None
               for d in plant.records[close_start:-1])  # Search resumes its own gripper policy.
    first_turn = next(d for d in plant.records[close_start:] if d.angular_velocity_rad_s != 0.)
    assert first_turn.timestamp_ns >= closing.timestamp_ns + seq._gripper_full_travel_time_ns
    assert plant.latest is frozen_frame
    assert seq._d3_delivery is None and not seq._d3_attempted
    assert seq._transport_count == 2
    assert arrived.gripper_posture is GripperPosture.CLOSED


@pytest.mark.parametrize("cls", [BLUE, ORANGE])
def test_stale_or_missing_ground_observation_cannot_trigger(cls):
    seq = d3_sequence(classes=(ORANGE,))
    stamp = 1_000_000_000
    seq._record_pose_history(stamp, math.pi / 2, 0.)
    seq._latest_perception = snapshot(1, stamp,
        observation(1, stamp, GroundPoint(625, -265), target_class=cls))
    seq._update_tracker(stamp, seq._latest_perception)
    fresh = maybe_begin_d3_delivery(seq, stamp)
    assert fresh is not None
    seq._d3_delivery = None
    seq._d3_attempted = False
    assert maybe_begin_d3_delivery(seq, stamp + 2_000_000_000) is None
    seq._latest_perception = snapshot(2, stamp + 2_000_000_000,
        replace(observation(2, stamp + 2_000_000_000, GroundPoint(1, 1), target_class=cls),
                ground_point=None))
    seq._update_tracker(stamp + 2_000_000_000, seq._latest_perception)
    assert maybe_begin_d3_delivery(seq, stamp + 2_000_000_000) is None


def test_new_danger_on_remaining_approach_aborts_and_same_trip_does_not_retrigger(monkeypatch):
    seq = d3_sequence()
    seq._d3_delivery = D3DeliverySession(FieldPoint(-630, 1310), 0., 1)
    seq._d3_attempted = True
    seq._latest_perception = snapshot(1, 1)
    seq._safe_zone_phase = "forward_d2_line"
    seq._fallback_field_position = FieldPoint(-630, 1000)
    obj = GateObject(BLUE, FieldPoint(-600, 1350), 30)
    monkeypatch.setattr("rescue_vision.app.gate_clearance._objects", lambda *_: (obj,))
    monkeypatch.setattr("rescue_vision.app.d3_delivery._objects", lambda *_: (obj,))
    decision = seq.step(1, perception=seq._latest_perception, heading_rad=0., cumulative_distance_m=0.)
    assert decision.reason.startswith("d3_aborted_resume_transport:")
    assert seq._d3_delivery is None
    seq._safe_zone_calibration_pose = object()
    seq._safe_zone_phase = "align_d2_line"
    # The original entrance evidence reappears on a later frame; no retry loop.
    monkeypatch.setattr("rescue_vision.app.d3_delivery._objects",
        lambda *_: (GateObject(BLUE, FieldPoint(-165, 1040), 30),))
    seq._latest_perception = snapshot(2, 2_000_000_000)
    assert maybe_begin_d3_delivery(seq, 2_000_000_000) is None


@pytest.mark.parametrize("invalid", ["moving", "invalid_telemetry", "repeated_sample", "gap"])
def test_d3_exit_requires_real_stop_before_return_turn(invalid):
    from rescue_vision.motion.protocol import SensorFlags

    seq = d3_sequence()
    seq.state = MatchState.RETURN_BACKUP
    seq._return_phase = "stopping_after_exit"
    seq._safe_zone_phase = "idle"
    seq._d3_delivery = D3DeliverySession(FieldPoint(-630, 1310), 0., 1)
    seq._latest_heading_rad = 0.
    seq._latest_cumulative_distance_m = 1.
    for stamp in range(1_000_000_000, 1_400_000_000, 10_000_000):
        if invalid != "gap":
            seq.observe_grasp_motion(motion_sample(
                1_000_000_000 if invalid == "repeated_sample" else stamp,
                gyro=300000 if invalid == "moving" else 0,
                flags=SensorFlags(0) if invalid == "invalid_telemetry" else None))
        decision = seq._step_return_backup(stamp, 1.)
        assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.
        assert seq._d3_delivery.return_heading_rad is None
        assert decision.gripper_posture is GripperPosture.PARALLEL


def test_d3_approach_timeout_exits_and_does_not_restart_the_same_attempt(monkeypatch):
    seq = d3_sequence()
    seq._d3_delivery = D3DeliverySession(FieldPoint(-630, 1310), 0., 1)
    seq._d3_attempted = True
    seq._latest_heading_rad = 0.
    seq._latest_cumulative_distance_m = 0.
    start = 1_000_000_000
    seq._noncontact_motion(start, "safe_zone_d2_forward", target=.8, speed=.5)
    expired = start + round(seq._noncontact_budget_s * 1e9) + 1
    command = seq._noncontact_motion(expired, "safe_zone_d2_forward", target=.8, speed=.5)
    assert command.timed_out
    decision = seq._noncontact_decision(expired, command)
    assert decision.reason.startswith("d3_aborted_resume_transport:safe_zone_d2_forward:")
    assert seq._d3_delivery is None and seq._d3_attempted
    seq._safe_zone_calibration_pose = object()
    seq._safe_zone_phase = "align_d2_line"
    seq._latest_perception = snapshot(2, expired)
    monkeypatch.setattr("rescue_vision.app.d3_delivery._objects",
        lambda *_: (GateObject(BLUE, FieldPoint(-165, 1040), 30),))
    assert maybe_begin_d3_delivery(seq, expired) is None


@pytest.mark.parametrize("missing", ["heading", "odometry"])
def test_d3_return_refuses_missing_critical_control_state(missing):
    seq = d3_sequence()
    seq._d3_delivery = D3DeliverySession(FieldPoint(-630, 1310), 0., 1, return_heading_rad=0.)
    seq.state = MatchState.RETURN_BACKUP
    seq._safe_zone_phase = "idle"
    seq._return_phase = "d3_forward_search"
    seq._latest_heading_rad = None if missing == "heading" else 0.
    seq._latest_cumulative_distance_m = None if missing == "odometry" else 1.
    decision = seq._step_return_backup(1_000_000_000, seq._latest_cumulative_distance_m)
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.
    assert "critical_motion_pose_unavailable" in decision.reason
    assert "deadline_ns=" in decision.reason
    assert decision.gripper_posture is GripperPosture.CLOSED
