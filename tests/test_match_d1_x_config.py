"""Independent D1 x settings preserve D2 and advance delayed transport routes."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from noncontact_support import MotionPlant
from rescue_vision.app.match import GripperPosture, MatchState, configure_match_team_color
from rescue_vision.config import load_runtime_config, MatchRuntimeConfig
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.localization import FieldPose2D, SafeZoneCornerLocalizer, normalize_angle
from rescue_vision.perception import SafeZoneColor, TargetClass
from rescue_vision.world import TeamColor
from test_match import make_sequence, runtime_config, safe_zone_snapshot_for_pose, start_sequence


@pytest.mark.parametrize("profile,half_width_mm", [
    ("match", 400), ("jetson.match", 200),
])
def test_runtime_profiles_set_requested_d1_x(profile: str, half_width_mm: float) -> None:
    config = load_runtime_config(f"configs/runtime.{profile}.yaml")
    assert config.match.safe_zone_d1_fallback_x_mm == 100
    assert config.match.safe_zone_d1_injured_x_mm == -100
    assert config.match.safe_zone_d1_calibration_x_half_width_mm == half_width_mm


@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize("classes", [
    (TargetClass.GREEN_SUPPLY,), (TargetClass.BLACK_CORE,),
    (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE), (TargetClass.ORANGE_INJURED,),
])
def test_production_d1_x_is_independent_of_d2_and_endpoint(team, classes) -> None:
    config = configure_match_team_color(load_runtime_config("configs/runtime.match.yaml"), team)
    seq = config.build_match_sequence()
    seq._transport_target_classes = classes
    side = -1 if team is TeamColor.BLUE else 1
    injured = classes == (TargetClass.ORANGE_INJURED,)
    d1_x = (-100 if injured else 100) * side
    endpoint = seq._safe_zone_transport_endpoint()
    assert seq._safe_zone_d1_target() == FieldPoint(d1_x, endpoint.y - 700 * side)
    assert seq._safe_zone_d1_target_for_offset(400) == FieldPoint(d1_x, endpoint.y - 400 * side)
    d2 = seq._safe_zone_d2_target()
    assert d2.x == endpoint.x
    seq.config = replace(seq.config, safe_zone_d1_fallback_x_mm=83,
                         safe_zone_d1_injured_x_mm=-57)
    assert seq._safe_zone_d1_target().x == (-57 if injured else 83)
    assert seq._safe_zone_d1_target().y == 415 * side
    assert seq._safe_zone_transport_endpoint() == endpoint
    assert seq._safe_zone_d2_target() == d2
    assert seq._safe_zone_final_target_y_mm() == 1115 * side


def test_yaml_loads_independent_d1_x_and_mirrors_it_once(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"].update(safe_zone_d1_fallback_x_mm=91, safe_zone_d1_injured_x_mm=0,
                        safe_zone_d1_calibration_x_half_width_mm=135)
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    red = load_runtime_config(path)
    assert red.match.safe_zone_d1_fallback_x_mm == 91
    assert red.match.safe_zone_d1_injured_x_mm == 0
    blue = configure_match_team_color(red, TeamColor.BLUE)
    assert blue.match.safe_zone_d1_fallback_x_mm == -91
    assert blue.match.safe_zone_d1_injured_x_mm == 0
    assert blue.match.safe_zone_d1_calibration_x_half_width_mm == 135
    assert configure_match_team_color(blue, TeamColor.BLUE) == blue
    assert configure_match_team_color(blue, TeamColor.RED) == red


def test_omitted_d1_x_defaults_to_negated_endpoint(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"].pop("safe_zone_d1_fallback_x_mm")
    raw["match"].pop("safe_zone_d1_injured_x_mm")
    raw["match"].pop("safe_zone_d1_calibration_x_half_width_mm")
    raw["match"]["safe_zone_fallback_target_field_mm"][0] = -203
    raw["match"]["safe_zone_injured_target_field_mm"][0] = 147
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path)
    assert config.match.safe_zone_d1_fallback_x_mm == 203
    assert config.match.safe_zone_d1_injured_x_mm == -147
    assert config.match.safe_zone_d1_calibration_x_half_width_mm == 200


@pytest.mark.parametrize("key", [
    "safe_zone_d1_fallback_x_mm", "safe_zone_d1_injured_x_mm", "safe_zone_d1_calibration_x_half_width_mm",
])
@pytest.mark.parametrize("value", [True, None, "170", float("nan"), float("inf")])
def test_invalid_d1_x_is_rejected_in_yaml_and_runtime(tmp_path, key, value) -> None:
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"][key] = value
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=key):
        load_runtime_config(path)
    with pytest.raises(ValueError, match=key):
        MatchRuntimeConfig(enabled=True, **{key: value})


@pytest.mark.parametrize("x_error_mm", [-11, -10, 10, 11])
def test_d1_calibration_x_range_is_centered_on_selected_waypoint(x_error_mm):
    cfg = runtime_config(safe_zone_d1_fallback_x_mm=100, safe_zone_d1_calibration_x_half_width_mm=10)
    d1_y = cfg.safe_zone_fallback_target_field.y - cfg.safe_zone_calibration_start_offset_mm
    seq = make_sequence(config=cfg, initial_field_position=FieldPoint(100 + x_error_mm, d1_y))
    start_sequence(seq)
    decision = seq._start_safe_zone_transport(10, transport_opened=False,
        posture=GripperPosture.CLOSED, reason="grasp_complete")
    if abs(x_error_mm) <= 10:
        assert decision.state is MatchState.TRANSPORT_RELEASE
        assert seq.safe_zone_route_phase == "stopping_before_calibration"
        return
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert decision.reason.startswith("gripper_closed_d1_x_outside_calibration_range")
    plant = MotionPlant(seq, heading=0.0 if x_error_mm < 0 else math.pi)
    assert plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=1).state is MatchState.TRANSPORT_FORWARD


@pytest.mark.parametrize("dt,delay,period", [(0.005, 0.3, 0.25), (0.01, 0.6, 0.4)])
@pytest.mark.parametrize("injured", [False, True])
@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize("starts_in_y_band", [False, True])
def test_swapped_d1_route_advances_then_targets_original_d2(dt, delay, period, injured, team, starts_in_y_band) -> None:
    config = runtime_config(
        safe_zone_fallback_target_field=FieldPoint(-170, 1115),
        safe_zone_injured_target_field=FieldPoint(170, 1115),
        safe_zone_d1_fallback_x_mm=100, safe_zone_d1_injured_x_mm=-100,
        safe_zone_calibration_min_offset_mm=400, safe_zone_calibration_start_offset_mm=700,
        safe_zone_open_offset_mm=200, safe_zone_grab_to_d1_speed_m_s=0.7,
        safe_zone_d1_to_d2_speed_m_s=0.5, safe_zone_fallback_max_angular_velocity_rad_s=1.0,
        safe_zone_keypoint_reobserve_timeout_s=1.2, safe_zone_calibration_confirmation_frames=1,
    )
    side = -1 if team is TeamColor.BLUE else 1
    config = replace(config,
        safe_zone_fallback_target_field=FieldPoint(-170 * side, 1115 * side),
        safe_zone_injured_target_field=FieldPoint(170 * side, 1115 * side),
        safe_zone_d1_fallback_x_mm=100 * side, safe_zone_d1_injured_x_mm=-100 * side)
    # The blue supply case starts at the logged 15:50 pose before D1 correction.
    position = FieldPoint(905.3 * side, 412.4 * side) if starts_in_y_band else FieldPoint(0, 0)
    seq = make_sequence(config=config, initial_field_position=position, team_color=team)
    seq._safe_zone_corner_localizer = SafeZoneCornerLocalizer(
        seq._breakup_static_map,
        replace(seq._safe_zone_corner_localizer.config, max_observation_age_ms=1000),
    )
    start_sequence(seq)
    seq._transport_target_classes = ((TargetClass.ORANGE_INJURED,) if injured
                                     else (TargetClass.GREEN_SUPPLY,))
    decision = seq._start_safe_zone_transport(10, transport_opened=False,
        posture=GripperPosture.CLOSED, reason="grasp_complete")
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    if starts_in_y_band:
        assert decision.reason.startswith("gripper_closed_d1_x_outside_calibration_range")
    def delayed_zone(frame, capture, pose):
        if team is TeamColor.BLUE:
            pose = FieldPose2D(FieldPoint(-pose.position.x, -pose.position.y),
                               normalize_angle(pose.heading_rad + math.pi))
        snap = safe_zone_snapshot_for_pose(frame, capture, pose)
        zone = snap.field_features.safe_zones[0]
        zone = replace(zone, physical_color=SafeZoneColor(team.value))
        # The unused peripheral corner flickers while the K0/K1 core persists.
        if frame % 2:
            zone = replace(zone, image_right_landmark=replace(zone.image_right_landmark,
                           ground=None, undistorted=None, confidence=0))
        return replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))

    plant = MotionPlant(seq, heading=side * math.pi / 2, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=delayed_zone)
    decision = plant.until(lambda d: d.reason.startswith("noncontact=safe_zone_d1_forward"), seconds=5)
    assert decision.linear_velocity_m_s > 0
    d1_x = (-100 if injured else 100) * side
    expected_heading = math.atan2(415 * side - position.y, d1_x - position.x)
    assert seq._d1_line_heading_rad == pytest.approx(expected_heading, abs=0.03)
    plant.until(lambda d: seq.safe_zone_calibration_pose is not None, seconds=8)
    assert seq._safe_zone_phase == "align_d2_line"
    d1_landing = seq._safe_zone_calibration_prior.position
    assert abs(d1_landing.x - d1_x) <= config.safe_zone_d1_calibration_x_half_width_mm
    assert 395 <= side * d1_landing.y <= 735
    decision = plant.until(lambda d: d.reason.startswith("noncontact=safe_zone_d2_forward"), seconds=8)
    assert decision.linear_velocity_m_s > 0
    d2_x = (170 if injured else -170) * side
    assert seq._safe_zone_d2_target() == FieldPoint(d2_x, 915 * side)
    dx = d2_x - seq._d2_line_start_position.x
    dy = 915 * side - seq._d2_line_start_position.y
    assert seq._d2_line_heading_rad == pytest.approx(math.atan2(dy, dx), abs=0.03)
