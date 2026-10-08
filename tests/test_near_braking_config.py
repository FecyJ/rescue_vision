"""YAML braking prediction reaches each production pickup and changes retreat speed."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState
from rescue_vision.app.match import MatchSequence
from rescue_vision.app.match_cc import MatchCCSequence
from rescue_vision.app.match_nb import MatchNBSequence
from rescue_vision.app.match_strategy import MatchSequence as StrategySequence
from rescue_vision.config import load_runtime_config


@pytest.mark.parametrize("profile", ["runtime.match.yaml", "runtime.match_nb.yaml",
    "runtime.cc.yaml", "runtime.strategy.yaml", "runtime.example.yaml"])
def test_runtime_profiles_preserve_default_braking_prediction(profile):
    config = load_runtime_config(Path("configs") / profile)
    assert config.near_field_grasp.braking_deceleration_m_s2 == 0.5


@pytest.mark.parametrize("profile,factory", [
    ("runtime.match.yaml", MatchSequence),
    ("runtime.match_nb.yaml", MatchNBSequence),
    ("runtime.cc.yaml", MatchCCSequence),
    ("runtime.strategy.yaml", StrategySequence),
])
@pytest.mark.parametrize("prediction,actual,expected", [(0.5, 4.0, 0.5), (2.0, 4.0, 2.0), (4.0, 2.0, 2.0)])
def test_yaml_braking_prediction_reaches_pickup_and_respects_motion_limit(
    tmp_path, profile, factory, prediction, actual, expected,
):
    raw = yaml.safe_load((Path("configs") / profile).read_text(encoding="utf-8"))
    raw["near_field_grasp"]["braking_deceleration_m_s2"] = prediction
    raw["motion"]["max_linear_deceleration_m_s2"] = actual
    for field in ("intrinsics_path", "ground_mapping_path"):
        raw["geometry"][field] = str((Path("configs") / raw["geometry"][field]).resolve())
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_runtime_config(path)
    sequence = factory.from_app_config(config)
    pickup = (sequence._strategy_saved_near_field_pickup
              if factory is StrategySequence else sequence._near_field_pickup)
    assert pickup.deceleration_m_s2 == expected


def test_omitted_braking_prediction_keeps_default(tmp_path):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    raw["near_field_grasp"].pop("braking_deceleration_m_s2")
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_runtime_config(path)
    assert config.near_field_grasp.braking_deceleration_m_s2 == 0.5
    assert config.build_match_sequence()._near_field_pickup.deceleration_m_s2 == 0.5


@pytest.mark.parametrize("invalid", [0.0, -1.0, float("inf"), float("nan"), True, None])
def test_yaml_braking_prediction_requires_finite_positive_number(tmp_path, invalid):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    raw["near_field_grasp"]["braking_deceleration_m_s2"] = invalid
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="braking_deceleration_m_s2"):
        load_runtime_config(path)


@pytest.mark.parametrize("poll_ns", [5_000_000, 10_000_000])
def test_larger_prediction_allows_faster_retreat_before_terminal_zone(poll_ns):
    config = load_runtime_config("configs/runtime.match.yaml")
    speeds = []
    for prediction in (0.5, 2.0):
        configured = replace(config,
            motion=replace(config.motion, max_linear_deceleration_m_s2=4.0),
            match=replace(config.match, green_approach_speed_m_s=0.6,
                          pickup_cruise_speed_scale=1.5, pickup_terminal_speed_gain_s_inv=4.0),
            near_field_grasp=replace(config.near_field_grasp, braking_deceleration_m_s2=prediction))
        pickup = configured.build_match_sequence()._near_field_pickup
        pickup.state = GripperWidthPickupState.OPENING_RETREAT
        pickup._distance_start = 0.0
        pickup._forward_heading_rad = 0.0
        pickup.retreat_distance_m = 0.20
        moving = pickup.step(poll_ns, None, cumulative_distance_m=0.0, heading_rad=0.0)
        assert moving.state is GripperWidthPickupState.OPENING_RETREAT
        assert moving.linear_velocity_m_s < 0.0
        assert moving.gripper_angles_deg == pickup.closed_angles
        speeds.append(abs(moving.linear_velocity_m_s))
    assert speeds[1] > speeds[0]
    assert speeds[1] <= 0.6 * 1.5
