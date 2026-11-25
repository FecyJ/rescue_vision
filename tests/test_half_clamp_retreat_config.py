from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.config import load_runtime_config
from rescue_vision.app.near_gripper import half_clamped_adjustment
from test_half_clamped_cargo import half_observation
from test_near_gripper_control import G, B


@pytest.mark.parametrize("profile, distance_m", [("match", .04), ("jetson.match", .08)])
def test_profiles_configure_illegal_half_retreat(profile, distance_m):
    config = load_runtime_config(f"configs/runtime.{profile}.yaml")
    assert config.match.half_clamp_illegal_retreat_distance_m == distance_m


@pytest.mark.parametrize("distance", [None, .04, .12])
def test_retreat_distance_loads_and_reaches_match(tmp_path, distance):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    if distance is None:
        raw["match"].pop("half_clamp_illegal_retreat_distance_m")
    else:
        raw["match"]["half_clamp_illegal_retreat_distance_m"] = distance
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path)
    expected = .06 if distance is None else distance
    assert config.build_match_sequence().config.half_clamp_illegal_retreat_distance_m == expected
    assert half_clamped_adjustment(half_observation(200, (G,), B), first_delivery=False,
        capacity=3, illegal_retreat_distance_m=expected) == -expected


@pytest.mark.parametrize("distance", [0, -.01, float("nan"), float("inf")])
def test_retreat_distance_requires_positive_finite_metres(distance):
    config = load_runtime_config("configs/runtime.match.yaml").match
    with pytest.raises(ValueError, match="half_clamp_illegal_retreat_distance_m"):
        replace(config, half_clamp_illegal_retreat_distance_m=distance)
