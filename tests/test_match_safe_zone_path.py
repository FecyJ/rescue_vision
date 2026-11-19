from __future__ import annotations

from pathlib import Path
import math

import pytest
import yaml

from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint


@pytest.mark.parametrize("margin,blocked", [(None, True), (170, True), (0, False)])
def test_safe_zone_path_margin_loads_and_controls_vehicle_path(tmp_path, margin, blocked):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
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


@pytest.mark.parametrize("margin", [-1, True, float("inf"), "170"])
def test_safe_zone_path_margin_requires_nonnegative_finite_mm(tmp_path, margin):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"]["safe_zone_path_margin_mm"] = margin
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))

    with pytest.raises(ValueError, match="match.safe_zone_path_margin_mm"):
        load_runtime_config(path)
