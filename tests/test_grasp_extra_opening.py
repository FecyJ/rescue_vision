from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.near_field_grasp import NearFieldGraspSelector
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_field_grasp import NearFieldGraspConfig
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.motion import GripperKinematics
from test_gripper_width_sequence import prep, sequence
from test_near_field_grasp import BLACK, BLUE, GREEN, ORANGE, physical_geometry_config, projector, selector, target


@pytest.mark.parametrize("classes", [(BLACK,), (GREEN,), (ORANGE,), (GREEN, BLACK), (BLACK, BLACK)])
def test_all_target_groups_open_both_jaws_outward(classes):
    items = tuple(
        target(i=i + 1, y=(i - 0.5 * (len(classes) - 1)) * 50, cls=cls)
        for i, cls in enumerate(classes)
    )
    baseline = selector().select(items).plan
    widened = selector(extra_open_deg=7.0).select(items).plan
    assert baseline is not None and widened is not None
    assert widened.member_ids == baseline.member_ids
    left, right = baseline.opening_servo_angles_deg
    assert widened.opening_servo_angles_deg == pytest.approx((left - 7, right + 7))
    assert widened.opening_width_mm > baseline.opening_width_mm
    assert widened.forward_distance_mm == baseline.forward_distance_mm


def test_added_opening_stops_at_the_calibrated_open_angles():
    grasp_selector = NearFieldGraspSelector(
        NearFieldGraspConfig(extra_open_deg=90.0),
        projector(),
        GripperKinematics(),
        open_servo_angles_deg=(18, 162),
        closed_servo_angles_deg=(90, 90),
        target_geometry=physical_geometry_config(),
    )
    plan = grasp_selector.select((target(),)).plan
    assert plan is not None
    assert plan.opening_servo_angles_deg == (18, 162)
    assert plan.opening_width_mm == pytest.approx(plan.maximum_opening_mm)


@pytest.mark.parametrize("profile", ["match", "jetson.match", "strategy", "example"])
def test_profiles_enable_seven_degrees_of_extra_opening(profile):
    config = load_runtime_config(f"configs/runtime.{profile}.yaml")
    assert config.near_field_grasp.extra_open_deg == 7


@pytest.mark.parametrize("extra", [None, 0, 9])
def test_yaml_extra_opening_loads_default_or_explicit_value(tmp_path, extra):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    if extra is None:
        raw["near_field_grasp"].pop("extra_open_deg")
    else:
        raw["near_field_grasp"]["extra_open_deg"] = extra
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert load_runtime_config(path).near_field_grasp.extra_open_deg == (7 if extra is None else extra)


@pytest.mark.parametrize("explicit,expected", [(None, 7.0), (2.0, 2.0)])
def test_legacy_opening_keys_do_not_override_the_new_default(tmp_path, explicit, expected):
    raw = yaml.safe_load(Path("configs/runtime.example.yaml").read_text())
    raw["near_field_grasp"] = {
        "black_grasp_servo_offset_deg": 5.0,
        "single_black_extra_open_deg": 6.0,
    }
    if explicit is not None:
        raw["near_field_grasp"]["extra_open_deg"] = explicit
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert load_runtime_config(path).near_field_grasp.extra_open_deg == expected


@pytest.mark.parametrize("extra", [-1, float("nan"), float("inf")])
def test_extra_opening_requires_finite_nonnegative_degrees(extra):
    with pytest.raises(ValueError, match="extra_open_deg"):
        NearFieldGraspConfig(extra_open_deg=extra)


def test_opening_sweep_uses_actual_added_angle_for_new_left_neighbor():
    item = target()
    baseline = selector().select((item,)).plan
    widened = selector(extra_open_deg=7.0).select((item,)).plan
    assert baseline is not None and widened is not None
    pickup = sequence()
    old_angles = baseline.opening_servo_angles_deg
    new_angles = widened.opening_servo_angles_deg
    jaws = GripperKinematics()
    # Find a neighbor whose physical disk intersects only the wider sweep.
    radius = pickup._opening_sweep_threshold_mm(target(2, cls=GREEN))
    candidates = (GroundPoint(x, y) for x in range(70, 151, 2) for y in range(20, 151, 2))
    point = next(
        p for p in candidates
        if jaws.opening_sweep_distance_mm(
            p, left_relative_angle_deg=90 - old_angles[0], right_relative_angle_deg=old_angles[1] - 90,
        ) > radius
        and jaws.opening_sweep_distance_mm(
            p, left_relative_angle_deg=90 - new_angles[0], right_relative_angle_deg=new_angles[1] - 90,
        ) <= radius
    )
    neighbor = target(2, x=point.x, y=point.y, cls=GREEN)
    assert 2 not in pickup.opening_sweep_target_ids(
        replace(prep(baseline), targets=(item, neighbor))
    )
    assert 2 in pickup.opening_sweep_target_ids(
        replace(prep(widened), targets=(item, neighbor))
    )


def test_forward_corridor_accounts_for_danger_in_the_added_width():
    item = target()
    danger = target(2, x=390.0, y=36.0, cls=BLUE)
    baseline = selector()
    widened = selector(extra_open_deg=7.0)
    assert baseline.select((item, danger)).plan is not None
    assert widened.select((item, danger)).plan is None
    clear_plan = widened.select((item,)).plan
    assert clear_plan is not None
    assert widened.recheck(clear_plan, (item, danger), progress_mm=0.0) == "new_sweep_obstacle:2:blue_danger"
