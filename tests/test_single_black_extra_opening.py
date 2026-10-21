from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_field_grasp import NearFieldGraspConfig
from rescue_vision.motion import GripperKinematics
from rescue_vision.geometry.types import GroundPoint
from test_gripper_width_sequence import sequence, prep
from test_near_field_grasp import selector, target, BLACK, GREEN, ORANGE


@pytest.mark.parametrize("classes", [(BLACK,), (GREEN,), (ORANGE,), (GREEN, BLACK), (BLACK, BLACK)])
def test_only_single_black_gets_four_degrees_outward_on_both_jaws(classes):
    plan = selector().select(tuple(target(i=i+1, y=(i-.5*(len(classes)-1))*50, cls=cls)
                                  for i, cls in enumerate(classes))).plan
    assert plan is not None
    baseline = sequence(single_black_extra_open_deg=0).grasp_angles_for_plan(plan)
    angles = sequence().grasp_angles_for_plan(plan)
    if classes == (BLACK,):
        assert angles == pytest.approx((baseline[0]-4, baseline[1]+4))
        jaws = GripperKinematics()
        assert jaws.left_tip_position(90-angles[0]).y > jaws.left_tip_position(90-baseline[0]).y
        assert jaws.right_tip_position(angles[1]-90).y < jaws.right_tip_position(baseline[1]-90).y
    else:
        assert angles == baseline


@pytest.mark.parametrize("geometric_angles,expected", [((0, 180), (1, 180)), ((1, 179), (2, 180))])
def test_added_opening_uses_only_remaining_servo_travel(geometric_angles, expected):
    plan = selector().select((target(cls=BLACK),)).plan
    plan = replace(plan, opening_servo_angles_deg=geometric_angles)
    assert sequence().grasp_angles_for_plan(plan) == expected


@pytest.mark.parametrize("profile", ["match", "match_nb", "strategy", "example"])
def test_profiles_enable_four_degrees_of_single_black_opening(profile):
    config = load_runtime_config(f"configs/runtime.{profile}.yaml")
    assert config.near_field_grasp.single_black_extra_open_deg == 4
    if config.match.enabled:
        assert config.build_match_sequence()._near_field_pickup.single_black_extra_open_deg == 4


@pytest.mark.parametrize("extra", [None, 0, 7])
def test_yaml_extra_opening_loads_default_or_explicit_value(tmp_path, extra):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    if extra is None:
        raw["near_field_grasp"].pop("single_black_extra_open_deg")
    else:
        raw["near_field_grasp"]["single_black_extra_open_deg"] = extra
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path)
    assert config.build_match_sequence()._near_field_pickup.single_black_extra_open_deg == (4 if extra is None else extra)


@pytest.mark.parametrize("extra", [-1, float("nan"), float("inf")])
def test_extra_opening_requires_finite_nonnegative_degrees(extra):
    with pytest.raises(ValueError, match="single_black_extra_open_deg"):
        NearFieldGraspConfig(single_black_extra_open_deg=extra)


def test_opening_sweep_uses_actual_added_angle_for_new_left_neighbor():
    plan = selector().select((target(cls=BLACK),)).plan
    assert plan is not None
    baseline = sequence(single_black_extra_open_deg=0)
    widened = sequence()
    old_angles = baseline.grasp_angles_for_plan(plan)
    new_angles = widened.grasp_angles_for_plan(plan)
    jaws = GripperKinematics()
    # Search a small deterministic geometric grid for an object just beyond
    # the old sweep. Its physical disk must enter the new, wider left sweep.
    radius = widened._opening_sweep_threshold_mm(target(2, cls=GREEN))
    candidates = (GroundPoint(x, y) for x in range(70, 151, 2) for y in range(20, 151, 2))
    point = next(p for p in candidates
                 if jaws.opening_sweep_distance_mm(p, left_relative_angle_deg=90-old_angles[0],
                     right_relative_angle_deg=old_angles[1]-90) > radius
                 and jaws.opening_sweep_distance_mm(p, left_relative_angle_deg=90-new_angles[0],
                     right_relative_angle_deg=new_angles[1]-90) <= radius)
    neighbor = target(2, x=point.x, y=point.y, cls=GREEN)
    preparation = replace(prep(plan), targets=plan.members+(neighbor,))
    assert 2 not in baseline.opening_sweep_target_ids(preparation)
    assert 2 in widened.opening_sweep_target_ids(preparation)
