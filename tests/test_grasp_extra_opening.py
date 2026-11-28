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


@pytest.mark.parametrize(
    ("x", "y", "right_y", "left_y", "greedy", "final_x", "opening_mm", "left_tip_y"),
    [
        pytest.param(394.12, -1.06, -20.61, 3.05, True, 75.2, 79.93, 38.86, id="1550-frame-1569"),
        pytest.param(429.98, 9.72, -9.69, 19.02, False, 105.8, 79.82, 50.06, id="1811-frame-3285"),
        pytest.param(300.0, 0.0, -35.0, 5.0, False, 105.8, 92.28, 39.97, id="one-sided-mask"),
    ],
)
def test_opening_covers_an_incomplete_black_footprint(
    x, y, right_y, left_y, greedy, final_x, opening_mm, left_tip_y,
):
    config = load_runtime_config("configs/runtime.match.yaml")
    gripper = config.motion.gripper
    planner = NearFieldGraspSelector(
        config.near_field_grasp, projector(),
        GripperKinematics(max_inward_angle_deg=gripper.max_inward_angle_deg),
        open_servo_angles_deg=(gripper.open_left_angle_deg, gripper.open_right_angle_deg),
        closed_servo_angles_deg=(gripper.closed_left_angle_deg, gripper.closed_right_angle_deg),
        # These measured November frames contain the first-stage tetrahedron.
        target_geometry=physical_geometry_config(),
    )
    item = target(x=x, y=y, cls=BLACK)
    assert item.envelope is not None
    # Logged jaw angles recover the lateral edges. K0.y comes from adjacent saved frames.
    item = replace(item, envelope=replace(item.envelope, corners=tuple(
        GroundPoint(point.x, right_y if point.y < y else left_y)
        for point in item.envelope.corners
    )))
    policy = replace(planner.default_policy, target_final_x_mm=(
        config.near_field_grasp.greedy_target_final_x_mm if greedy else None
    ))
    plan = planner.select((item,), policy=policy).plan
    assert plan is not None
    assert plan.alignment_angle_rad == 0.0
    assert plan.forward_distance_mm == pytest.approx(x - final_x)
    assert plan.opening_width_mm == pytest.approx(opening_mm, abs=0.05)
    left_tip = planner.kinematics.left_tip_position(
        gripper.closed_left_angle_deg - plan.opening_servo_angles_deg[0],
    )
    assert left_tip.y == pytest.approx(left_tip_y, abs=0.05)
    assert min(point.y for point in plan.bounds) <= right_y


def test_corrected_opening_rejects_danger_on_the_wider_side():
    planner = selector(extra_open_deg=7.0, corridor_lateral_margin_mm=1.0)
    item = target(x=429.98, y=9.72, cls=BLACK, width=28.7)
    danger = target(2, x=440.0, y=48.0, cls=BLUE)

    assert planner.select((item,)).plan is not None
    selection = planner.select((item, danger))
    assert selection.plan is None
    assert "blocked_target:2:blue_danger" in selection.rejections


@pytest.mark.parametrize("profile", ["match", "jetson.match"])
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


@pytest.mark.parametrize("removed_key", ["black_grasp_servo_offset_deg", "single_black_extra_open_deg"])
def test_retired_black_opening_keys_are_rejected(tmp_path, removed_key):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["near_field_grasp"][removed_key] = 5.0
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))

    with pytest.raises(ValueError, match=f"Unknown keys.*{removed_key}"):
        load_runtime_config(path)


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
