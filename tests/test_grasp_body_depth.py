"""A checked grasp must gather the configured body, not just its bottom centre."""
from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.breakup_planner import physical_radii
from rescue_vision.app.near_field_grasp import NearFieldGraspPolicy
from test_near_field_grasp import BLACK, BLUE, GREEN, ORANGE, selector, target


@pytest.mark.parametrize("depth", [30., 80., 180.])
def test_longitudinal_orange_body_fits_closed_tips_regardless_of_top_projection(depth):
    planner = selector(orange_target_final_x_mm=128.)
    item = target(x=450., cls=ORANGE, depth=depth)
    plan = planner.select((item,)).plan
    assert plan is not None
    final_k0 = 450. - plan.forward_distance_mm
    # Even the long-axis front of the 80 x 40 mm body fits inside the tips.
    assert final_k0 + 40. < planner.kinematics.left_tip_position(0).x - 4.
    assert final_k0 == pytest.approx(108.77864045)
    assert planner.candidate_geometry(item).target_final_x_mm == pytest.approx(final_k0)


@pytest.mark.parametrize("classes", [(GREEN,), (BLACK,), (GREEN, GREEN), (GREEN, BLACK)])
@pytest.mark.parametrize("endpoint", [162., 128.])
def test_every_supply_body_fits_closed_tips_on_normal_and_supplementary_strokes(classes, endpoint):
    planner = selector(target_final_x_mm=162.)
    members = tuple(target(i + 1, x=300. - i * 10., y=(i - (len(classes)-1)/2)*60., cls=cls)
                    for i, cls in enumerate(classes))
    policy = NearFieldGraspPolicy(frozenset((GREEN, BLACK)), 3, target_final_x_mm=endpoint)
    plan = planner.select(members, policy=policy).plan
    assert plan is not None
    for member in plan.members:
        p = member.observation.ground_point
        rotated_x = p.x*math.cos(plan.alignment_angle_rad) + p.y*math.sin(plan.alignment_angle_rad)
        radius = physical_radii(planner.target_geometry.geometry_for(member.observation.target_class))[1]
        assert rotated_x - plan.forward_distance_mm + radius <= 153.5 + 1e-9
    if len(members) == 1:
        assert max(p.x for p in plan.regions[0]) == pytest.approx(
            planner.candidate_geometry(members[0], policy=policy).corridor_end_x_mm
        )


def test_body_depth_uses_configured_dimensions_and_mechanical_reach():
    planner = selector(orange_target_final_x_mm=128.)
    planner.kinematics = replace(planner.kinematics, tip_offset_x_mm=115.)
    planner.target_geometry = replace(planner.target_geometry,
        orange_injured=replace(planner.target_geometry.orange_injured, length_mm=100.))
    plan = planner.select((target(x=300., cls=ORANGE),)).plan
    assert plan is not None
    assert 300. - plan.forward_distance_mm + math.hypot(100., 40.)/2 == pytest.approx(163.5)


def test_added_orange_stroke_is_in_full_sweep_and_maximum_distance_checks():
    item = target(x=300., cls=ORANGE)
    planner = selector(orange_target_final_x_mm=128., max_forward_distance_mm=180.)
    rejected = planner.select((item,))
    assert rejected.plan is None
    assert "forward_distance_exceeded" in rejected.rejections
    assert planner.candidate_geometry(item).forward_distance_mm > 180.

    planner = selector(orange_target_final_x_mm=128.)
    diagnostic = planner.candidate_geometry(item)
    plan = planner.select((item,)).plan
    assert plan is not None
    tips = planner._gripper_tips(plan.opening_servo_angles_deg)
    old_front = planner._sweep_end_x_mm(tips, 300. - 128.)
    # A danger centre in just the newly added stroke must prevent the plan.
    danger = target(2, x=old_front + 8., cls=BLUE)
    result = planner.select((item, danger))
    assert result.plan is None
    assert "blocked_target:2:blue_danger" in result.rejections


@pytest.mark.parametrize(
    "target_extra,planned_extra,expected",
    [(0., 0., 191.22135955), (10., 0., 191.22135955), (0., 10., 201.22135955), (30., 10., 212.)],
)
def test_forward_extras_apply_on_their_own_side_of_body_geometry(target_extra, planned_extra, expected):
    planner = selector(
        orange_target_final_x_mm=128.,
        target_forward_extra_mm=target_extra,
        planned_forward_extra_mm=planned_extra,
    )
    item = target(x=300., cls=ORANGE)
    plan = planner.select((item,), align=False).plan
    geometry = planner.candidate_geometry(item)

    assert plan is not None
    assert plan.forward_distance_mm == pytest.approx(expected)
    assert geometry.target_final_x_mm == pytest.approx(300. - expected)
    assert max(point.x for point in plan.regions[0]) == pytest.approx(geometry.corridor_end_x_mm)


@pytest.mark.parametrize("increment", ["target_forward_extra_mm", "planned_forward_extra_mm"])
def test_forward_extra_updates_sweep_and_maximum_stroke(increment):
    item = target(x=300., cls=ORANGE)
    baseline = selector().candidate_geometry(item)
    danger = target(2, x=baseline.corridor_end_x_mm + 15., cls=BLUE)
    assert selector().select((item, danger), align=False).plan is not None

    adjusted = selector(**{increment: 30.})
    result = adjusted.select((item, danger), align=False)
    assert result.plan is None
    assert "blocked_target:2:blue_danger" in result.rejections

    limited = selector(max_forward_distance_mm=baseline.forward_distance_mm + 15., **{increment: 30.})
    result = limited.select((item,), align=False)
    assert result.plan is None
    assert "forward_distance_exceeded" in result.rejections
