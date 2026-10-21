"""Orange pickups add 20 mm to the previous physically checked stroke."""
from __future__ import annotations

import pytest

from rescue_vision.app.breakup_planner import physical_radii
from rescue_vision.app.near_field_grasp import NearFieldGraspPolicy
from rescue_vision.config import load_runtime_config
from test_near_field_grasp import BLUE, ORANGE, selector, target


@pytest.mark.parametrize('previous_endpoint', [112., 128.])
@pytest.mark.parametrize('depth', [30., 60., 120.])
def test_orange_adds_two_centimetres_to_actual_stroke_and_full_sweep(previous_endpoint, depth):
    item = target(x=300., cls=ORANGE, depth=depth)
    previous = selector(orange_target_final_x_mm=previous_endpoint)
    current = selector()
    before = previous.select((item,)).plan
    after = current.select((item,)).plan
    assert before is not None and after is not None
    assert previous.candidate_geometry(item).target_final_x_mm == pytest.approx(108.77864045)
    assert current.candidate_geometry(item).target_final_x_mm == pytest.approx(88.8)
    assert after.forward_distance_mm - before.forward_distance_mm == pytest.approx(20., abs=.05)
    assert after.forward_distance_mm == pytest.approx(211.2)
    assert max(p.x for p in after.regions[0]) - max(p.x for p in before.regions[0]) == pytest.approx(20., abs=.05)
    assert after.opening_servo_angles_deg == before.opening_servo_angles_deg


@pytest.mark.parametrize('path', ['configs/runtime.match.yaml', 'configs/runtime.match_nb.yaml',
                                 'configs/runtime.strategy.yaml', 'configs/runtime.example.yaml'])
def test_orange_endpoint_is_loaded_from_current_runtime_configs(path):
    config = load_runtime_config(path)
    assert config.near_field_grasp.orange_target_final_x_mm == 88.8


def test_added_orange_stroke_respects_maximum_distance():
    item = target(x=300., cls=ORANGE)
    previous = selector(orange_target_final_x_mm=128., max_forward_distance_mm=200.)
    current = selector(max_forward_distance_mm=200.)
    assert previous.select((item,)).plan is not None
    result = current.select((item,))
    assert result.plan is None
    assert 'forward_distance_exceeded' in result.rejections


def test_blue_entity_in_added_orange_sweep_prevents_commit():
    policy = NearFieldGraspPolicy(frozenset((ORANGE,)), 1, obstacle_extent_required=True)
    item = target(x=300., cls=ORANGE)
    previous = selector(orange_target_final_x_mm=128.)
    plan = previous.select((item,), policy=policy).plan
    assert plan is not None
    radius = physical_radii(previous.target_geometry.blue_danger)[1]
    danger = target(2, x=max(p.x for p in plan.regions[0]) + radius + 5., cls=BLUE)
    assert previous.select((item, danger), policy=policy).plan is not None
    result = selector().select((item, danger), policy=policy)
    assert result.plan is None
    assert 'blocked_target:2:blue_danger' in result.rejections
