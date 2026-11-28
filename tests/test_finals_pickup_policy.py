from __future__ import annotations

from dataclasses import replace

import pytest
import yaml

from rescue_vision.app.near_gripper import observe_near_cargo
from rescue_vision.config import load_runtime_config
from test_match import snapshot
from test_match_near_field import _sequence
from test_near_field_grasp import BLACK, BLUE, GREEN, ORANGE, selector, target
from test_near_gripper_control import near


def test_formal_profile_transports_one_and_skips_black_candidates():
    flow = load_runtime_config("configs/runtime.match.yaml").build_match_sequence()
    assert flow.near_field_policy.allowed_classes == {GREEN}
    flow._transport_count = 1
    assert flow.near_field_policy.allowed_classes == {GREEN, ORANGE}
    assert flow.near_field_policy.max_targets == 1
    flow._transport_target_classes = (GREEN,)
    assert not flow._can_greedy_pickup()
    flow._transport_target_classes = (GREEN, BLACK)
    assert not flow._cargo_is_legal()


@pytest.mark.parametrize("collect_black_core", [False, True])
def test_black_switch_controls_far_selection_and_near_planning(collect_black_core, tmp_path):
    path = tmp_path / "match.yaml"
    with open("configs/runtime.match.yaml") as source:
        raw = yaml.safe_load(source)
    raw["near_field_grasp"]["collect_black_core"] = collect_black_core
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path).near_field_grasp

    flow = _sequence(transports=1)
    flow._near_field_grasp_config = config
    black = target(cls=BLACK, x=340, width=80)
    flow._record_pose_history(0, 0., 0.)
    tracked, = flow._tracker.update(0, (black.observation,))
    flow._latest_perception = snapshot(0, 0, black.observation)
    assert flow._has_searchable_collectible_information() is collect_black_core
    assert flow._find_approach_seed(0) is (tracked if collect_black_core else None)

    planner = selector(max_targets=config.max_targets, collect_black_core=config.collect_black_core)
    plan = planner.select((black,), align=False).plan
    assert (plan is not None) is collect_black_core
    if plan is not None:
        assert plan.member_ids == (black.track_id,)


def test_single_pickup_excludes_extra_members_but_keeps_black_and_blue_sweeps():
    planner = selector(max_targets=1, collect_black_core=False)
    green = target()
    second = target(2, y=90)
    plan = planner.select((green, second)).plan
    assert plan is not None and len(plan.members) == 1
    assert planner.select((green, second), locked_ids=(1, 2)).plan is None
    for kind in (BLACK, BLUE):
        blocker = target(2, x=200, cls=kind)
        result = planner.select((green, blocker), locked_ids=(1,), align=False)
        assert result.plan is None
        assert f"blocked_target:2:{kind.value}" in result.rejections


def test_single_pickup_still_detects_extra_black_in_cargo():
    flow = _sequence(transports=1)
    flow._near_field_grasp_config = replace(
        flow._near_field_grasp_config, max_targets=1, collect_black_core=False,
    )
    flow._transport_target_classes = (GREEN,)
    cargo = observe_near_cargo(near(1000, (GREEN, BLACK)))
    assert flow._near_cargo_interrupt_reason(cargo) == "near_cargo_capacity_exceeded:2>1"
