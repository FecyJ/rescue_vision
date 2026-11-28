from __future__ import annotations

from dataclasses import replace

import pytest
import yaml

from rescue_vision.app.match import MatchState
from rescue_vision.app.near_field_grasp import NearFieldGraspSelector
from rescue_vision.app.near_gripper import observe_near_cargo
from rescue_vision.config import load_runtime_config
from test_match import snapshot
from test_match_near_field import _preparation, _sequence
from test_near_field_grasp import BLACK, BLUE, GREEN, ORANGE, selector, target
from test_near_gripper_control import near


def test_formal_profile_transports_one():
    runtime = load_runtime_config("configs/runtime.match.yaml")
    flow = runtime.build_match_sequence()
    assert flow.near_field_policy.allowed_classes == {GREEN}
    flow._transport_count = 1
    expected = {GREEN, ORANGE}
    if runtime.near_field_grasp.collect_black_core:
        expected.add(BLACK)
    assert flow.near_field_policy.allowed_classes == expected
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



def test_single_near_planning_skips_groups_and_ranks_before_candidate_limit(monkeypatch):
    def unexpected_group_planning(*args):
        pytest.fail("Single-target planning called the multi-target enumerator")

    monkeypatch.setattr(NearFieldGraspSelector, "_groups_by_farthest_anchor", unexpected_group_planning)
    planner = selector(max_targets=1, max_candidates=1)
    green = replace(target(x=240, y=-150), handoff_matched=True)
    black = target(2, x=310, y=130, cls=BLACK)
    orange = target(3, x=380, cls=ORANGE)
    for scene, expected in [((green, black, orange), orange), ((green, black), black), ((green,), green)]:
        plan = planner.select(scene).plan
        assert plan is not None and plan.member_ids == (expected.track_id,)


def test_single_near_planning_takes_the_next_clear_target():
    planner = selector(max_targets=1)
    orange = target(1, x=430, cls=ORANGE)
    blue = target(2, x=330, cls=BLUE)
    green = target(3, x=205, y=85)
    assert planner.select((orange, blue), align=False).plan is None
    plan = planner.select((orange, blue, green), align=False).plan
    assert plan is not None and plan.member_ids == (green.track_id,)


@pytest.mark.parametrize("classes", [(GREEN, BLACK, ORANGE), (GREEN, BLACK), (GREEN,)])
def test_single_far_search_chooses_highest_score_and_bypasses_group_preview(monkeypatch, classes):
    flow = _sequence(transports=1)
    flow._near_field_grasp_config = replace(flow._near_field_grasp_config, max_targets=1)
    flow.state = MatchState.SEARCH_CLUSTER
    flow._record_pose_history(0, 0., 0.)
    observations = tuple(
        target(i, x=290 + 150*i, y=90*i, cls=kind).observation
        for i, kind in enumerate(classes, 1)
    )
    flow._tracker.update(0, observations)
    flow._latest_perception = snapshot(0, 0, *observations)

    def unexpected_group_preview(*args, **kwargs):
        pytest.fail("Single-target search evaluated a transport group")

    monkeypatch.setattr(type(flow), "_transport_group_size", unexpected_group_preview)
    approach = flow._try_dynamic_grasp(0)
    assert approach is not None and approach.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert flow._selected_target().target_class is classes[-1]
    assert not flow._near_field_group_preview


def test_single_match_rejects_a_prepared_two_piece_plan_at_handoff():
    flow = _sequence(transports=1)
    flow._near_field_grasp_config = replace(flow._near_field_grasp_config, max_targets=1)
    flow._latest_heading_rad = 0.0
    plan = selector().select((target(1, y=-30), target(2, y=30))).plan
    assert plan is not None and len(plan.members) == 2
    flow._step_near_field_grasp(0, 0.0, _preparation(plan), True)
    assert flow._near_field_evidence_rejection == "plan_outside_pickup_policy"
    assert flow.near_field_active_plan is None


def test_single_transport_cannot_enter_or_resume_a_supplementary_scan():
    flow = _sequence(transports=1)
    flow._near_field_grasp_config = replace(flow._near_field_grasp_config, max_targets=1)
    flow._transport_target_classes = (BLACK,)
    attempt = flow._begin_greedy_scan(0)
    assert attempt.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert not flow._greedy_scan_attempted and not flow._greedy_active

    flow.state = MatchState.TRANSPORT_GREEDY_SCAN
    flow._greedy_active = True
    attempt = flow._step_greedy_scan(10_000_000, 0.0)
    assert attempt.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert not flow._greedy_active and flow.carried_target_classes == (BLACK,)



def test_single_target_priority_can_be_changed_by_config():
    flow = _sequence(transports=1)
    flow._near_field_grasp_config = replace(
        flow._near_field_grasp_config, max_targets=1, green_score_points=20,
    )
    green = target(x=240, y=-150)
    orange = target(2, x=380, cls=ORANGE)
    flow._record_pose_history(0, 0., 0.)
    flow._tracker.update(0, (orange.observation, green.observation))
    assert flow._find_approach_seed(0).target_class is GREEN

    planner = selector(max_targets=1, green_score_points=20)
    plan = planner.select((orange, green)).plan
    assert plan is not None and plan.member_ids == (green.track_id,)
