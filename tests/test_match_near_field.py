from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from rescue_vision.app.match import GripperPosture, MatchSequence, MatchState
from rescue_vision.app.match import GraspRoute
from rescue_vision.app.match_runtime import (
    _overlay_match_selected_targets,
    _overlay_near_field_corridor,
)
from rescue_vision.app.gripper_width_sequence import (
    GraspPreparation,
    GraspSelection,
    GripperWidthPickupDecision,
    GripperWidthPickupSequence,
    GripperWidthPickupState,
)
from rescue_vision.app.near_field_grasp import (
    GraspSelection,
    NearFieldGraspPolicy,
)
from rescue_vision.config.near_field_grasp import NearFieldGraspConfig
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.perception import TargetClass
from rescue_vision.world import TeamColor
from rescue_vision.tracking import TrackingConfig

from rescue_vision.config import load_runtime_config
from rescue_vision.perception import PerceptionSnapshot
from test_match import observation, runtime_config, snapshot
from test_near_field_grasp import selector, target


def _sequence(*, transports: int = 0, config=None, transport_half_width_mm: float = 34.0, max_observation_age_ms: float = 500.0) -> MatchSequence:
    near_config = NearFieldGraspConfig()
    pickup = GripperWidthPickupSequence(
        entry_confirmation_enabled=True,
        target_geometry=selector().target_geometry,
        gripper_full_travel_time_s=0.1,
        forward_speed_m_s=0.1,
        closed_servo_angles_deg=(90.0, 90.0),
        max_observation_age_ms=max_observation_age_ms,
        alignment_min_wheel_velocity_m_s=0.01,
    )
    sequence = MatchSequence(
        config or runtime_config(action_settle_time_s=0.0),
        tracker=TrackingConfig(1, 80.0, 0.1, 500.0, 1.0, 0.1).build_tracker(),
        gripper_full_travel_time_s=0.1,
        gripper_half_open_servo_angles_deg=(45.0, 135.0),
        team_color=TeamColor.RED,
        initial_field_position=FieldPoint(0.0, 0.0),
        near_field_pickup=pickup,
        near_field_grasp_config=near_config,
        transport_corridor_half_width_mm=transport_half_width_mm,
        static_map=load_runtime_config("configs/runtime.match.yaml").world.static_map,
        breakup_target_geometry=load_runtime_config("configs/runtime.match.yaml").perception.target_ground_geometry,
    )
    sequence._transport_count = transports
    sequence.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
    sequence._near_field_session_id = 1
    # These unit tests exercise the pickup state machine directly; route
    # dispatch is covered by dedicated tests below.
    sequence._near_field_route = GraspRoute.DIRECT_NEAR
    return sequence


def _preparation(plan, *, session_id: int = 1, timestamp_ns: int = 0, ready: bool = True):
    return GraspPreparation(
        timestamp_ns,
        GraspSelection(plan, ()),
        plan.members if plan is not None else (),
        ready,
        checked_member_ids=None,
        session_id=session_id,
        confirmation_count=3 if ready else 0,
        confirmation_required=3,
        prepared_timestamp_ns=timestamp_ns,
        result_timestamp_ns=timestamp_ns,
    )


def test_formal_policy_is_single_green_then_supplies_or_single_injured() -> None:
    sequence = _sequence()
    first = sequence.near_field_policy
    assert first.allowed_classes == frozenset((TargetClass.GREEN_SUPPLY,))
    assert first.max_targets == 1

    sequence._transport_count = 1
    later = sequence.near_field_policy
    assert later.allowed_classes == frozenset(
        (
            TargetClass.GREEN_SUPPLY,
            TargetClass.BLACK_CORE,
            TargetClass.ORANGE_INJURED,
        )
    )
    assert later.max_targets == 3


def test_greedy_policy_carries_only_the_greedy_endpoint_override() -> None:
    sequence = _sequence(transports=1)
    sequence._near_field_grasp_config = replace(
        sequence._near_field_grasp_config,
        target_final_x_mm=142.0,
        greedy_target_final_x_mm=95.0,
    )
    sequence._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    sequence._greedy_active = True
    greedy = sequence.near_field_policy
    assert greedy.target_final_x_mm == pytest.approx(95.0)
    assert sequence.near_field_target_final_x_mm == pytest.approx(95.0)

    sequence._greedy_active = False
    normal = sequence.near_field_policy
    assert normal.target_final_x_mm is None
    assert sequence.near_field_target_final_x_mm == pytest.approx(142.0)


def test_newer_scene_uses_k0_for_ordinary_obstacle_and_inscribed_radius_for_blue() -> None:
    planner = selector()
    member = target(x=300.0, y=0.0, timestamp=0, frame=0)
    plan = planner.select((member,)).plan
    assert plan is not None
    sequence = _sequence(transports=1)

    current_member = target(x=300.0, y=0.0, timestamp=10, frame=1).observation
    side_supply = target(
        i=2,
        x=200.0,
        y=40.0,
        cls=TargetClass.BLACK_CORE,
        timestamp=10,
        frame=1,
    ).observation
    sequence._latest_perception = PerceptionSnapshot(
        1, 10, 10, (current_member, side_supply), None
    )
    assert sequence._latest_scene_preserves_grasp(plan, 10)

    side_blue = replace(
        side_supply,
        model_target_class=TargetClass.BLUE_DANGER,
        target_class=TargetClass.BLUE_DANGER,
    )
    sequence._latest_perception = PerceptionSnapshot(
        1, 10, 10, (current_member, side_blue), None
    )
    assert not sequence._latest_scene_preserves_grasp(plan, 10)


def test_general_stage_accepts_only_isolated_orange_in_transport_corridor() -> None:
    sequence = _sequence(
        transports=1,
        config=runtime_config(opportunistic_single_green_enabled=True),
    )
    sequence._latest_heading_rad = 0.0
    orange = target(
        i=1,
        x=300.0,
        y=0.0,
        cls=TargetClass.ORANGE_INJURED,
        timestamp=10,
        frame=1,
    ).observation
    sequence._tracker.update(10, [orange])
    found = sequence._find_opportunistic_single_green(10)
    assert found is not None and found.target_class is TargetClass.ORANGE_INJURED

    green = target(i=2, x=250.0, y=0.0, timestamp=20, frame=2).observation
    refreshed_orange = target(
        i=1,
        x=300.0,
        y=0.0,
        cls=TargetClass.ORANGE_INJURED,
        timestamp=20,
        frame=2,
    ).observation
    sequence._tracker.update(20, [refreshed_orange, green])
    orange_track = next(
        item
        for item in sequence._tracker.tracks
        if item.target_class is TargetClass.ORANGE_INJURED
    )
    assert sequence._transport_group_size(orange_track, 20) is None


def test_general_stage_orange_rejects_any_target_inside_ten_mm_radius() -> None:
    sequence = _sequence(
        transports=1,
        config=runtime_config(opportunistic_single_green_enabled=True),
    )
    orange = target(
        i=1,
        x=300.0,
        y=0.0,
        cls=TargetClass.ORANGE_INJURED,
        timestamp=10,
        frame=1,
    ).observation
    neighbor = target(
        i=2,
        x=310.0,
        y=0.0,
        cls=TargetClass.GREEN_SUPPLY,
        timestamp=20,
        frame=2,
    ).observation
    sequence._tracker.update(10, [orange])
    sequence._tracker.update(20, [
        target(
            i=1,
            x=300.0,
            y=0.0,
            cls=TargetClass.ORANGE_INJURED,
            timestamp=20,
            frame=2,
        ).observation,
        neighbor,
    ])
    orange_track = next(
        item
        for item in sequence._tracker.tracks
        if item.target_class is TargetClass.ORANGE_INJURED
    )

    assert sequence._transport_group_size(orange_track, 20) is None


def test_general_stage_orange_ignores_unknown_neighbor_ground_position() -> None:
    sequence = _sequence(
        transports=1,
        config=runtime_config(opportunistic_single_green_enabled=True),
    )
    orange_10 = target(
        i=1,
        x=300.0,
        y=0.0,
        cls=TargetClass.ORANGE_INJURED,
        timestamp=10,
        frame=1,
    ).observation
    orange_20 = target(
        i=1,
        x=300.0,
        y=0.0,
        cls=TargetClass.ORANGE_INJURED,
        timestamp=20,
        frame=2,
    ).observation
    unknown_neighbor = replace(
        target(
            i=2,
            x=500.0,
            y=0.0,
            cls=TargetClass.GREEN_SUPPLY,
            timestamp=20,
            frame=2,
        ).observation,
        ground_point=None,
    )
    sequence._tracker.update(10, [orange_10])
    sequence._tracker.update(20, [orange_20, unknown_neighbor])
    orange_track = next(
        item
        for item in sequence._tracker.tracks
        if item.target_class is TargetClass.ORANGE_INJURED
    )

    assert sequence._transport_group_size(orange_track, 20) == 1


def test_near_field_handoff_uses_450mm_authoritative_range() -> None:
    sequence = _sequence()
    sequence._latest_heading_rad = 0.0
    sequence._green_reference = GroundPoint(300.0, 0.0)
    decision = sequence._step_align_green(0)
    assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert decision.reason == "green_near_field_handoff_started"
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert sequence.near_field_session_id == 2


def test_already_near_target_skips_the_far_reference_collection() -> None:
    sequence = _sequence()
    sequence._latest_heading_rad = 0.0
    sequence._selected_track_id = 1
    sequence._tracker.update(
        0,
        (target(i=1, x=300.0, y=0.0, timestamp=0, frame=0).observation,),
    )

    decision = sequence._step_align_green(0)

    assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert sequence._green_reference_samples == []
    assert sequence.near_field_session_id == 2


def test_approach_handoff_does_not_fall_into_legacy_preclose_close() -> None:
    sequence = _sequence()
    sequence._latest_heading_rad = 0.0
    sequence.state = MatchState.TRANSPORT_APPROACH_GREEN
    sequence._green_approach_base_distance_m = 0.0
    sequence._green_approach_distance_m = 0.01
    sequence._green_reference = GroundPoint(460.0, 0.0)
    sequence._green_reference_heading_rad = 0.0

    decision = sequence._step_approach_green(10, 0.01)

    assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert decision.reason == "green_near_field_handoff_started"
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert sequence.near_field_session_id == 2


def test_far_field_alignment_and_approach_keep_gripper_closed() -> None:
    sequence = _sequence()
    sequence._latest_heading_rad = 0.0
    sequence._green_reference = GroundPoint(700.0, 0.0)
    sequence._green_reference_heading_rad = 0.0
    sequence._green_reference_distance_m = 0.5

    sequence.state = MatchState.TRANSPORT_ALIGN_GREEN
    aligning = sequence._step_align_green(0)
    assert aligning.gripper_posture is GripperPosture.CLOSED
    assert aligning.gripper_angles_deg is None

    sequence.state = MatchState.TRANSPORT_APPROACH_GREEN
    sequence._green_approach_base_distance_m = 0.0
    approaching = sequence._step_approach_green(1, 0.0)
    assert approaching.gripper_posture is GripperPosture.CLOSED
    assert approaching.gripper_angles_deg is None


def test_near_field_confirmation_budget_starts_when_observation_window_opens() -> None:
    sequence = _sequence()
    sequence.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
    sequence._near_field_route = GraspRoute.DECIDING
    sequence._near_field_confirmation_started_ns = None
    sequence._action_settle_phase = "near_field_grasp"
    sequence._action_settle_until_ns = 1_000_000_000

    assert not sequence.near_field_observation_window_open(600_000_000)
    assert sequence._near_field_confirmation_started_ns is None

    sequence._action_settle_phase = None
    sequence._action_settle_until_ns = None
    assert not sequence.near_field_observation_window_open(1_000_000_000)
    from test_gripper_width_sequence import motion_sample
    for stamp in range(900_000_000, 1_000_000_001, 10_000_000):
        sequence.observe_grasp_motion(motion_sample(stamp))
    assert sequence.near_field_observation_window_open(1_000_000_000)
    assert sequence._near_field_confirmation_started_ns == 1_000_000_000
    # 选不出方案时只等 no_plan_wait_ms（远短于停稳提交预算），到期即带原因重选。
    wait_ns = int(sequence._near_field_no_plan_wait_ms() * 1e6)
    assert sequence._near_field_route_decision(
        1_000_000_000 + wait_ns - 1, None
    ) is None

    route = sequence._near_field_route_decision(1_000_000_000 + wait_ns, None)
    assert route is not None and route.route is GraspRoute.RESELECT
    assert sequence.near_field_last_failure_diagnostic is not None
    assert "kind=confirmation_timeout_reselect" in (
        sequence.near_field_last_failure_diagnostic or ""
    )


def test_confirmation_timeout_reselects_instead_of_falling_into_breakup() -> None:
    sequence = _sequence()
    sequence._near_field_route = GraspRoute.DECIDING
    sequence._near_field_confirmation_started_ns = 0
    preparation = GraspPreparation(
        0,
        GraspSelection(None, ("locked_members_missing",)),
        (),
        session_id=1,
    )

    decision = sequence._step_near_field_grasp(
        6_000_000_000,
        cumulative_distance_m=0.0,
        preparation=preparation,
        path_clear=True,
    )

    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason == "near_field_route:reselect:confirmation_timeout"
    assert sequence.near_field_route is GraspRoute.RESELECT


def test_stale_confirmed_plan_is_reselected_without_a_fake_fresh_timestamp() -> None:
    sequence = _sequence()
    plan = selector().select((target(),)).plan
    assert plan is not None
    sequence._near_field_confirmation_started_ns = 0
    stale = _preparation(plan, timestamp_ns=0, ready=True)

    decision = sequence._step_near_field_grasp(
        6_000_000_000,
        cumulative_distance_m=0.0,
        preparation=stale,
        path_clear=True,
    )

    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason == "near_field_route:reselect:confirmation_timeout"
    assert sequence.near_field_route is GraspRoute.RESELECT


def test_stationary_evidence_timeout_reobserves_locked_target_before_reselecting() -> None:
    sequence = _sequence()
    sequence._near_field_pickup.locked_ids = (1,)
    sequence._near_field_confirmation_started_ns = 0

    decision = sequence._step_near_field_grasp(
        2_000_000_000,
        cumulative_distance_m=0.0,
        preparation=None,
        path_clear=True,
    )

    assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert decision.reason == (
        "near_field_reobserve_without_motion:stationary_evidence_timeout"
    )
    assert sequence.near_field_route is GraspRoute.DECIDING


def test_near_field_route_prefers_far_clear_target_after_blocked_near_target() -> None:
    sequence = _sequence(transports=1)
    decision_timestamp_ns = 800_000_000
    sequence._latest_heading_rad = 0.0
    sequence._near_field_route = GraspRoute.DECIDING
    sequence._near_field_confirmation_started_ns = 0
    sequence._tracker.update(
        decision_timestamp_ns,
        (
            target(i=1, x=300.0, y=0.0, timestamp=decision_timestamp_ns, frame=1).observation,
            target(i=2, x=200.0, y=0.0, cls=TargetClass.BLUE_DANGER, timestamp=decision_timestamp_ns, frame=1).observation,
            target(i=3, x=700.0, y=300.0, timestamp=decision_timestamp_ns, frame=1).observation,
        ),
    )
    empty = GraspPreparation(
        decision_timestamp_ns,
        GraspSelection(None, ()),
        (),
        session_id=1,
    )
    late_timestamp_ns = 6_000_000_000
    sequence._tracker.update(
        late_timestamp_ns,
        (
            target(i=1, x=300.0, y=0.0, timestamp=late_timestamp_ns, frame=2).observation,
            target(i=2, x=200.0, y=0.0, cls=TargetClass.BLUE_DANGER, timestamp=late_timestamp_ns, frame=2).observation,
            target(i=3, x=700.0, y=300.0, timestamp=late_timestamp_ns, frame=2).observation,
        ),
    )
    route = sequence._near_field_route_decision(late_timestamp_ns, empty)
    assert route is not None
    assert route.route is GraspRoute.FAR_REAPPROACH
    assert route.target is not None
    assert route.target.ground_point is not None
    assert route.target.ground_point.x == pytest.approx(700.0)
    assert sequence._near_field_far_reapproach_used


def test_near_field_does_not_repeat_far_reapproach_after_one_failed_cycle() -> None:
    sequence = _sequence(transports=1)
    sequence._near_field_far_reapproach_used = True
    sequence._near_field_route = GraspRoute.DIRECT_NEAR

    decision = sequence._route_after_near_field_failure(800_000_000)

    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason.startswith("near_field_route:reselect:")
    assert sequence.near_field_route is GraspRoute.RESELECT


def test_near_field_route_does_not_queue_unconfirmed_alternatives() -> None:
    sequence = _sequence(transports=1)
    first = selector().select((target(1, x=300, y=-100),)).plan
    second = selector().select((target(2, x=300, y=100),)).plan
    assert first is not None and second is not None
    sequence._near_field_route = GraspRoute.DECIDING
    preparation = GraspPreparation(
        0,
        GraspSelection(first, (), first),
        first.members + second.members,
        session_id=1,
    )

    route = sequence._near_field_route_decision(0, preparation)

    assert route is not None and route.route is GraspRoute.DIRECT_NEAR
    assert route.plan is first


def test_blocked_corridor_without_contact_plan_does_not_stop() -> None:
    """路由判定阻挡，但当前帧选不出接触计划时不能为不可能的解团停车。"""

    sequence = _sequence(transports=0)
    sequence._near_field_route = GraspRoute.DECIDING
    sequence._near_field_confirmation_started_ns = 0
    preparation = GraspPreparation(
        800_000_000,
        GraspSelection(None, ("blocked_target:3:black_core",)),
        (),
        session_id=1,
    )

    decision = sequence._step_near_field_grasp(
        800_000_000,
        cumulative_distance_m=0.0,
        preparation=preparation,
        path_clear=True,
    )

    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason == "near_field_route:reselect:breakup_no_contact_plan"
    assert decision.linear_velocity_m_s == 0.0
    assert sequence.near_field_route is GraspRoute.RESELECT
    assert not sequence._breakup_only
    # 记下物理区域，下一次同样的几何不再重下同一条处方。
    assert any(
        failure.reason == "breakup_no_contact_plan"
        for failure in sequence._near_field_failures
    )


def test_first_green_blocked_corridor_with_contact_plan_routes_to_breakup() -> None:
    sequence = _sequence(transports=1)
    sequence._near_field_route = GraspRoute.DECIDING
    sequence._near_field_confirmation_started_ns = 0
    sequence._latest_heading_rad = 0.0
    timestamp_ns = 800_000_000
    observations = (
        observation(1, timestamp_ns, GroundPoint(300.0, 0.0)),
        observation(1, timestamp_ns, GroundPoint(300.0, 60.0)),
    )
    sequence._tracker.update(timestamp_ns, observations)
    sequence._latest_perception = snapshot(1, timestamp_ns, *observations)
    preparation = GraspPreparation(
        timestamp_ns,
        GraspSelection(None, ("blocked_target:3:black_core",)),
        (),
        session_id=1,
    )

    decision = sequence._step_near_field_grasp(
        timestamp_ns,
        cumulative_distance_m=0.0,
        preparation=preparation,
        path_clear=True,
    )

    assert decision.state is MatchState.BREAKUP_SETTLE
    assert decision.angular_velocity_rad_s == 0.0
    assert decision.reason == "near_field_route:breakup"
    assert sequence.near_field_route is GraspRoute.BREAKUP
    assert sequence.selected_track_id is None
    assert sequence._breakup_proposal is not None


def test_first_green_keeps_nearest_target_despite_navigation_contact() -> None:
    sequence = _sequence(
        config=runtime_config(opportunistic_single_green_enabled=True),
    )
    sequence.state = MatchState.SEARCH_CLUSTER
    sequence._latest_heading_rad = 0.0
    sequence._tracker.update(
        10,
        (
            target(1, x=300.0, y=0.0, timestamp=10, frame=1).observation,
            target(2, x=700.0, y=400.0, timestamp=10, frame=1).observation,
            target(3, x=200.0, y=0.0, cls=TargetClass.BLACK_CORE, timestamp=10, frame=1).observation,
        ),
    )

    decision = sequence._step_search_cluster(10, 0.0)

    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert sequence.selected_track_id == 1
    assert not sequence._breakup_only


def test_side_adjacent_incompatible_target_routes_to_breakup_without_reapproach() -> None:
    sequence = _sequence(transports=1)
    sequence._near_field_route = GraspRoute.DECIDING
    sequence._near_field_confirmation_started_ns = 0
    sequence._latest_heading_rad = 0.0
    timestamp_ns = 800_000_000
    observations = (
        observation(1, timestamp_ns, GroundPoint(300.0, 0.0)),
        observation(1, timestamp_ns, GroundPoint(300.0, 60.0)),
    )
    sequence._tracker.update(timestamp_ns, observations)
    sequence._latest_perception = snapshot(1, timestamp_ns, *observations)
    rejection = (
        "side_adjacent_incompatible_single_green:"
        "track=2:class=blue_danger:dx_mm=12.0:dy_mm=55.0"
    )
    preparation = GraspPreparation(
        timestamp_ns,
        GraspSelection(None, (rejection,)),
        (),
        session_id=1,
    )

    decision = sequence._step_near_field_grasp(
        timestamp_ns,
        cumulative_distance_m=0.0,
        preparation=preparation,
        path_clear=True,
    )

    assert decision.state is MatchState.BREAKUP_SETTLE
    assert decision.angular_velocity_rad_s == 0.0
    assert decision.reason == "near_field_route:breakup"
    assert not sequence._near_field_far_reapproach_used


def test_near_field_route_prefers_safe_multi_target_plan() -> None:
    sequence = _sequence(transports=1)
    plan = selector(max_candidates=12).select(
        (target(1, x=300.0, y=-25.0), target(2, x=320.0, y=25.0)),
        policy=sequence.near_field_policy,
    ).plan
    assert plan is not None and len(plan.member_ids) == 2
    sequence._near_field_route = GraspRoute.DECIDING
    sequence._near_field_confirmation_started_ns = 0
    preparation = GraspPreparation(
        0,
        GraspSelection(plan, ()),
        plan.members,
        session_id=1,
    )
    route = sequence._near_field_route_decision(0, preparation)
    assert route is not None
    assert route.route is GraspRoute.DIRECT_NEAR
    assert route.plan is not None and route.plan.member_ids == (1, 2)


def test_near_field_route_locks_the_selected_plan() -> None:
    sequence = _sequence(transports=1)
    sequence._near_field_route = GraspRoute.DECIDING
    selected_plan = selector().select((target(1, x=300.0, y=0.0),)).plan
    later_plan = selector().select((target(2, x=300.0, y=0.0),)).plan
    assert selected_plan is not None and later_plan is not None
    preparation = GraspPreparation(
        10,
        GraspSelection(later_plan, ()),
        later_plan.members,
        ready=False,
        checked_member_ids=None,
        session_id=1,
    )

    decision = sequence._step_near_field_grasp(
        10,
        cumulative_distance_m=0.0,
        preparation=preparation,
        path_clear=True,
    )

    assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert sequence.near_field_locked_ids == later_plan.member_ids


def test_near_field_route_without_near_or_far_target_reselects() -> None:
    sequence = _sequence(transports=1)
    sequence._near_field_route = GraspRoute.DECIDING
    sequence._near_field_confirmation_started_ns = 0
    empty = GraspPreparation(
        0,
        GraspSelection(None, ()),
        (),
        session_id=1,
    )
    route = sequence._near_field_route_decision(6_000_000_000, empty)
    assert route is not None and route.route is GraspRoute.RESELECT


def test_match_near_field_timeout_is_not_bypassed_by_missing_static_path() -> None:
    sequence = _sequence()
    plan = selector().select((target(),)).plan
    assert plan is not None
    sequence._near_field_pickup.state = GripperWidthPickupState.ALIGNING
    sequence._near_field_pickup._alignment_started_ns = 0

    decision = sequence._step_near_field_grasp(
        8_000_000_000,
        cumulative_distance_m=0.0,
        preparation=_preparation(plan),
        path_clear=None,
    )

    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason.startswith("near_field_route:reselect:")


def test_missing_static_path_wait_starts_near_field_alignment_deadline() -> None:
    sequence = _sequence()
    plan = selector().select((target(),)).plan
    assert plan is not None

    waiting = sequence._step_near_field_grasp(
        0,
        cumulative_distance_m=0.0,
        preparation=_preparation(plan),
        path_clear=None,
    )
    timed_out = sequence._step_near_field_grasp(
        8_000_000_000,
        cumulative_distance_m=0.0,
        preparation=_preparation(plan),
        path_clear=None,
    )

    assert waiting.reason == "near_field_waiting_for_static_path_validation"
    assert timed_out.state is MatchState.SEARCH_CLUSTER
    assert timed_out.reason.startswith("near_field_route:reselect:")


def test_opportunistic_green_uses_fixed_transport_corridor_k0() -> None:
    sequence = _sequence(
        config=runtime_config(
            opportunistic_single_green_enabled=True,
        ),
        transport_half_width_mm=34.0,
    )
    sequence._latest_heading_rad = 0.0
    green = target(i=1, x=500.0, y=0.0, timestamp=10, frame=1).observation
    # A nearby non-green target outside the fixed TRANSPORT corridor does not
    # invalidate the single-green opportunity; only K0 occupancy in the
    # forward corridor matters at this stage.
    black = target(
        i=2,
        x=500.0,
        y=80.0,
        cls=TargetClass.BLACK_CORE,
        timestamp=10,
        frame=1,
    ).observation
    sequence._tracker.update(10, [green, black])
    found = sequence._find_opportunistic_single_green(10)
    assert found is not None and found.track_id == 1
    assert sequence.transport_corridor_half_width_mm == 34.0
    assert sequence.transport_corridor_effective_half_width_mm == 44.0


def test_first_single_green_only_rejects_neighbors_within_ten_mm() -> None:
    sequence = _sequence(
        config=runtime_config(opportunistic_single_green_enabled=True),
        transport_half_width_mm=34.0,
    )
    green = target(i=1, x=400.0, y=0.0, timestamp=10, frame=1).observation
    neighbor = target(
        i=2, x=400.0, y=80.0, cls=TargetClass.BLUE_DANGER,
        timestamp=10, frame=1,
    ).observation
    sequence._tracker.update(10, [green, neighbor])
    green_track = sequence._tracker.tracks[0]
    assert sequence._transport_group_size(green_track, 10) == 1

    touching = target(
        i=2, x=400.0, y=10.0, cls=TargetClass.BLUE_DANGER,
        timestamp=20, frame=2,
    ).observation
    refreshed = target(i=1, x=400.0, y=0.0, timestamp=20, frame=2).observation
    sequence._tracker.update(20, [refreshed, touching])
    green_track = next(item for item in sequence._tracker.tracks if item.track_id == 1)
    assert sequence._transport_group_size(green_track, 20) is None


def test_single_green_side_adjacent_blue_defers_to_actual_near_field_sweep() -> None:
    sequence = _sequence(
        config=runtime_config(
            opportunistic_single_green_enabled=True,
        ),
        transport_half_width_mm=34.0,
    )
    green = target(i=1, x=400.0, y=0.0, timestamp=10, frame=1).observation
    blue = target(
        i=2,
        x=400.0,
        y=70.0,
        cls=TargetClass.BLUE_DANGER,
        timestamp=10,
        frame=1,
    ).observation
    sequence._tracker.update(10, [green, blue])
    sequence.state = MatchState.SEARCH_CLUSTER
    sequence._latest_heading_rad = 0.0
    sequence._latest_perception = PerceptionSnapshot(1, 10, 10, (green, blue), None)

    assert sequence._find_opportunistic_single_green(10) is not None
    decision = sequence._step_search_cluster(10, 0.0)
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN


def test_single_green_side_adjacent_orange_is_not_rejected_before_approach() -> None:
    sequence = _sequence(
        transports=1,
        config=runtime_config(opportunistic_single_green_enabled=True),
        transport_half_width_mm=34.0,
    )
    green = target(i=1, x=400.0, y=0.0, timestamp=10, frame=1).observation
    orange = target(
        i=2,
        x=400.0,
        y=70.0,
        cls=TargetClass.ORANGE_INJURED,
        timestamp=10,
        frame=1,
    ).observation
    sequence._tracker.update(10, [green, orange])

    assert sequence._find_opportunistic_single_green(10) is not None
    decision = sequence._step_search_cluster(10, 0.0)
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    # 绿块仍合法，但新的一般阶段优先级应选择同为近场的15分单橙。
    assert decision.reason == "near_field_group_preview:2"


def test_target_without_ground_point_does_not_block_fixed_transport_corridor() -> None:
    sequence = _sequence(
        config=runtime_config(opportunistic_single_green_enabled=True),
        transport_half_width_mm=34.0,
    )
    sequence._latest_heading_rad = 0.0
    green = target(i=1, x=500.0, y=0.0, timestamp=10, frame=1).observation
    unknown_position = replace(
        target(
            i=2,
            x=200.0,
            y=0.0,
            cls=TargetClass.BLUE_DANGER,
            timestamp=10,
            frame=1,
        ).observation,
        ground_point=None,
    )
    sequence._tracker.update(10, [green, unknown_position])

    found = sequence._find_opportunistic_single_green(10)

    assert found is not None and found.track_id == 1


def test_green_outside_transport_corridor_gets_grasp_preview_before_breakup() -> None:
    sequence = _sequence(
        config=runtime_config(opportunistic_single_green_enabled=True),
        transport_half_width_mm=34.0,
    )
    sequence._latest_heading_rad = 0.0
    observations = [
        target(i=1, x=500.0, y=-80.0, timestamp=10, frame=1).observation,
        target(i=2, x=500.0, y=80.0, timestamp=10, frame=1).observation,
    ]
    sequence._tracker.update(10, observations)
    decision = sequence._step_search_cluster(10, 0.0)
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert decision.reason.startswith("near_field_group_preview")


def test_second_green_in_fixed_transport_corridor_blocks_single_opportunity() -> None:
    sequence = _sequence(
        config=runtime_config(opportunistic_single_green_enabled=True),
        transport_half_width_mm=34.0,
    )
    sequence._latest_heading_rad = 0.0
    observations = [
        target(i=1, x=400.0, y=-20.0, timestamp=10, frame=1).observation,
        target(i=2, x=400.0, y=20.0, timestamp=10, frame=1).observation,
    ]
    sequence._tracker.update(10, observations)
    assert sequence._find_opportunistic_single_green(10) is None


def test_general_phase_prefers_adjacent_green_group_before_breakup() -> None:
    sequence = _sequence(
        transports=1,
        config=runtime_config(opportunistic_single_green_enabled=True),
        transport_half_width_mm=34.0,
    )
    sequence.state = MatchState.SEARCH_CLUSTER
    sequence._latest_heading_rad = 0.0
    observations = [
        target(i=1, x=400.0, y=-20.0, timestamp=10, frame=1).observation,
        target(i=2, x=400.0, y=20.0, timestamp=10, frame=1).observation,
    ]
    sequence._tracker.update(10, observations)
    chosen = sequence._find_opportunistic_single_green(10)
    assert chosen is not None
    decision = sequence._step_search_cluster(10, 0.0)
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert decision.reason.startswith('green_path_clear_opportunistic_single:')


def test_general_phase_tries_shorter_x_anchor_when_fourth_supply_is_ahead() -> None:
    sequence = _sequence(
        transports=1,
        config=runtime_config(opportunistic_single_green_enabled=True),
        transport_half_width_mm=34.0,
    )
    observations = [
        target(i=i, x=x, y=0.0, timestamp=10, frame=1).observation
        for i, x in enumerate((180.0, 240.0, 300.0, 360.0), start=1)
    ]
    sequence._tracker.update(10, observations)
    chosen = sequence._find_opportunistic_single_green(10)
    assert chosen is not None
    assert chosen.ground_point == GroundPoint(300.0, 0.0)


def test_general_phase_group_preview_prevents_off_corridor_pair_from_breakup() -> None:
    sequence = _sequence(
        transports=1,
        config=runtime_config(opportunistic_single_green_enabled=True),
        transport_half_width_mm=34.0,
    )
    sequence.state = MatchState.SEARCH_CLUSTER
    sequence._latest_heading_rad = 0.0
    observations = [
        target(i=1, x=420.0, y=120.0, timestamp=10, frame=1).observation,
        target(i=2, x=430.0, y=180.0, timestamp=10, frame=1).observation,
    ]
    sequence._tracker.update(10, observations)
    assert sequence._find_opportunistic_single_green(10) is None
    decision = sequence._step_search_cluster(10, 0.0)
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert decision.reason == "near_field_group_preview:1"
    assert sequence._near_field_group_preview


def test_general_phase_fast_entry_accepts_single_black_core() -> None:
    sequence = _sequence(
        transports=1,
        config=runtime_config(opportunistic_single_green_enabled=True),
    )
    sequence._latest_heading_rad = 0.0
    black = target(
        i=1,
        x=400.0,
        y=0.0,
        cls=TargetClass.BLACK_CORE,
        timestamp=10,
        frame=1,
    ).observation
    sequence._tracker.update(10, (black,))
    chosen = sequence._find_opportunistic_single_green(10)
    assert chosen is not None
    assert chosen.target_class is TargetClass.BLACK_CORE


def test_first_phase_fast_entry_rejects_single_black_core() -> None:
    sequence = _sequence(
        transports=0,
        config=runtime_config(opportunistic_single_green_enabled=True),
    )
    sequence._latest_heading_rad = 0.0
    black = target(
        i=1,
        x=400.0,
        y=0.0,
        cls=TargetClass.BLACK_CORE,
        timestamp=10,
        frame=1,
    ).observation
    sequence._tracker.update(10, (black,))
    assert sequence._find_opportunistic_single_green(10) is None


def test_near_field_session_ignores_old_preparation_and_emits_dynamic_angle() -> None:
    sequence = _sequence()
    plan = selector().select((target(),), policy=sequence.near_field_policy).plan
    assert plan is not None
    stale = _preparation(plan, session_id=0)
    ignored = sequence._step_near_field_grasp(0, 0.0, stale, True)
    assert ignored.reason == "near_field_search:waiting_eligible_group"

    opening = sequence._step_near_field_grasp(
        1, 0.0, _preparation(plan), True
    )
    assert opening.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert opening.gripper_angles_deg == plan.opening_servo_angles_deg
    assert opening.gripper_posture.value == "transport"
    assert not opening.soft_brake
    assert opening.linear_velocity_m_s > 0
    assert sequence.near_field_active_plan is not None


def test_near_field_alignment_keeps_transport_posture_without_full_open() -> None:
    sequence = _sequence()
    decision = sequence._near_field_decision(
        0,
        GripperWidthPickupDecision(
            0,
            GripperWidthPickupState.ALIGNING,
            0.0,
            0.1,
            None,
            False,
            "align_group_envelope",
            min_wheel_velocity_m_s=0.01,
        ),
    )
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.gripper_angles_deg is None
    assert decision.min_wheel_velocity_m_s == 0.01


@pytest.mark.parametrize("reason", [
    "critical_odometry_unavailable",
    "encoder_direction_mismatch",
    "encoder_no_forward_progress",
])
def test_near_field_motion_failure_reselects_instead_of_latching_stop(
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    sequence = _sequence()
    plan = selector().select((target(),), policy=sequence.near_field_policy).plan
    assert plan is not None
    monkeypatch.setattr(
        sequence._near_field_pickup,
        "step",
        lambda *args, **kwargs: GripperWidthPickupDecision(
            1, GripperWidthPickupState.ABORTED, 0.0, 0.0, None, True, reason
        ),
    )

    decision = sequence._step_near_field_grasp(1, 0.0, _preparation(plan), True)

    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.state is not MatchState.TERMINAL_STOP
    assert f"near_field_motion_failure:{reason}" in decision.reason


def test_near_field_planning_corridor_is_drawn_on_matching_frame() -> None:
    grasp_selector = selector()
    plan = grasp_selector.select((target(),)).plan
    assert plan is not None
    preparation = _preparation(plan)
    frame = CameraFrame(0, 0, np.zeros((1000, 1000, 3), dtype=np.uint8))
    rendered = _overlay_near_field_corridor(
        frame,
        preparation,
        grasp_selector,
    )
    assert rendered is not None
    assert rendered.metadata["near_field_corridor"] == "CORRIDOR READY"
    assert rendered.metadata["near_field_selected_ids"] == "1"
    assert np.any(rendered.image_bgr != frame.image_bgr)


def test_match_preview_highlights_selected_far_field_candidate_only() -> None:
    sequence = _sequence()
    first = target(i=1, x=300.0, y=0.0, timestamp=0, frame=0).observation
    second = target(i=2, x=600.0, y=200.0, timestamp=0, frame=0).observation
    sequence._tracker.update(0, (first, second))
    sequence._selected_track_id = 1
    frame = CameraFrame(0, 0, np.zeros((1000, 1000, 3), dtype=np.uint8))

    rendered = _overlay_match_selected_targets(frame, sequence)

    assert rendered is not None
    assert rendered.metadata["match_selected_ids"] == "1"
    assert np.any(rendered.image_bgr[475:525, 475:525] == (0, 165, 255))
    assert not np.any(rendered.image_bgr[175:225, 275:325] != 0)


def test_match_preview_highlights_all_members_of_near_field_selected_group() -> None:
    grasp_selector = selector()
    plan = grasp_selector.select((target(i=1), target(i=2, y=40.0))).plan
    assert plan is not None
    preparation = _preparation(plan)
    sequence = _sequence()
    frame = CameraFrame(0, 0, np.zeros((1000, 1000, 3), dtype=np.uint8))

    rendered = _overlay_match_selected_targets(frame, sequence, preparation)

    assert rendered is not None
    assert rendered.metadata["match_selected_ids"] == "1,2"
    assert np.any(rendered.image_bgr[475:525, 475:525] == (0, 165, 255))
    assert np.any(rendered.image_bgr[435:485, 435:485] == (0, 165, 255))


def test_match_preview_highlights_the_selected_far_field_cluster() -> None:
    sequence = _sequence()
    sequence._latest_heading_rad = 0.0
    first = target(i=1, x=400.0, y=-20.0, timestamp=0, frame=0).observation
    second = target(i=2, x=420.0, y=20.0, timestamp=0, frame=0).observation
    sequence._tracker.update(0, (first, second))

    sequence._latest_perception = PerceptionSnapshot(0, 0, 0, (first, second), None)
    measurement = sequence._cluster_ground_measurement(0)
    assert measurement is not None
    assert sequence.preview_selected_track_ids == (1, 2)
    frame = CameraFrame(0, 0, np.zeros((1000, 1000, 3), dtype=np.uint8))

    rendered = _overlay_match_selected_targets(frame, sequence)

    assert rendered is not None
    assert rendered.metadata["match_selected_ids"] == "1,2"


def test_match_preview_uses_near_field_worker_ids_for_current_frames() -> None:
    grasp_selector = selector()
    plan = grasp_selector.select((target(i=7, timestamp=0, frame=0),)).plan
    assert plan is not None
    current_target = target(i=7, x=250.0, timestamp=1, frame=1)
    preparation = GraspPreparation(
        1,
        GraspSelection(plan, ()),
        (current_target,),
        True,
        session_id=1,
    )
    sequence = _sequence()
    assert sequence._near_field_pickup is not None
    sequence._near_field_pickup.active_plan = plan
    frame = CameraFrame(1, 1, np.zeros((1000, 1000, 3), dtype=np.uint8))

    rendered = _overlay_match_selected_targets(frame, sequence, preparation)

    assert rendered is not None
    assert rendered.metadata["match_selected_ids"] == "7"
    assert np.any(rendered.image_bgr[525:575, 475:525] == (0, 165, 255))


def test_near_field_path_block_returns_to_formal_search_before_opening() -> None:
    sequence = _sequence()
    plan = selector().select((target(),), policy=sequence.near_field_policy).plan
    assert plan is not None
    blocked = sequence._step_near_field_grasp(
        0, 0.0, _preparation(plan), False
    )
    assert blocked.state is MatchState.SEARCH_CLUSTER
    assert blocked.reason == "near_field_route:reselect:static_path_blocked"
    assert not sequence._breakup_only
    assert "field_position=" in sequence._near_field_last_failure_diagnostic
    assert sequence.near_field_active_plan is None


def test_static_path_block_does_not_record_a_physical_grasp_failure() -> None:
    sequence = _sequence()

    sequence._remember_near_field_failure(100_000_000, "static_path_blocked")

    assert sequence._near_field_failures == []
    assert "physical_failure_recorded=false" in sequence._near_field_last_failure_diagnostic


def test_recent_coasting_green_keeps_precision_search_speed_during_empty_frame() -> None:
    config = runtime_config(
        cluster_search_angular_velocity_rad_s=-0.7,
        cluster_search_empty_angular_velocity_rad_s=-3.0,
    )
    sequence = _sequence(config=config)
    target_observation = target(timestamp=100_000_000, frame=1).observation
    sequence._tracker.update(100_000_000, (target_observation,))
    tracks = sequence._tracker.update(200_000_000, ())
    sequence._latest_perception = snapshot(2, 200_000_000)
    sequence._last_timestamp_ns = 200_000_000

    assert tracks[0].status.value == "coasting"
    sequence._update_cluster_search_velocity()

    assert abs(sequence._cluster_search_angular_velocity_rad_s) == pytest.approx(0.7)


def test_approach_seed_checks_same_field_boundary_as_near_field(monkeypatch):
    sequence = _sequence(transports=1)
    sequence._latest_heading_rad = 0.0
    monkeypatch.setattr(sequence, '_safe_zone_path_blocked', lambda *args, **kwargs: False)
    assert not sequence._candidate_path_blocked(GroundPoint(300, 0), breakup=False)
    assert sequence._candidate_path_blocked(GroundPoint(1800, 0), breakup=False)


def _stationary_pickup_at(sequence, timestamp_ns, distance_m):
    """Supply continuous stopped encoder/IMU evidence at the simulated endpoint."""
    from test_gripper_width_sequence import motion_sample
    for stamp in range(max(0, timestamp_ns - 150_000_000), timestamp_ns + 1, 10_000_000):
        sequence.observe_grasp_motion(motion_sample(stamp, count=round(distance_m * 10000)))


@pytest.mark.parametrize("transports,max_targets", [(0, 3), (1, 1)])
def test_near_field_complete_enters_existing_d1_transport(transports, max_targets) -> None:
    sequence = _sequence(transports=transports)
    sequence._near_field_grasp_config = replace(sequence._near_field_grasp_config, max_targets=max_targets)
    plan = selector().select((target(),), policy=sequence.near_field_policy).plan
    assert plan is not None
    prep = _preparation(plan)
    opening = sequence._step_near_field_grasp(0, 0.0, prep, True)
    assert opening.gripper_angles_deg == plan.opening_servo_angles_deg
    forward = sequence._step_near_field_grasp(100_000_001, 0.0, prep, True)
    assert sequence._near_field_pickup is not None
    assert sequence._near_field_pickup.state is GripperWidthPickupState.FORWARD
    assert forward.linear_velocity_m_s > 0.0
    assert forward.gripper_angles_deg == plan.opening_servo_angles_deg
    _stationary_pickup_at(sequence, 200_000_001, plan.forward_distance_mm / 1000)
    closing = sequence._step_near_field_grasp(
        200_000_001,
        plan.forward_distance_mm / 1000.0,
        replace(
            prep,
            capture_timestamp_ns=200_000_001,
            prepared_timestamp_ns=200_000_001,
            result_timestamp_ns=200_000_001,
        ),
        True,
    )
    assert closing.gripper_angles_deg == (90.0, 90.0)
    complete = sequence._step_near_field_grasp(
        300_000_001,
        plan.forward_distance_mm / 1000.0,
        replace(
            prep,
            capture_timestamp_ns=300_000_001,
            prepared_timestamp_ns=300_000_001,
            result_timestamp_ns=300_000_001,
        ),
        True,
    )
    assert complete.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert complete.reason == "near_field_grasp_complete_start_safe_zone_d1_line"
    if max_targets == 1:
        assert not sequence._greedy_scan_attempted
        assert sequence._maybe_begin_greedy_opportunity(305_000_001) is None


def test_extra_opening_is_held_during_forward_and_ends_at_closing() -> None:
    sequence = _sequence(transports=1)
    plan = selector(extra_open_deg=7.0).select(
        (target(cls=TargetClass.BLACK_CORE),),
        policy=sequence.near_field_policy,
    ).plan
    assert plan is not None
    prep = _preparation(plan)
    opening = sequence._step_near_field_grasp(0, 0.0, prep, True)
    assert opening.gripper_angles_deg == plan.opening_servo_angles_deg
    forward = sequence._step_near_field_grasp(100_000_001, 0.0, prep, True)
    assert forward.gripper_angles_deg == plan.opening_servo_angles_deg
    _stationary_pickup_at(sequence, 200_000_001, plan.forward_distance_mm / 1000)
    closing = sequence._step_near_field_grasp(
        200_000_001,
        plan.forward_distance_mm / 1000.0,
        replace(
            prep,
            capture_timestamp_ns=200_000_001,
            prepared_timestamp_ns=200_000_001,
            result_timestamp_ns=200_000_001,
        ),
        True,
    )
    assert closing.gripper_angles_deg == (90.0, 90.0)

    sequence._transport_target_classes = (TargetClass.BLACK_CORE,)
    carrying = sequence._decision(200_000_002, 0.2, 0.0, "black_carrying")
    assert carrying.gripper_angles_deg is None


def test_single_orange_completion_routes_to_injured_zone_endpoint() -> None:
    injured_endpoint = FieldPoint(175.0, 1137.0)
    sequence = _sequence(
        transports=1,
        config=runtime_config(safe_zone_injured_target_field=injured_endpoint),
    )
    plan = selector().select(
        (target(cls=TargetClass.ORANGE_INJURED),),
        policy=sequence.near_field_policy,
    ).plan
    assert plan is not None
    prep = _preparation(plan)

    sequence._step_near_field_grasp(0, 0.0, prep, True)
    sequence._step_near_field_grasp(100_000_001, 0.0, prep, True)
    _stationary_pickup_at(sequence, 200_000_001, plan.forward_distance_mm / 1000)
    sequence._step_near_field_grasp(
        200_000_001,
        plan.forward_distance_mm / 1000.0,
        replace(
            prep,
            capture_timestamp_ns=200_000_001,
            prepared_timestamp_ns=200_000_001,
            result_timestamp_ns=200_000_001,
        ),
        True,
    )
    complete = sequence._step_near_field_grasp(
        300_000_001,
        plan.forward_distance_mm / 1000.0,
        replace(
            prep,
            capture_timestamp_ns=300_000_001,
            prepared_timestamp_ns=300_000_001,
            result_timestamp_ns=300_000_001,
        ),
        True,
    )

    assert complete.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert sequence._safe_zone_transport_endpoint() == injured_endpoint


def test_delayed_stationary_plan_hands_off_to_unchanged_transport():
    from test_gripper_width_sequence import motion_sample
    sequence = _sequence()
    capture, now = 100_000_000, 450_000_000
    for stamp in range(0, now + 1, 10_000_000):
        sequence.observe_grasp_motion(motion_sample(stamp))
    plan = selector().select((target(timestamp=capture, frame=1),), policy=sequence.near_field_policy).plan
    prepared = replace(_preparation(plan, timestamp_ns=capture), prepared_timestamp_ns=now-20_000_000)
    opening = sequence._step_near_field_grasp(now, 0.0, prepared, True)
    assert opening.gripper_angles_deg == plan.opening_servo_angles_deg
    forward = sequence._step_near_field_grasp(now+100_000_001, 0.0, None, True)
    assert forward.linear_velocity_m_s > 0
    _stationary_pickup_at(sequence, now+200_000_001, plan.forward_distance_mm/1000)
    closing = sequence._step_near_field_grasp(now+200_000_001, plan.forward_distance_mm/1000, None, True)
    assert closing.gripper_angles_deg == (90.0, 90.0)
    complete = sequence._step_near_field_grasp(now+300_000_001, plan.forward_distance_mm/1000, None, True)
    assert complete.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert complete.reason == 'near_field_grasp_complete_start_safe_zone_d1_line'


def test_1930_search_prefers_near_orange_and_rejects_blocked_black_seed():
    sequence = _sequence(transports=1, config=runtime_config(opportunistic_single_green_enabled=True))
    sequence._near_field_grasp_config = replace(sequence._near_field_grasp_config, orange_isolation_radius_mm=100)
    sequence._latest_heading_rad = 0.0
    # 日志183066ms K0布局：近橙12、侧后绿13、远黑3及其路径中的蓝1。
    objects = [target(12,x=312.6,y=-144.5,cls=TargetClass.ORANGE_INJURED),
               target(13,x=378.4,y=-94.2), target(3,x=700,y=311.2,cls=TargetClass.BLACK_CORE),
               target(1,x=434.1,y=205.8,cls=TargetClass.BLUE_DANGER)]
    sequence._tracker.update(0, [replace(t.observation, ground_point=GroundPoint(801.1,311.2))
                                 if t.track_id == 3 else t.observation for t in objects])
    found = sequence._find_approach_seed(0)
    assert found is not None and found.target_class is TargetClass.ORANGE_INJURED
    sequence.state = MatchState.SEARCH_CLUSTER
    decision = sequence._step_search_cluster(0, 0.0)
    assert decision.selected_track_id == found.track_id
    assert sequence.state is MatchState.TRANSPORT_ALIGN_GREEN


def test_approach_seed_keeps_target_despite_repeated_corridor_intruders():
    sequence = _sequence(transports=1)
    sequence._latest_heading_rad = 0.0
    for frame in range(12):
        stamp = frame * 100_000_000
        sequence._tracker.update(stamp, [target(1,x=700,y=311*700/801,cls=TargetClass.BLACK_CORE,
            timestamp=stamp,frame=frame).observation, target(2,x=434,y=205,cls=TargetClass.BLUE_DANGER,
            timestamp=stamp,frame=frame).observation])
        assert sequence._find_approach_seed(stamp) is not None


def test_formal_far_alignment_uses_confirmed_track_without_ten_frame_wait():
    sequence = _sequence(transports=1, config=runtime_config(action_settle_time_s=0))
    sequence._latest_heading_rad = 0.0
    sequence._tracker.update(10, [target(x=650,y=100,timestamp=10,frame=1).observation])
    seed = sequence._find_approach_seed(10)
    assert seed is not None
    sequence._begin_green_transport(10, seed, group_preview=True)
    decision = sequence._step_align_green(10)
    assert sequence._green_reference is not None
    assert decision.reason != 'green_collecting_10_point_reference'
    assert decision.angular_velocity_rad_s > 0


def test_reapproach_allows_same_navigation_contact_as_search_seed():
    sequence = _sequence(transports=1)
    sequence._latest_heading_rad = 0.0
    sequence._tracker.update(10, [target(x=650,y=100,timestamp=10,frame=1).observation,
                                target(2,x=350,y=50,cls=TargetClass.BLUE_DANGER,timestamp=10,frame=1).observation])
    assert sequence._find_approach_seed(10) is not None
    assert sequence._find_far_reapproach_target(10) is not None


def _complete_supply_pickup(sequence, members, *, now=0):
    if sequence._near_field_pickup.motion_evidence.latest is not None:
        _stationary_pickup_at(sequence, now, 0.)
    plan = selector().select(members, policy=sequence.near_field_policy).plan
    assert plan is not None
    prep = _preparation(plan, session_id=sequence.near_field_session_id, timestamp_ns=now)
    sequence._near_field_route = GraspRoute.DIRECT_NEAR
    sequence._step_near_field_grasp(now, 0.0, prep, True)
    sequence._step_near_field_grasp(now + 100_000_001, 0.0, None, True)
    _stationary_pickup_at(sequence, now + 200_000_001, plan.forward_distance_mm / 1000)
    return sequence._step_near_field_grasp(now + 200_000_001, plan.forward_distance_mm / 1000, None, True)


def test_greedy_supply_completion_scans_and_accumulates_to_three():
    sequence = _sequence(transports=1)
    sequence._latest_heading_rad = 0.0
    complete = _complete_supply_pickup(sequence, (target(cls=TargetClass.BLACK_CORE),))
    assert complete.state is MatchState.TRANSPORT_GREEDY_SCAN
    assert complete.gripper_posture is GripperPosture.CLOSED
    assert sequence.near_field_policy.max_targets == 2
    assert TargetClass.ORANGE_INJURED not in sequence.near_field_policy.allowed_classes
    sequence._begin_near_field_grasp(400_000_000)
    assert sequence._transport_target_classes == (TargetClass.BLACK_CORE,)
    complete = _complete_supply_pickup(sequence, (
        target(i=2, x=300, y=-15, timestamp=400_000_000),
        target(i=3, x=300, y=15, timestamp=400_000_000),
    ), now=400_000_000)
    assert complete.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert len(sequence._transport_target_classes) == 3
    assert not sequence._greedy_active


@pytest.mark.parametrize('reason', ['blocked', 'timeout'])
def test_greedy_failure_returns_with_existing_load(reason):
    sequence = _sequence(transports=1)
    sequence._transport_target_classes = (TargetClass.BLACK_CORE,)
    sequence._begin_greedy_scan(0)
    sequence._begin_near_field_grasp(1)
    decision = sequence._route_after_near_field_failure(2, reason=reason, geometric_block=reason == 'blocked')
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert sequence._transport_target_classes == (TargetClass.BLACK_CORE,)


def test_greedy_scan_times_out_and_does_not_reuse_capture_frame():
    sequence = _sequence(transports=1)
    sequence._latest_heading_rad = 0.0
    sequence._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    sequence._tracker.update(10, [target(timestamp=10).observation])
    sequence._begin_greedy_scan(10)
    scanning = sequence._step_greedy_scan(11, 0.0)
    assert scanning.state is MatchState.TRANSPORT_GREEDY_SCAN
    assert scanning.angular_velocity_rad_s != 0
    done = sequence._step_greedy_scan(1_000_000_000_000, 0.0)
    assert done.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert done.reason == 'greedy_return:scan_timeout'


def test_greedy_scan_found_supply_enters_global_alignment_chain():
    sequence = _sequence(transports=1)
    sequence._latest_heading_rad = 0.0
    sequence._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    sequence._begin_greedy_scan(0)
    sequence._tracker.update(10, [target(timestamp=10).observation])
    decision = sequence._step_greedy_scan(10, 0.0)
    # 命中即走全局夹取前置链：目标被选中并成为近场交接先验，对准由实际几何
    # 决定（需要时反向），不再重开一次自由选组会话。
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert decision.selected_track_id == 1
    # 近场链路在远场只携带闭合夹爪接近，开口仍由近场计划决定。
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert sequence.selected_track_id == 1
    assert sequence._transport_target_classes == (TargetClass.GREEN_SUPPLY,)


@pytest.mark.parametrize('members', [
    (target(i=1), target(i=2, y=25)),
    (target(cls=TargetClass.ORANGE_INJURED),),
    (target(x=110),),
])
def test_greedy_rejects_over_capacity_orange_and_carried_plans(members):
    sequence = _sequence(transports=1)
    sequence._transport_target_classes = (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE)
    sequence._begin_greedy_scan(0)
    sequence._begin_near_field_grasp(1)
    plan = selector().select(members).plan
    assert plan is not None
    decision = sequence._step_near_field_grasp(2, 0.0, _preparation(plan, session_id=sequence.near_field_session_id), True)
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert len(sequence._transport_target_classes) == 2


def test_greedy_supplementary_pickup_returns_without_rescanning():
    sequence = _sequence(transports=1)
    scan = _complete_supply_pickup(sequence, (target(),))
    assert scan.state is MatchState.TRANSPORT_GREEDY_SCAN
    now = 2_000_000_000
    sequence._begin_near_field_grasp(now)
    decision = _complete_supply_pickup(
        sequence,
        (
            target(i=2, timestamp=now),
            target(i=3, timestamp=now, y=25),
        ),
        now=now,
    )
    # 补夹命中一次就累计并直接返程，不再重复整圈扫描。
    assert len(sequence._transport_target_classes) == 3
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert decision.reason == 'greedy_return:supplementary_pickup_complete'
    assert not sequence._greedy_active


def test_greedy_scan_finishes_configured_rotation():
    sequence = _sequence(transports=1)
    sequence._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    sequence._latest_heading_rad = 0.0
    sequence._begin_greedy_scan(0)
    import math
    for index in range(1, 9):
        decision = sequence._step_greedy_scan(index, -index * math.pi / 4)
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert decision.reason == 'greedy_return:scan_complete'


@pytest.mark.parametrize('cls', [TargetClass.BLUE_DANGER, TargetClass.ORANGE_INJURED])
def test_greedy_scan_ignores_non_supply_targets(cls):
    sequence = _sequence(transports=1)
    sequence._latest_heading_rad = 0.0
    sequence._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    sequence._begin_greedy_scan(0)
    sequence._tracker.update(10, [target(timestamp=10, cls=cls).observation])
    assert sequence._step_greedy_scan(10, 0.0).state is MatchState.TRANSPORT_GREEDY_SCAN


def _greedy_scan_velocity(sequence, frame_sequence, timestamp_ns, *observations_):
    sequence._latest_perception = snapshot(frame_sequence, timestamp_ns, *observations_)
    return sequence._greedy_scan_angular_velocity_rad_s()


def test_greedy_scan_uses_empty_speed_only_without_usable_supply_information():
    sequence = _sequence(transports=1)
    sequence._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    scan_velocity = sequence.config.close_gripper_spin_angular_velocity_rad_s
    empty_velocity = sequence.config.cluster_search_empty_angular_velocity_rad_s
    assert abs(empty_velocity) > abs(scan_velocity)

    # 只有蓝色、已交付物资或没有主相机有效目标时按全局空场速度快速转动。
    assert _greedy_scan_velocity(sequence, 1, 10) == pytest.approx(
        empty_velocity
    )
    assert _greedy_scan_velocity(
        sequence,
        1,
        10,
        observation(1, 10, GroundPoint(300.0, 0.0), target_class=TargetClass.BLUE_DANGER),
    ) == pytest.approx(empty_velocity)
    assert _greedy_scan_velocity(
        sequence,
        1,
        10,
        observation(
            1,
            10,
            GroundPoint(174.4, 0.0),
        ),
    ) == pytest.approx(scan_velocity)

    # 近距离爪外新目标同样是可补夹信息，不按 K0.x 排除。
    # 出现可补夹的绿/黑信息后回到闭爪扫描速度，不快速掠过候选。
    assert _greedy_scan_velocity(
        sequence,
        1,
        10,
        observation(1, 10, GroundPoint(300.0, 0.0)),
    ) == pytest.approx(scan_velocity)
    assert _greedy_scan_velocity(
        sequence,
        1,
        10,
        observation(1, 10, GroundPoint(300.0, 0.0), target_class=TargetClass.BLACK_CORE),
    ) == pytest.approx(scan_velocity)
    # 没有地面点就无法证明它已被收拢，按新物资候选保守处理，保持扫描速度。
    assert _greedy_scan_velocity(
        sequence,
        1,
        10,
        replace(
            observation(1, 10, GroundPoint(300.0, 0.0)),
            ground_point=None,
        ),
    ) == pytest.approx(scan_velocity)


def test_greedy_scan_rotates_fast_while_no_supply_is_visible():
    sequence = _sequence(transports=1)
    sequence._latest_heading_rad = 0.0
    sequence._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    sequence._begin_greedy_scan(0)
    sequence._latest_perception = snapshot(1, 10)
    decision = sequence._step_greedy_scan(10, 0.0)
    assert decision.state is MatchState.TRANSPORT_GREEDY_SCAN
    assert decision.angular_velocity_rad_s == pytest.approx(
        sequence.config.cluster_search_empty_angular_velocity_rad_s
    )
    # 速度切换不改变扫描方向。
    assert (
        decision.angular_velocity_rad_s
        * sequence.config.close_gripper_spin_angular_velocity_rad_s
        > 0.0
    )


def test_greedy_scan_completes_at_configured_rotation_budget():
    sequence = _sequence(transports=1)
    sequence._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    sequence._latest_heading_rad = 0.0
    sequence._begin_greedy_scan(0)
    budget = sequence.config.spin_angle_rad
    steps = int(math.ceil(budget / (math.pi / 4.0)))
    decision = None
    for index in range(1, steps + 1):
        decision = sequence._step_greedy_scan(index, -index * math.pi / 4)
    assert decision is not None
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert decision.reason == 'greedy_return:scan_complete'
    # 预算按实际累计转角结算：刚好达到预算即结束，不提前也不拖满。
    assert steps * math.pi / 4 >= budget
    assert (steps - 1) * math.pi / 4 < budget


def test_formal_match_config_uses_270_degree_greedy_scan_budget():
    match_config = load_runtime_config("configs/runtime.match.yaml")

    assert match_config.match.spin_angle_rad == pytest.approx(
        math.radians(270.0)
    )
    assert match_config.match.spin_angle_rad < 2.0 * math.pi
    assert abs(
        match_config.match.cluster_search_empty_angular_velocity_rad_s
    ) > abs(match_config.match.close_gripper_spin_angular_velocity_rad_s)


def test_greedy_confirmation_timeout_returns_without_far_reapproach(monkeypatch):
    sequence = _sequence(transports=1)
    sequence._transport_target_classes = (TargetClass.BLACK_CORE,)
    sequence._begin_greedy_scan(0)
    sequence._begin_near_field_grasp(1)
    monkeypatch.setattr(sequence, '_find_far_reapproach_target', lambda *_: pytest.fail('loaded robot must not reapproach'))
    sequence._step_near_field_grasp(2, 0.0, None, None)
    decision = sequence._step_near_field_grasp(10_000_000_000, 0.0, None, None)
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert sequence._transport_target_classes == (TargetClass.BLACK_CORE,)
