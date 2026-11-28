"""Sideways grasps get one useful turn, then accept reachable residual offset."""
from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.near_field_grasp import NearFieldGraspSelector
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.motion import GripperKinematics
from test_gripper_width_sequence import motion_sample, prep, sequence
from test_match_near_field import _preparation, _sequence
from test_near_field_grasp import BLACK, BLUE, GREEN, projector, target


def formal_selector():
    config = load_runtime_config("configs/runtime.match.yaml")
    gripper = config.motion.gripper
    return NearFieldGraspSelector(config.near_field_grasp, projector(),
        GripperKinematics(max_inward_angle_deg=gripper.max_inward_angle_deg),
        open_servo_angles_deg=(gripper.open_left_angle_deg, gripper.open_right_angle_deg),
        closed_servo_angles_deg=(gripper.closed_left_angle_deg, gripper.closed_right_angle_deg),
        target_geometry=config.perception.target_ground_geometry)


@pytest.mark.parametrize("y", [-140., 140.])
def test_side_target_near_opening_limit_gets_a_useful_turn(y):
    planner = formal_selector()
    plan = planner.select((target(x=300, y=y),)).plan
    assert plan is not None
    assert plan.alignment_angle_rad * y > 0
    assert abs(plan.alignment_angle_rad) > math.radians(10)
    assert plan.opening_servo_angles_deg[0] > planner.open_angles[0] + 10
    assert plan.opening_servo_angles_deg[1] < planner.open_angles[1] - 10


@pytest.mark.parametrize("y", [-70., 0., 70.])
def test_ordinary_side_offset_does_not_require_centering(y):
    plan = formal_selector().select((target(x=300, y=y),)).plan
    assert plan is not None and plan.alignment_angle_rad == 0


def test_wide_centered_group_is_not_forced_to_turn_by_two_large_openings():
    # Center the exterior edges: green extends 20 mm, the finals disk 40 mm.
    plan = formal_selector().select((target(1, y=-140), target(2, y=120, cls=BLACK))).plan
    assert plan is not None and plan.member_ids == (1, 2)
    assert plan.alignment_angle_rad == 0


def test_once_adjusted_policy_accepts_reachable_offset_but_rejects_unreachable_geometry():
    planner = formal_selector()
    policy = replace(planner.default_policy, allow_alignment=False)
    accepted = planner.select((target(y=140),), policy=policy).plan
    assert accepted is not None and accepted.alignment_angle_rad == 0
    rejected = planner.select((target(y=240),), policy=policy)
    assert rejected.plan is None
    danger = target(2, x=320, y=130, cls=BLUE)
    assert planner.select((target(y=140), danger), policy=policy).plan is None


def test_one_turn_group_is_not_ranked_below_every_direct_single():
    plan = formal_selector().select(tuple(target(i+1, y=y) for i, y in enumerate((100, 145, 190)))).plan
    assert plan is not None and len(plan.members) == 3
    assert plan.alignment_angle_rad > 0


def test_blocked_optional_turn_still_allows_checked_current_heading():
    planner = formal_selector()
    supply, danger = target(y=140), target(2, x=285, y=177, cls=BLUE)
    direct = planner.select((supply, danger), align=False).plan
    assert direct is not None
    selected = planner.select((supply, danger)).plan
    assert selected is not None and selected.alignment_angle_rad == 0


def test_unusable_static_path_does_not_start_alignment():
    pickup = sequence()
    plan = formal_selector().select((target(y=140),)).plan
    assert plan is not None and plan.alignment_angle_rad > 0
    decision = pickup.step(0, replace(prep(plan), checked_member_ids=None),
                           cumulative_distance_m=0, heading_rad=0., path_clear=False)
    assert decision.state is State.ABORTED
    assert not pickup.alignment_used and decision.angular_velocity_rad_s == 0


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_turn_finishes_once_then_async_current_plan_starts_without_another_image(
    poll_ms, delay_ms, period_ms,
):
    pickup = sequence(max_observation_age_ms=1200)
    planner = formal_selector()
    plan = planner.select((target(y=140),)).plan
    assert plan is not None
    first = pickup.step(0, replace(prep(plan), checked_member_ids=None),
                        cumulative_distance_m=0, heading_rad=0.)
    assert first.state is State.ALIGNING and first.angular_velocity_rad_s > 0
    # A coarse turn may leave a few degrees; exact centring is not an exit gate.
    heading = plan.alignment_angle_rad - .03
    pickup.observe_motion(motion_sample(490_000_000, gyro=300_000))
    finished = pickup.step(500_000_000, None, cumulative_distance_m=0, heading_rad=heading)
    assert finished.soft_brake and pickup._alignment_attempts == 1
    assert pickup._alignment_finished
    policy = replace(planner.default_policy, allow_alignment=False)
    capture_ms = 500 + period_ms
    residual = planner.select((target(y=140, timestamp=capture_ms*1_000_000, frame=2),), policy=policy).plan
    assert residual is not None
    prepared = replace(prep(residual, capture_ms*1_000_000),
                       prepared_timestamp_ns=(capture_ms+delay_ms)*1_000_000)
    opened = None
    for ms in range(500+poll_ms, capture_ms+delay_ms+poll_ms*3, poll_ms):
        if ms % 10 == 0:
            pickup.observe_motion(motion_sample(ms*1_000_000))
        current = prepared if ms >= capture_ms+delay_ms else None
        decision = pickup.step(ms*1_000_000, current, cumulative_distance_m=0, heading_rad=heading)
        assert pickup._alignment_attempts == 1
        assert decision.angular_velocity_rad_s == 0
        if decision.state is State.OPENING:
            opened = ms
            assert decision.linear_velocity_m_s > 0
            break
    assert opened == capture_ms+delay_ms


def test_same_grasp_task_keeps_used_turn_across_new_session_and_track_id():
    flow = _sequence(transports=1)
    point = GroundPoint(300, 140)
    flow._adopt_grasp_task(0, track_id=1, target_class=GREEN,
                          point=point, field=None)
    task = flow._grasp_task
    planner = formal_selector()
    plan = planner.select((target(y=140),), policy=flow.near_field_policy).plan
    assert plan is not None
    turn = flow._step_near_field_grasp(0, 0.0, _preparation(plan), True)
    assert turn.angular_velocity_rad_s > 0
    assert task.alignment_used
    flow._begin_near_field_grasp(100_000_000)
    assert flow._grasp_task is task
    assert not flow._near_field_pickup.alignment_used
    assert not flow.near_field_policy.allow_alignment
    task.entry_track_id = 99
    assert not flow.near_field_policy.allow_alignment
