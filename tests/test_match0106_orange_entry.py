"""A checked orange endpoint closes before any additional entry correction."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import GraspRoute, MatchState, GripperPosture
from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.near_gripper import closure_ready
from rescue_vision.geometry.types import FieldPoint
from test_actual_near_cargo import closed_transport
from test_half_clamped_cargo import half_observation
from test_near_gripper_control import O, near
from test_near_field_grasp import selector, target
from test_gripper_width_sequence import start, motion_sample
from test_match import make_static_map


def test_majority_occupied_orange_with_real_half_evidence_is_not_ready_to_close_early():
    evidence=near(700,(O,))
    evidence=replace(evidence,targets=(replace(evidence.targets[0],half_clamped=True,
        tip_front_fraction=.189,tip_rear_fraction=.79,closed_overlap_fraction=.79),))
    assert not closure_ready(evidence,(O,))
    assert closure_ready(near(700,(O,)),(O,))


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms',[(5,300,250),(10,600,400)])
def test_stopped_orange_endpoint_closes_with_half_evidence_without_extra_stroke(poll_ms,delay_ms,period_ms):
    flow=closed_transport()
    flow._transport_target_classes=()
    flow._greedy_active=False
    flow._breakup_static_map=make_static_map()
    flow._fallback_field_position=FieldPoint(0.,0.)
    flow._latest_heading_rad=0.
    flow._record_pose_history(0,0.,0.)
    flow.near_camera_control=True
    flow.state=MatchState.TRANSPORT_NEAR_FIELD_GRASP
    flow._near_field_route=GraspRoute.DIRECT_NEAR
    pickup=flow._near_field_pickup
    pickup.reset()
    pickup.near_camera_control=True
    plan=selector().select((target(1,cls=O,x=300),)).plan
    start(pickup,plan)
    distance=plan.forward_distance_mm/1000
    flow._near_gripper_command_closed=False
    flow._near_gripper_closed_floor_ns=None
    for ms in range(500,901,10):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
    evidence=half_observation(900,(),O,capture_ms=900-delay_ms)
    assert not closure_ready(evidence,(O,))
    decision=flow.step(900_000_000,perception=None,near_observation=evidence,
        heading_rad=0.,cumulative_distance_m=distance,
        left_speed_feedback_m_s=0.,right_speed_feedback_m_s=0.)
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.gripper_angles_deg == pickup.closed_angles
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.
    assert pickup.state is State.VERIFY_CARGO
    assert pickup._phase_ns == 900_000_000
    assert pickup.active_plan is plan and pickup.result is None
    # More control polls and flickering/late half images cannot extend the stroke.
    for ms in range(900+poll_ms,990,poll_ms):
        if ms%10==0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000))
        decision=flow.step(ms*1_000_000,perception=None,near_observation=evidence,
            heading_rad=0.,cumulative_distance_m=distance,
            left_speed_feedback_m_s=0.,right_speed_feedback_m_s=0.)
        assert decision.linear_velocity_m_s == 0.
        assert pickup.active_plan is plan
        assert flow._transport_target_classes == ()
