"""A frozen pickup must not move its checked endpoint on every control poll."""
from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.geometry.types import FieldPoint
from test_gripper_width_sequence import motion_sample, start
from test_match_near_field import _sequence
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, O, near


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_delayed_worker_plan_keeps_fixed_endpoint_and_completes_orange_pickup(
    poll_ms, delay_ms, period_ms,
):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select((target(x=400, cls=O),)).plan
    assert plan is not None
    flow._latest_heading_rad = 0.0
    margin = flow._robot_path_clearance_mm()
    high_x = flow._physical_field_bounds()[1] - margin
    # The actual stroke ends inside the boundary. Reapplying the whole stroke
    # from a moving pose crosses it before the orange reaches the gripper.
    start_x = high_x - plan.forward_distance_mm - 30.0
    flow._fallback_field_position = FieldPoint(start_x, 0.0)
    assert flow.near_field_plan_path_clear(plan, 0.0) is True
    start(pickup, plan)
    distance = speed = 0.0
    latest = None
    closed_ms = None
    for ms in range(poll_ms, 8000, poll_ms):
        distance += speed * poll_ms / 1000.0
        flow._fallback_field_position = FieldPoint(start_x + distance * 1000, 0.0)
        if ms % 10 == 0:
            pickup.observe_motion(motion_sample(ms * 1_000_000,
                count=10000 + round(distance * 100000)))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            # Slow near observations and blinking outside danger cannot
            # substitute for the frozen stroke's remaining encoder distance.
            latest = near(ms, (O, B) if ms // period_ms % 2 else (O,),
                          inside=False, enclosed=False, capture_ms=ms-delay_ms)
        clear = flow.near_field_plan_path_clear(plan, 0.0, cumulative_distance_m=distance)
        assert clear is True
        decision = pickup.step(ms * 1_000_000, None, cumulative_distance_m=distance,
            path_clear=clear, heading_rad=0.0, near_observation=latest, first_delivery=False)
        assert decision.state is not State.ABORTED
        speed = decision.linear_velocity_m_s
        if decision.gripper_angles_deg == pickup.closed_angles:
            closed_ms = ms
            break
    assert closed_ms is not None
    assert pickup.progress_mm(distance) >= plan.forward_distance_mm - pickup.stop_tolerance_m * 1000
    assert pickup.state is State.VERIFY_CARGO


@pytest.mark.parametrize("state", [State.OPENING, State.FORWARD, State.STOPPING])
def test_remaining_path_still_rejects_actual_field_or_safe_zone_intrusion(state):
    flow = _sequence(transports=1)
    pickup = flow._near_field_pickup
    plan = selector().select((target(x=400, cls=O),)).plan
    assert plan is not None
    start(pickup, plan)
    pickup.state = state
    flow._fallback_field_position = FieldPoint(1600.0, 0.0)
    assert flow.near_field_plan_path_clear(plan, 0.0, cumulative_distance_m=.1) is False
    flow._fallback_field_position = FieldPoint(0.0, 1400.0)
    assert flow.near_field_plan_path_clear(plan, math.pi / 2, cumulative_distance_m=.1) is False


def test_active_path_uses_frozen_plan_heading_and_requires_actual_odometry():
    flow = _sequence(transports=1)
    pickup = flow._near_field_pickup
    plan = selector().select((target(x=400, cls=O),)).plan
    assert plan is not None
    start(pickup, plan)
    assert flow.near_field_plan_path_clear(plan, 0.0) is None
    flow._fallback_field_position = FieldPoint(0.0, 0.0)
    pickup._forward_heading_rad = 0.0
    # A stale preparation's alignment must not rotate the frozen action again.
    stale = replace(plan, alignment_angle_rad=math.pi / 2, forward_distance_mm=2000.)
    assert flow.near_field_plan_path_clear(stale, math.pi / 2, cumulative_distance_m=.1) is True
