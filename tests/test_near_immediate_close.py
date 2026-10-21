"""Visual closure is immediate; stop evidence governs the next motion only."""
from __future__ import annotations

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from test_gripper_width_sequence import motion_sample, sequence, start
from test_near_envelope_stop import occupied
from test_near_field_grasp import selector, target
from test_near_gripper_control import near


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_moving_visual_trigger_closes_now_and_keeps_original_command_time(poll_ms):
    pickup = sequence(near_camera_control=True, max_observation_age_ms=1200)
    plan = selector().select((target(x=440),)).plan
    start(pickup, plan)
    pickup.observe_motion(motion_sample(180_000_000, count=0))
    pickup.observe_motion(motion_sample(190_000_000, count=100))
    pickup.observe_motion(motion_sample(200_000_000, count=200))
    assert pickup.motion_evidence.stationary_since(200_000_000) is None
    triggered = pickup.step(200_000_000, None, cumulative_distance_m=.02,
                            near_observation=occupied(200, capture_ms=100))
    assert triggered.state is State.STOPPING
    assert triggered.gripper_angles_deg == pickup.closed_angles and triggered.soft_brake
    assert pickup.result is None
    assert "close_and_brake" in triggered.reason
    assert "close_command_ns=200000000" in triggered.reason
    # Continue receiving real motion for 150 ms after closure, without images.
    for ms in range(200 + poll_ms, 700, poll_ms):
        if ms % 10 == 0:
            pickup.observe_motion(motion_sample(ms * 1_000_000, count=min(ms, 350) * 10))
        decision = pickup.step(ms * 1_000_000, None, cumulative_distance_m=.02)
        assert decision.gripper_angles_deg == pickup.closed_angles
        if ms <= 350:
            assert pickup.result is None and decision.state is State.STOPPING
        if pickup.result is not None:
            assert pickup.result.completed_timestamp_ns == 200_000_000
            assert pickup._near_capture_floor_ns == 300_000_000
            assert pickup.motion_evidence.stationary_since(ms * 1_000_000) is not None
            break
    else:
        pytest.fail("closed-jaw braking failed to hand off after a real stop")
    # Close-travel filtering uses submission time, even when stopping took longer.
    assert not pickup.confirm_observed_cargo(700_000_000, near(700, capture_ms=250),
                                           first_delivery=False, capacity=3)
    assert pickup.confirm_observed_cargo(700_000_000, near(700, capture_ms=350),
                                        first_delivery=False, capacity=3)


def test_visual_entry_during_endpoint_braking_closes_without_extending_stop_deadline():
    pickup = sequence(near_camera_control=True)
    plan = selector().select((target(x=440),)).plan
    start(pickup, plan)
    distance = plan.forward_distance_mm / 1000
    endpoint = pickup.step(100_000_000, None, cumulative_distance_m=distance)
    assert endpoint.state is State.STOPPING and endpoint.gripper_angles_deg is None
    deadline = pickup._near_wait_deadline_ns
    visual = pickup.step(200_000_000, None, cumulative_distance_m=distance,
                         near_observation=occupied(200))
    assert visual.state is State.STOPPING and visual.gripper_angles_deg == pickup.closed_angles
    assert pickup._near_wait_deadline_ns == deadline
    assert pickup.step(deadline, None, cumulative_distance_m=distance).state is State.ABORTED


def test_new_pickup_discards_previous_close_command_time():
    pickup = sequence(near_camera_control=True)
    plan = selector().select((target(x=440),)).plan
    start(pickup, plan)
    closed = pickup.step(200_000_000, None, cumulative_distance_m=.02,
                         near_observation=occupied(200))
    assert closed.gripper_angles_deg == pickup.closed_angles
    pickup.reset()
    assert pickup._close_command_ns is None
    next_plan = selector().select((target(i=2, x=400),)).plan
    opened = start(pickup, next_plan)
    assert opened.gripper_angles_deg == pickup.grasp_angles_for_plan(next_plan)
    assert opened.linear_velocity_m_s > 0
