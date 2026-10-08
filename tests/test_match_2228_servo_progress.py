"""2228: a reachable black/green grasp must survive its contact bias."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState
from rescue_vision.perception import TargetClass
from test_match_near_field import _sequence, _preparation
from test_near_field_grasp import selector, target
from test_gripper_width_sequence import motion_sample


@pytest.mark.parametrize('angles,expected', [
    ((78.0613, 176.6561), (79.0613, 180.0)),
    ((94.0, 110.0), (91.0, 119.0)),
    ((70.0, 110.0), (71.0, 119.0)),
])
def test_black_contact_bias_uses_remaining_servo_travel(angles, expected):
    seq = _sequence(transports=1)
    seq._near_field_pickup.max_inward_angle_deg = 5.0
    plan = selector().select((target(cls=TargetClass.BLACK_CORE),),
                             policy=seq.near_field_policy).plan
    assert plan is not None
    plan = replace(plan, opening_servo_angles_deg=angles)
    assert seq._near_field_pickup.grasp_angles_for_plan(plan) == expected


@pytest.mark.parametrize('poll_ms,delay_ms,interval_ms', [(5, 300, 250), (10, 600, 400)])
def test_saturated_black_opening_advances_to_forward_without_reselection(poll_ms, delay_ms, interval_ms):
    seq = _sequence(transports=1, max_observation_age_ms=1200)
    seq._latest_heading_rad = 0.0
    for ms in range(0, 101, 10):
        seq.observe_grasp_motion(motion_sample(ms*1_000_000))
    plan = selector().select((target(cls=TargetClass.BLACK_CORE, timestamp=100_000_000),),
                             policy=seq.near_field_policy).plan
    assert plan is not None
    plan = replace(plan, opening_servo_angles_deg=(78.0613, 176.6561))
    preparation = _preparation(plan, timestamp_ns=100_000_000)
    session = seq.near_field_session_id
    # Different-rate producer: a delayed prepared frame remains unchanged
    # between polls. Once accepted it belongs to the active pickup action.
    for ms in range(110, delay_ms + 600, poll_ms):
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(ms*1_000_000))
        if ms < 100+delay_ms:
            continue
        latest = replace(preparation,
                         prepared_timestamp_ns=(100+delay_ms)*1_000_000,
                         result_timestamp_ns=(100+delay_ms)*1_000_000)
        decision = seq._step_near_field_grasp(ms*1_000_000, 0.0, latest, True)
        assert seq.near_field_session_id == session
        assert 'servo_command_out_of_range' not in decision.reason
        if (decision.linear_velocity_m_s > 0
                and seq._near_field_pickup.state is GripperWidthPickupState.FORWARD):
            assert ms < 100 + delay_ms + interval_ms
            assert seq._near_field_pickup.state is GripperWidthPickupState.FORWARD
            assert decision.gripper_angles_deg == (79.0613, 180.0)
            break
    else:
        pytest.fail(f'No pickup progress: {decision.reason}')


def test_green_opening_retains_geometric_angles():
    seq = _sequence(transports=1)
    plan = selector().select((target(),), policy=seq.near_field_policy).plan
    assert plan is not None
    assert seq._near_field_pickup.grasp_angles_for_plan(plan) == plan.opening_servo_angles_deg
