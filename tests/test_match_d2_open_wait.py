"""D2 opening waits 100 ms independently of perception and other settles."""
from __future__ import annotations

import math

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from test_match import make_sequence, observation, runtime_config, snapshot, start_sequence


@pytest.mark.parametrize("dt,latency,interval", [(0.005, 0.3, 0.25), (0.01, 0.6, 0.4)])
@pytest.mark.parametrize("turn_rad", [0.0, 0.2])
@pytest.mark.parametrize("settle_s", [0.0, 0.05])
def test_d2_open_wait_is_100_ms_before_turn_or_close(dt, latency, interval, turn_rad, settle_s):
    seq = make_sequence(
        config=runtime_config(action_settle_time_s=settle_s),
        initial_field_position=FieldPoint(-165, 1000),
    )
    start_sequence(seq)
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = "stopping_before_d2_opening"

    def scene(frame, stamp, pose):
        # Delayed, unrelated peripheral detections flicker during the action.
        return snapshot(frame, stamp, *(
            (observation(frame, stamp, GroundPoint(800, 600)),) if frame % 2 else ()
        ))

    plant = MotionPlant(seq, heading=math.pi / 2 - turn_rad, dt=dt,
        latency_s=latency, frame_interval_s=interval, perception=scene)
    opened = plant.until(lambda d: d.reason == "safe_zone_d2_reached_start_opening", seconds=0.2)
    deadline_ns = opened.timestamp_ns + 100_000_000
    assert seq._action_settle_until_ns == deadline_ns
    while plant.time_ns < deadline_ns:
        decision = plant.tick()
        if decision.timestamp_ns < deadline_ns:
            assert decision.gripper_posture is GripperPosture.OPEN
            assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.0
    # The first turn (or immediate close/forward when aligned) starts exactly at
    # the deadline, before the first delayed perception result can arrive.
    assert plant.time_ns == deadline_ns
    assert plant.latest is None
    if turn_rad:
        assert plant.decision.angular_velocity_rad_s != 0.0
        assert plant.decision.gripper_posture is GripperPosture.OPEN
    closed = plant.until(lambda d: d.gripper_posture is GripperPosture.CLOSED
        and d.linear_velocity_m_s > 0.0, seconds=2)
    assert closed.timestamp_ns >= deadline_ns
    assert closed.state is MatchState.TRANSPORT_FORWARD


def test_other_action_settle_still_uses_configured_duration():
    seq = make_sequence(config=runtime_config(action_settle_time_s=0.05))
    assert seq._begin_action_settle(1_000_000_000, "safe_before_d1_line")
    assert seq._action_settle_until_ns == 1_050_000_000
