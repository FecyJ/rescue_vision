from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState
from rescue_vision.app.match import GraspRoute, MatchState
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception.types import TargetClass
from test_gripper_width_sequence import motion_sample
from test_match_near_field import _preparation, _sequence
from test_near_field_grasp import selector, target


def stopped_frame_sequence():
    sequence = _sequence(transports=1, max_observation_age_ms=800.0)
    pickup = sequence._near_field_pickup
    pickup.alignment_timeout_ns = 1_200_000_000
    pickup.motion_evidence.max_gyro_rad_s = 0.06
    pickup.motion_evidence.exit_gyro_rad_s = 0.12
    pickup.motion_evidence.encoder_tolerance_counts = 40
    sequence._near_field_grasp_config = replace(sequence._near_field_grasp_config, alignment_timeout_ms=1200.0)
    sequence._adopt_grasp_task(0, track_id=1, target_class=TargetClass.GREEN_SUPPLY,
                              point=GroundPoint(300, 100), field=None)
    sequence._latest_heading_rad = 0.0
    for stamp in range(0, 200_000_001, 10_000_000):
        sequence.observe_grasp_motion(motion_sample(stamp, gyro=45_000))
    plan = selector().select((target(x=300, y=100, timestamp=100_000_000, frame=1),)).plan
    assert plan is not None and plan.alignment_angle_rad > 0
    prepared = replace(_preparation(plan, timestamp_ns=100_000_000), prepared_timestamp_ns=200_000_000)
    first = sequence._step_near_field_grasp(200_000_000, 0.0, prepared, True)
    assert first.angular_velocity_rad_s > 0
    assert pickup.state is GripperWidthPickupState.ALIGNING
    return sequence, plan.alignment_angle_rad


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
def test_turn_braking_and_drift_do_not_consume_post_settle_frame_window(poll_ms, frame_ms, delay_ms):
    sequence, angle = stopped_frame_sequence()
    pickup = sequence._near_field_pickup
    queue = []
    latest = None
    opened_ns = None
    for ms in range(200 + poll_ms, 3500, poll_ms):
        now = ms * 1_000_000
        sequence._latest_heading_rad = angle * min(1.0, (ms - 200) / 700)
        count = min(ms, 1300) * 20
        sequence.observe_grasp_motion(motion_sample(now, count=count, gyro=150_000 if ms < 1300 else 45_000))
        window = sequence.near_field_observation_window_open(now)
        if ms % frame_ms == 0 and window:
            plan = selector().select((target(x=300, timestamp=now, frame=ms),)).plan
            assert plan is not None and plan.alignment_angle_rad == 0
            prepared = replace(_preparation(plan, timestamp_ns=now), checked_member_ids=plan.member_ids,
                               prepared_timestamp_ns=now + delay_ms * 1_000_000)
            queue.append((ms + delay_ms, prepared))
        while queue and queue[0][0] <= ms:
            _, latest = queue.pop(0)
        decision = sequence._step_near_field_grasp(now, 0.0, latest, True)
        assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, (ms, decision.reason)
        if pickup.post_settle_started_ns is not None:
            assert pickup.post_settle_started_ns >= 1_420_000_000
            assert sequence._near_field_confirmation_started_ns == pickup.post_settle_started_ns
        if pickup.state is GripperWidthPickupState.OPENING:
            opened_ns = now
            assert latest.capture_timestamp_ns >= pickup.post_settle_started_ns
            # Result delivery alone advances control; a camera frame need not arrive this poll.
            assert ms % frame_ms != 0
            break
    assert opened_ns is not None and opened_ns < 3_000_000_000
    forward = sequence._step_near_field_grasp(opened_ns + 100_000_001, 0.0, None, True)
    assert forward.linear_velocity_m_s > 0


def test_confirmed_current_plan_commits_after_old_deadline_and_two_turns():
    sequence, _ = stopped_frame_sequence()
    pickup = sequence._near_field_pickup
    pickup._alignment_finished = True
    pickup._alignment_completed_ns = 900_000_000
    pickup._alignment_stop_accounted = True
    pickup._alignment_attempts = 2
    pickup.post_settle_started_ns = 2_000_000_000
    pickup.alignment_motion_allowance_ns = 1_800_000_000
    for stamp in range(210_000_000, 3_250_000_001, 10_000_000):
        sequence.observe_grasp_motion(motion_sample(stamp))
    plan = selector().select((target(timestamp=3_000_000_000, frame=2),)).plan
    assert plan is not None and plan.alignment_angle_rad == 0
    prepared = replace(_preparation(plan, timestamp_ns=3_000_000_000),
                       checked_member_ids=pickup.locked_ids, prepared_timestamp_ns=3_240_000_000,
                       confirmation_count=1, confirmation_required=1)
    decision = sequence._step_near_field_grasp(3_250_000_000, 0.0, prepared, True)
    assert pickup.state is GripperWidthPickupState.OPENING, decision.reason
    assert pickup.active_plan is plan


@pytest.mark.parametrize("failure", ["moving", "invalid_telemetry", "no_post_settle_frame"])
def test_post_turn_wait_has_a_real_exit_without_new_evidence(failure):
    sequence, angle = stopped_frame_sequence()
    pickup = sequence._near_field_pickup
    exited = None
    for ms in range(210, 4000, 10):
        now = ms * 1_000_000
        sequence._latest_heading_rad = angle
        count = ms * 20 if failure == "moving" else 0
        flags = SensorFlags(0) if failure == "invalid_telemetry" else None
        sequence.observe_grasp_motion(motion_sample(now, count=count, gyro=0, flags=flags))
        decision = sequence._step_near_field_grasp(now, 0.0, None, True)
        if decision.state is not MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            exited = decision
            break
    assert exited is not None
    assert exited.state in {MatchState.SEARCH_CLUSTER, MatchState.TRANSPORT_ALIGN_GREEN}
    assert pickup.active_plan is None
    assert sequence.near_field_route is GraspRoute.RESELECT


def test_pre_settle_frame_cannot_commit_even_with_completed_confirmation():
    sequence, angle = stopped_frame_sequence()
    pickup = sequence._near_field_pickup
    for ms in range(210, 1100, 10):
        now = ms * 1_000_000
        sequence._latest_heading_rad = angle
        sequence.observe_grasp_motion(motion_sample(now, count=3000, gyro=0))
        sequence._step_near_field_grasp(now, 0.0, None, True)
    assert pickup.post_settle_started_ns is not None
    capture = pickup.post_settle_started_ns - 1
    plan = selector().select((target(timestamp=capture, frame=2),)).plan
    assert plan is not None
    prepared = replace(_preparation(plan, timestamp_ns=capture), prepared_timestamp_ns=1_090_000_000)
    decision = sequence._step_near_field_grasp(1_090_000_000, 0.0, prepared, True)
    assert pickup.active_plan is None
    assert "post_settle_frame" in decision.reason
