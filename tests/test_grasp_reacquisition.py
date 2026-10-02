from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GraspPreparationSession, GripperWidthPickupState
from rescue_vision.app.match import MatchState
from rescue_vision.app.near_field_grasp import GraspTargetTracker, NearFieldHandoffPrior
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.perception import PerceptionSnapshot
from rescue_vision.tracking import TrackingConfig
from test_gripper_width_sequence import motion_sample, snapshot_at
from test_match_breakup_latency import blink_scene, locked_near_field_sequence
from test_match_near_field import _preparation, _sequence
from test_near_field_grasp import BLACK, BLUE, GREEN, ORANGE, projector, selector, target


def session(*, frames=1):
    planner = selector(confirmation_frames=frames)
    return GraspPreparationSession(GraspTargetTracker(
        TrackingConfig(1, 80, .1, 500, 1, .1).build_tracker(), projector(), planner.config,
    ), planner)


def snapshot(timestamp_ns, targets):
    return snapshot_at(timestamp_ns // 1_000_000, timestamp_ns, targets)


def test_same_class_reappears_with_new_id_and_large_k0_shift_without_losing_confirmation():
    worker = session(frames=3)
    first = worker.update(snapshot(0, (target(x=300),)), locked_ids=None)
    assert first.selection.plan is not None
    ids = first.selection.plan.member_ids
    second = worker.update(snapshot(300_000_000, (target(x=300),)), locked_ids=ids)
    assert second.confirmation_count == 2
    missing = worker.update(snapshot(600_000_000, ()), locked_ids=ids)
    assert missing.confirmation_count == 2 and not missing.ready
    resumed = worker.update(snapshot(900_000_000, (target(99, x=440),)), locked_ids=ids)
    assert resumed.selection.plan is not None, resumed.selection.rejections
    assert resumed.ready and resumed.confirmation_count == 3
    assert resumed.selection.plan.member_ids == ids
    assert resumed.selection.plan.capture_timestamp_ns == 900_000_000
    assert resumed.selection.plan.members[0].observation.ground_point.x == 440
    assert len(resumed.targets) == 1  # The old unseen copy cannot obstruct its replacement.


def test_green_black_group_rebuilds_current_members_without_class_tuple_gate():
    worker = session()
    first = worker.update(snapshot(0, (target(x=300, y=-35), target(2, x=300, y=35, cls=BLACK))), locked_ids=None)
    assert first.selection.plan is not None
    ids = first.selection.plan.member_ids
    worker.update(snapshot(600_000_000, ()), locked_ids=ids)
    resumed = worker.update(snapshot(900_000_000, (target(8, x=440, y=-35), target(9, x=440, y=35))), locked_ids=ids)
    assert resumed.selection.plan is not None, resumed.selection.rejections
    assert resumed.ready and resumed.selection.plan.member_ids == ids
    assert all(member.observation.target_class is GREEN for member in resumed.selection.plan.members)
    assert resumed.selection.plan.forward_distance_mm > first.selection.plan.forward_distance_mm


@pytest.mark.parametrize("cls", [BLUE, ORANGE])
def test_reacquisition_cannot_replace_a_supply_with_danger_or_injured(cls):
    worker = session()
    first = worker.update(snapshot(0, (target(),)), locked_ids=None)
    ids = first.selection.plan.member_ids
    worker.update(snapshot(600_000_000, ()), locked_ids=ids)
    resumed = worker.update(snapshot(900_000_000, (target(99, cls=cls),)), locked_ids=ids)
    assert resumed.selection.plan is None or resumed.selection.plan.capture_timestamp_ns != resumed.capture_timestamp_ns


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
def test_reacquired_core_and_peripheral_flicker_deliver_an_action_without_another_image(poll_ms, frame_ms, delay_ms):
    worker = session()
    seq = _sequence(transports=1, max_observation_age_ms=800)
    pickup = seq._near_field_pickup
    initial = worker.update(snapshot(100_000_000, (target(),)), locked_ids=None, session_id=1)
    ids = initial.selection.plan.member_ids
    pickup.locked_ids = ids
    seq._near_field_confirmation_started_ns = 0
    worker.update(snapshot(400_000_000, ()), locked_ids=ids, session_id=1)
    capture = (frame_ms * 2) * 1_000_000
    scene = snapshot(capture, (target(88, x=440),))
    resumed = worker.update(scene, locked_ids=ids, session_id=1)
    assert resumed.ready and resumed.selection.plan is not None
    arrival = capture + delay_ms * 1_000_000
    prepared = replace(resumed, prepared_timestamp_ns=arrival)
    latest_capture = capture + frame_ms * 1_000_000
    core = target(88, x=440, timestamp=latest_capture, frame=10).observation
    peripheral = target(77, x=200, y=250, cls=BLACK, timestamp=latest_capture, frame=10).observation
    for now in range(0, arrival + 1, poll_ms * 1_000_000):
        seq.observe_grasp_motion(motion_sample(now))
        if now == arrival:
            seq._latest_perception = PerceptionSnapshot(10, latest_capture, arrival, (core, peripheral), None)
        opening = seq._step_near_field_grasp(now, 0.0, prepared if now == arrival else None, True)
        assert opening.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, opening.reason
    assert pickup.state is GripperWidthPickupState.OPENING, opening.reason
    assert pickup.active_plan.capture_timestamp_ns == capture
    forward = seq._step_near_field_grasp(arrival + 100_000_001, 0.0, None, True)
    assert forward.linear_velocity_m_s > 0


def test_unchecked_ready_plan_cannot_bypass_the_confirmation_deadline():
    seq = _sequence(transports=1)
    seq._near_field_pickup.locked_ids = selector().select((target(),)).plan.member_ids
    now = round(seq._near_field_handoff_timeout_ms() * 1_000_000) + 1
    plan = selector().select((target(timestamp=now, frame=1),)).plan
    seq._near_field_confirmation_started_ns = 0
    unchecked = _preparation(plan, timestamp_ns=now)
    assert not seq._near_field_pickup.can_commit_preparation(now, unchecked)
    decision = seq._step_near_field_grasp(now, 0.0, unchecked, True)
    assert seq._near_field_pickup.active_plan is None
    assert decision.reason.endswith(("confirmation_timeout", "stationary_evidence_timeout"))


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
def test_same_region_reappears_after_evidence_timeout_without_renewing_task_deadline(poll_ms, frame_ms, delay_ms):
    seq = locked_near_field_sequence()
    task = seq.grasp_task
    deadline = task.deadline_ns
    for ms in range(0, 3000, poll_ms):
        now = ms * 1_000_000
        seq.observe_grasp_motion(motion_sample(now))
        decision = blink_scene(seq, now)
        if decision.reason.startswith("near_field_reobserve_without_motion"):
            retry_ms = ms
            break
    else:
        pytest.fail("No bounded evidence timeout occurred")
    assert not seq._near_field_failures
    worker = session()
    capture = (retry_ms + frame_ms) * 1_000_000
    arrival = capture + delay_ms * 1_000_000
    scene = snapshot(capture, (target(99, x=300),))
    scene = replace(scene, result_timestamp_ns=arrival, timing=None)
    prepared = replace(worker.update(scene, locked_ids=None, session_id=seq.near_field_session_id),
                       prepared_timestamp_ns=arrival)
    assert prepared.ready
    for now in range((retry_ms + poll_ms) * 1_000_000, arrival + 1, poll_ms * 1_000_000):
        seq.observe_grasp_motion(motion_sample(now))
        seq.grasp_planning_pending = capture <= now < arrival
        if now == arrival:
            seq._latest_perception = scene
        decision = seq._step_near_field_grasp(now, 0.0, prepared if now == arrival else None, True)
        assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, decision.reason
        assert seq.grasp_task is task and task.deadline_ns == deadline
    assert seq._near_field_pickup.state is GripperWidthPickupState.OPENING, decision.reason
    forward = seq._step_near_field_grasp(arrival + 100_000_001, 0.0, None, True)
    assert forward.linear_velocity_m_s > 0


def test_latest_same_class_large_shift_does_not_veto_but_new_danger_still_does():
    seq = _sequence(transports=1)
    plan = selector().select((target(x=300),)).plan
    core = target(99, x=400, timestamp=1, frame=1).observation
    seq._latest_perception = PerceptionSnapshot(1, 1, 1, (core,), None)
    assert seq._latest_scene_preserves_grasp(plan, 1)
    blue = target(2, x=200, cls=BLUE, timestamp=2, frame=2).observation
    seq._latest_perception = PerceptionSnapshot(2, 2, 2, (core, blue), None)
    assert not seq._latest_scene_preserves_grasp(plan, 2)


def test_handoff_reacquires_same_class_after_old_id_is_only_coasting():
    worker = session()
    prior = NearFieldHandoffPrior(GREEN, GroundPoint(300, 0), 1)
    worker.tracker.update(0, (target().observation,))
    worker.tracker.set_handoff_prior(prior)
    current = worker.tracker.update(100_000_000, (target(timestamp=100_000_000, frame=1).observation,))
    assert any(item.handoff_matched for item in current)
    reacquired = worker.tracker.update(200_000_000, (target(88, x=440, timestamp=200_000_000, frame=2).observation,))
    assert any(item.observed and item.handoff_matched and item.observation.ground_point.x == 440 for item in reacquired)
