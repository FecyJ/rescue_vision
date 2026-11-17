"""23:09: accepted asynchronous work must outlive the input observation window."""
from __future__ import annotations

from rescue_vision.motion.gyro_calibration import GyroZCalibration

from dataclasses import replace
from threading import Event

import pytest

from rescue_vision.app.gripper_width_sequence import GraspPreparation, GraspPreparationSession, GraspPreparationWorker
from rescue_vision.app.match import MatchState
from rescue_vision.app.near_field_grasp import GraspSelection, GraspTargetTracker, NearFieldHandoffPrior
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.tracking import TrackingConfig
from test_gripper_width_sequence import motion_sample, snapshot_at
from test_match_near_field import _sequence
from test_near_field_grasp import BLUE, GREEN, projector, selector, target


def planning_flow():
    flow = _sequence(transports=1)
    flow._near_field_grasp_config = replace(flow._near_field_grasp_config,
        alignment_timeout_ms=1200, no_plan_wait_ms=600)
    flow._near_field_pickup.alignment_timeout_ns = 1_200_000_000
    flow._latest_heading_rad = 0.0
    flow._latest_cumulative_distance_m = 0.0
    flow._adopt_grasp_task(0, track_id=1, target_class=GREEN,
        point=GroundPoint(300, 0), field=FieldPoint(300, 0))
    flow._begin_near_field_grasp(0, handoff_prior=NearFieldHandoffPrior(GREEN, GroundPoint(300, 0), 1))
    return flow


def prepared_plan(flow, scene, now):
    planner = selector(confirmation_frames=1)
    session = GraspPreparationSession(GraspTargetTracker(
        TrackingConfig(1, 80, .1, 500, 1, .1).build_tracker(), projector(), planner.config), planner)
    result = session.update(scene, locked_ids=None, session_id=flow.near_field_session_id,
        policy=flow.near_field_policy, stationary_since_ns=flow.grasp_stationary_since_ns(now))
    assert result.ready
    return replace(result, prepared_timestamp_ns=now)


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("at_deadline", [False, True])
def test_delayed_result_moves_without_new_frame_after_observation_window(poll_ms, delay_ms, period_ms, at_deadline):
    flow = planning_flow()
    flow._perception_interval_ns = period_ms * 1_000_000
    flow._latest_perception = snapshot_at(0, 0, (target(),))
    submitted = (100 + delay_ms) * 1_000_000
    returned = submitted + (1200 if at_deadline else 700) * 1_000_000
    deadline = submitted + 1_200_000_000
    last_scene = None
    saw_late_wait = False
    for ms in range(0, returned // 1_000_000 + 1, poll_ms):
        now = ms * 1_000_000
        flow.observe_grasp_motion(motion_sample(now))
        if now != returned and ms >= 100 + delay_ms and (ms - 100 - delay_ms) % period_ms == 0:
            capture = (ms - delay_ms) * 1_000_000
            # Peripheral detections flicker; the selected physical core persists.
            frame = 1 + (ms - 100 - delay_ms) // period_ms
            members = (target(timestamp=capture, frame=frame),)
            if frame % 2:
                members += (target(2, x=700, y=400, cls=BLUE, timestamp=capture, frame=frame),)
            last_scene = replace(snapshot_at(frame, capture, members), result_timestamp_ns=now, timing=None)
            flow._latest_perception = last_scene
            flow.record_grasp_planning_submission(last_scene, now)
            flow.grasp_planning_pending = True
            assert flow.grasp_planning_deadline_ns == deadline
        prep = prepared_plan(flow, last_scene, now) if now == returned else None
        # No newer frame is supplied when the asynchronous result arrives.
        decision = flow._step_near_field_grasp(now, 0.0, prep, True if prep else None)
        assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
        if prep is None and now > submitted and ms > 950:
            assert decision.reason.startswith("grasp_scene_computing:")
            saw_late_wait = True
    assert saw_late_wait
    assert decision.linear_velocity_m_s > 0
    assert flow.near_field_active_plan is not None
    diagnostic = flow.near_field_confirmation_diagnostic(returned, prep)
    for field in ("planning_frame=1", "planning_elapsed_ms=", "planning_capture_age_ms=",
                  f"planning_deadline_ns={deadline}", "stationary_since_ns=", "confirmation=1/1"):
        assert field in diagnostic


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_continuous_submissions_timeout_then_reselect_same_region(poll_ms):
    flow = planning_flow()
    scene = snapshot_at(1, 100_000_000, (target(timestamp=100_000_000),))
    flow.record_grasp_planning_submission(scene, 400_000_000)
    flow.grasp_planning_pending = True
    deadline = flow.grasp_planning_deadline_ns
    for ms in range(0, 1601, poll_ms):
        now = ms * 1_000_000
        flow.observe_grasp_motion(motion_sample(now))
        if ms >= 400 and ms % 250 == 0:
            scene = snapshot_at(ms, now - 300_000_000, (target(),))
            flow._latest_perception = scene
            flow.record_grasp_planning_submission(scene, now)
            assert flow.grasp_planning_deadline_ns == deadline
        decision = flow._step_near_field_grasp(now, 0.0, None, None)
        if now < deadline:
            assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason == "near_field_route:reselect:planning_timeout"
    assert decision.angular_velocity_rad_s != 0
    assert "physical_failure_recorded=false" in flow.near_field_last_failure_diagnostic
    old_deadline = deadline
    # A new frame in the same region may start a new attempt; old session
    # computation cannot lend it a deadline or renew the original task budget.
    task_deadline = flow.grasp_task.deadline_ns
    flow._begin_near_field_grasp(1_700_000_000,
        handoff_prior=NearFieldHandoffPrior(GREEN, GroundPoint(300, 0), 99))
    assert flow.grasp_planning_deadline_ns is None
    flow.record_grasp_planning_submission(snapshot_at(99, 1_800_000_000, (target(),)), 2_100_000_000)
    assert flow.grasp_planning_deadline_ns == 3_300_000_000
    assert old_deadline == 1_600_000_000
    assert flow.grasp_task.deadline_ns == task_deadline


@pytest.mark.parametrize("completed", [False, True])
def test_no_input_or_completed_missing_geometry_keeps_short_window(completed):
    flow = planning_flow()
    for ms in range(0, 41, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    assert flow.near_field_observation_window_open(40_000_000)
    flow.grasp_planning_pending = True
    prep = None
    if completed:
        scene = snapshot_at(1, 20_000_000, (target(),))
        flow.record_grasp_planning_submission(scene, 40_000_000)
        prep = GraspPreparation(20_000_000, GraspSelection(None, ("missing_envelope",)), (),
            session_id=flow.near_field_session_id, prepared_timestamp_ns=640_000_000)
    for ms in range(50, 641, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    decision = flow._step_near_field_grasp(640_000_000, 0.0, prep, None)
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason == "near_field_route:reselect:scene_evidence_unavailable"


def test_completed_exit_outranks_new_pending_work():
    flow = planning_flow()
    for ms in range(0, 401, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    scene = snapshot_at(1, 100_000_000, (target(),))
    flow.record_grasp_planning_submission(scene, 400_000_000)
    flow.grasp_planning_pending = True
    prep = GraspPreparation(100_000_000, GraspSelection(None, ("blocked_target:2:blue_danger",)), (),
        session_id=flow.near_field_session_id, prepared_timestamp_ns=400_000_000,
        recovery_checked=True)
    decision = flow._step_near_field_grasp(400_000_000, 0.0, prep, None)
    assert decision.state is MatchState.RELOCATE_FORWARD
    assert "noncontact=grasp_scene_retreat" in decision.reason
    assert "blocked_target:2:blue_danger" in flow.near_field_last_failure_diagnostic
    assert flow._relocate_for_failed_grasp


def test_recovery_result_at_computation_deadline_outranks_pending_work():
    from test_match_breakup_latency import breakup_plan, recovery_preparation

    flow = planning_flow()
    capture = 500_000_000
    scene = snapshot_at(1, capture, (target(x=450, timestamp=capture),))
    flow.record_grasp_planning_submission(scene, 800_000_000)
    deadline = flow.grasp_planning_deadline_ns
    flow.grasp_planning_pending = True
    for ms in range(0, 2001, 10):
        now = ms * 1_000_000
        flow.observe_grasp_motion(motion_sample(now))
        flow._record_pose_history(now, 0.0, 0.0)
    # An updated accepted frame finishes at the first request's deadline.
    prep = recovery_preparation(breakup_plan(450), session_id=flow.near_field_session_id,
        capture_ns=1_100_000_000, prepared_ns=deadline)
    decision = flow._step_near_field_grasp(deadline, 0.0, prep, None)
    assert decision.state is MatchState.BREAKUP_FORWARD
    assert decision.reason == "grasp_recovery_frozen"
    moving = flow._step_breakup_forward(deadline + 10_000_000, 0.0)
    assert moving.linear_velocity_m_s > 0


@pytest.mark.parametrize("post_settle", [None, 40_000_000])
def test_2326_first_result_starts_confirmation_after_computation(post_settle):
    flow = planning_flow()
    flow._near_field_pickup.post_settle_started_ns = post_settle
    flow._near_field_confirmation_started_ns = 40_000_000
    scene = snapshot_at(1, 400_000_000, (target(timestamp=400_000_000),))
    flow.record_grasp_planning_submission(scene, 700_000_000)
    flow.grasp_planning_pending = True
    for ms in range(0, 1401, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    flow._latest_perception = scene
    prep = prepared_plan(flow, scene, 1_400_000_000)
    # The first returned plan still needs confirmation, although the old
    # observation-based confirmation deadline has already passed.
    pending = replace(prep, ready=False, confirmation_count=0)
    first = flow._step_near_field_grasp(1_400_000_000, 0.0, pending, True)
    assert first.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert flow._near_field_confirmation_started_ns == 1_400_000_000
    flow.observe_grasp_motion(motion_sample(1_410_000_000))
    moving = flow._step_near_field_grasp(1_410_000_000, 0.0, prep, True)
    assert moving.linear_velocity_m_s > 0
    assert flow._near_field_confirmation_started_ns == 1_400_000_000


def test_2326_post_motion_scene_does_not_inherit_expired_computation_deadline():
    flow = planning_flow()
    scene = snapshot_at(1, 100_000_000, (target(),))
    flow.record_grasp_planning_submission(scene, 400_000_000)
    task_deadline = flow.grasp_task.deadline_ns
    # Frozen alignment/retreat finishes in this session. A new scene floor is
    # set by the existing physical-action state machine, not by polling or IDs.
    flow.grasp_task.scene_floor_ns = 4_000_000_000
    scene = snapshot_at(2, 4_100_000_000, (target(),))
    flow.record_grasp_planning_submission(scene, 4_400_000_000)
    flow.grasp_planning_pending = True
    assert flow.grasp_planning_deadline_ns == 5_600_000_000
    assert flow.grasp_task.deadline_ns == task_deadline
    for ms in range(4000, 5001, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    decision = flow._step_near_field_grasp(5_000_000_000, 0.0, None, None)
    assert decision.reason.startswith("grasp_scene_computing:")
    flow.record_grasp_planning_submission(snapshot_at(3, 4_500_000_000, (target(99),)), 5_000_000_000)
    assert flow.grasp_planning_deadline_ns == 5_600_000_000


def test_2326_transient_invalid_sample_blocks_commit_without_cancelling_pending_work():
    flow = planning_flow()
    flow._near_field_stop_deadline_ns = 1_200_000_000
    scene = snapshot_at(1, 600_000_000, (target(),))
    flow.record_grasp_planning_submission(scene, 900_000_000)
    flow.grasp_planning_pending = True
    for ms in range(0, 1300, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    flow.observe_grasp_motion(motion_sample(1_300_000_000, flags=SensorFlags.IMU_VALID))
    waiting = flow._step_near_field_grasp(1_300_000_000, 0.0, None, None)
    assert waiting.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert waiting.linear_velocity_m_s == 0
    flow.observe_grasp_motion(motion_sample(1_310_000_000))
    prep = prepared_plan(flow, scene, 1_310_000_000)
    flow._latest_perception = scene
    moving = flow._step_near_field_grasp(1_310_000_000, 0.0, prep, True)
    assert moving.linear_velocity_m_s > 0


@pytest.mark.parametrize("risk", ["motion", "old_frame", "danger", "invalid", "gap"])
@pytest.mark.parametrize("gyro_calibration", [GyroZCalibration(), GyroZCalibration(.2, .001)])
def test_pending_deadline_does_not_bypass_result_safety(risk, gyro_calibration):
    flow = planning_flow()
    flow._stationary_motion.gyro_calibration = gyro_calibration
    scene = snapshot_at(1, 100_000_000, (target(timestamp=100_000_000),))
    flow.record_grasp_planning_submission(scene, 400_000_000)
    flow.grasp_planning_pending = True
    for ms in range(0, 1001, 10):
        if risk == "gap" and ms > 600:
            continue
        flags = SensorFlags.IMU_VALID if risk == "invalid" and ms >= 600 else None
        count = ms if risk == "motion" and ms >= 600 else 0
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000, count=count, flags=flags,
            gyro=round(gyro_calibration.bias_rad_s * 1e6)))
    flow._latest_perception = scene
    prep = prepared_plan(flow, scene, 1_000_000_000)
    if risk == "old_frame":
        stale = snapshot_at(0, 0, (target(timestamp=0),))
        prep = prepared_plan(flow, stale, 1_000_000_000)
    if risk == "danger":
        flow._latest_perception = snapshot_at(2, 700_000_000,
            (target(timestamp=700_000_000), target(2, x=200, cls=BLUE, timestamp=700_000_000)))
    decision = flow._step_near_field_grasp(1_000_000_000, 0.0, prep, True)
    assert flow.near_field_active_plan is None
    assert decision.linear_velocity_m_s == 0
    assert decision.gripper_angles_deg is None


def test_worker_acceptance_deduplicates_frames_and_rejects_old_session():
    planner = selector(confirmation_frames=1)
    session = GraspPreparationSession(GraspTargetTracker(
        TrackingConfig(1, 80, .1, 500, 1, .1).build_tracker(), projector(), planner.config), planner)
    entered, release = Event(), Event()
    update = session.update

    def delayed(scene, **kwargs):
        entered.set()
        assert release.wait(2)
        return update(scene, **kwargs)

    session.update = delayed
    with GraspPreparationWorker(session, planner) as worker:
        worker.begin(1)
        args = dict(session_id=1, policy=planner.default_policy, locked_ids=None)
        scene = snapshot_at(1, 100_000_000, (target(),))
        try:
            assert worker.submit(scene, **args)
            assert entered.wait(1)
            assert worker.pending(1)
            assert not worker.submit(scene, **args)
            assert not worker.submit(scene, **{**args, "session_id": 0})
        finally:
            release.set()
