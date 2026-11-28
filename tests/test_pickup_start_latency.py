from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import (
    GraspPreparationSession,
    GripperWidthPickupState,
)
from rescue_vision.app.match import GraspRoute, MatchState
from rescue_vision.app.near_field_grasp import GraspTargetTracker
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.tracking import TrackingConfig
from test_gripper_width_sequence import motion_sample, snapshot_at
from test_match import runtime_config
from test_match_near_field import _preparation, _sequence
from test_near_field_grasp import BLACK, BLUE, GREEN, projector, selector, target


def pickup_flow(start_ns=0):
    flow = _sequence(
        transports=1, config=runtime_config(action_settle_time_s=2.0),
        max_observation_age_ms=800.0,
    )
    flow._latest_heading_rad = 0.0
    flow._near_field_pickup.max_inward_angle_deg = 5.0
    flow._adopt_grasp_task(
        start_ns, track_id=1, target_class=GREEN, point=GroundPoint(300, 0), field=None,
    )
    flow._begin_near_field_grasp(start_ns)
    return flow


@pytest.mark.parametrize('poll_ms,frame_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
@pytest.mark.parametrize('y', [-40.0, 0.0, 40.0])
@pytest.mark.parametrize('max_targets', [1, 3])
def test_stopped_handoff_opens_on_first_async_plan_without_fixed_wait(poll_ms, frame_ms, delay_ms, y, max_targets):
    start_ns = 2_000_000_000
    flow = pickup_flow(start_ns)
    flow._near_field_grasp_config = replace(flow._near_field_grasp_config, max_targets=max_targets)
    prior_capture = start_ns - (frame_ms + delay_ms) * 1_000_000
    flow._latest_perception = replace(
        snapshot_at(0, prior_capture, (target(timestamp=prior_capture),)),
        result_timestamp_ns=start_ns - frame_ms * 1_000_000, timing=None,
    )
    flow._perception_interval_ns = frame_ms * 1_000_000
    planner = selector(confirmation_frames=1, max_inward_angle_deg=5.0, max_targets=max_targets)
    session = GraspPreparationSession(
        GraspTargetTracker(
            TrackingConfig(1, 80, .1, 500, 1, .1).build_tracker(),
            projector(), planner.config,
        ), planner,
    )
    queue = []
    latest_scene = prepared = None
    expected_open_ns = None
    for ms in range(0, 1500, poll_ms):
        now = start_ns + ms * 1_000_000
        flow.observe_grasp_motion(motion_sample(
            now, count=min(ms, 100), gyro=100_000 if ms < 100 else 0,
        ))
        if ms % frame_ms == 0:
            core = target(y=y, timestamp=now, frame=ms)
            peripheral = target(9, x=600, y=250, cls=BLACK, timestamp=now, frame=ms)
            members = (core, peripheral) if (ms // frame_ms) % 2 else (core,)
            scene = replace(
                snapshot_at(ms, now, members),
                result_timestamp_ns=now + delay_ms * 1_000_000, timing=None,
            )
            queue.append((ms + delay_ms, scene))
        if queue and queue[0][0] == ms:
            _, latest_scene = queue.pop(0)
            flow._latest_perception = latest_scene
        if (prepared is None and latest_scene is not None
                and flow.near_field_observation_window_open(now)
                and flow.grasp_scene_capture_valid(latest_scene, now)):
            prepared = session.update(
                latest_scene, locked_ids=None, session_id=flow.near_field_session_id,
            )
            assert prepared.ready and prepared.confirmation_progress == (1, 1)
            expected_open_ns = now + 2 * poll_ms * 1_000_000
            prepared = replace(prepared, prepared_timestamp_ns=expected_open_ns)
        available = prepared if expected_open_ns is not None and now >= expected_open_ns else None
        flow.grasp_planning_pending = prepared is not None and available is None
        decision = flow._step_near_field_grasp(now, 0.0, available, True)
        assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, decision.reason
        assert decision.angular_velocity_rad_s == 0.0
        assert flow._near_field_pickup.state is not GripperWidthPickupState.ALIGNING
        if flow._near_field_pickup.state is GripperWidthPickupState.OPENING:
            assert now == expected_open_ns
            assert ms % frame_ms != 0  # No new image on result publication.
            assert now - start_ns < 2_000_000_000
            assert flow._near_field_pickup.active_plan.member_ids == (1,)
            forward = flow._step_near_field_grasp(now + 100_000_000, 0.0, None, True)
            assert forward.linear_velocity_m_s > 0
            break
    else:
        pytest.fail('The first valid stopped scene did not open the jaws in time')


def test_target_selection_and_aligned_approach_do_not_add_fixed_waits():
    flow = pickup_flow()
    for stamp in (10_000_000, 15_000_000, 20_000_000):
        flow._record_pose_history(stamp, 0.0, 0.0)
    flow._tracker.update(10_000_000, [target(x=650, timestamp=10_000_000, frame=1).observation])
    selected = flow._tracker.tracks[0]
    flow._begin_green_transport(10_000_000, selected, group_preview=True)
    assert flow._action_settle_phase is None
    aligned = flow._step_align_green(15_000_000)
    assert aligned.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert flow._action_settle_phase is None
    advancing = flow._step_formal_green_approach(20_000_000, 0.0)
    assert advancing.linear_velocity_m_s > 0, advancing.reason


def test_observation_window_uses_real_stop_even_with_an_old_action_timer():
    flow = pickup_flow()
    flow._near_field_route = GraspRoute.DECIDING
    flow._action_settle_phase = 'near_field_grasp'
    flow._action_settle_until_ns = 2_000_000_000
    for now in range(0, 100_000_001, 10_000_000):
        flow.observe_grasp_motion(motion_sample(now))
    assert flow.near_field_observation_window_open(100_000_000)
    assert flow._near_field_confirmation_started_ns == 100_000_000
    assert flow._stationary_motion.stationary_since(100_000_000) == 10_000_000


@pytest.mark.parametrize('poll_ms', [5, 10])
def test_missing_plan_exits_its_observation_window_without_waiting_for_action_timer(poll_ms):
    flow = pickup_flow()
    for ms in range(0, 1500, poll_ms):
        now = ms * 1_000_000
        flow.observe_grasp_motion(motion_sample(now))
        decision = flow._step_near_field_grasp(now, 0.0, None, True)
        if decision.state is not MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            assert decision.state is MatchState.SEARCH_CLUSTER
            assert decision.angular_velocity_rad_s != 0
            assert 'scene_evidence_unavailable' in decision.reason
            break
    else:
        pytest.fail('No plan appeared, but the handoff did not exit its bounded window')


@pytest.mark.parametrize('failure', ['moving', 'old_frame', 'invalid_telemetry', 'danger'])
@pytest.mark.parametrize('y', [-40.0, 0.0, 40.0])
def test_removing_fixed_wait_does_not_accept_invalid_grasp_evidence(failure, y):
    flow = pickup_flow()
    now = 400_000_000
    for stamp in range(0, now + 1, 10_000_000):
        flow.observe_grasp_motion(motion_sample(
            stamp, count=stamp // 1_000_000 if failure == 'moving' else 0,
        ))
    capture = 0 if failure == 'old_frame' else 100_000_000
    plan = selector(max_inward_angle_deg=5.0).select((target(y=y, timestamp=capture, frame=1),)).plan
    prepared = replace(
        _preparation(plan, session_id=flow.near_field_session_id, timestamp_ns=capture),
        prepared_timestamp_ns=now, confirmation_count=1, confirmation_required=1,
    )
    if failure == 'invalid_telemetry':
        flow.observe_grasp_motion(motion_sample(now, flags=SensorFlags.LEFT_ENCODER_VALID))
    if failure == 'danger':
        latest = 200_000_000
        flow._latest_perception = replace(
            snapshot_at(2, latest, (
                target(y=y, timestamp=latest, frame=2),
                target(2, x=250, y=y, cls=BLUE, timestamp=latest, frame=2),
            )), result_timestamp_ns=now, timing=None,
        )
    decision = flow._step_near_field_grasp(now, 0.0, prepared, True)
    assert flow._near_field_pickup.active_plan is None
    assert decision.gripper_angles_deg is None
    assert decision.linear_velocity_m_s == 0


@pytest.mark.parametrize('poll_ms,frame_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
def test_same_off_axis_target_can_advance_after_no_plan_timeout_with_new_geometry(poll_ms, frame_ms, delay_ms):
    flow = pickup_flow()
    for ms in range(0, 1500, poll_ms):
        now = ms * 1_000_000
        flow.observe_grasp_motion(motion_sample(now))
        decision = flow._step_near_field_grasp(now, 0.0, None, True)
        if decision.state is MatchState.SEARCH_CLUSTER:
            assert decision.angular_velocity_rad_s != 0
            break
    else:
        pytest.fail('No-plan attempt did not exit to an actual search action')
    assert not flow._near_field_failures
    old_session = flow.near_field_session_id
    restart_ns = now + poll_ms * 1_000_000
    flow._begin_near_field_grasp(restart_ns)
    flow._perception_interval_ns = frame_ms * 1_000_000
    capture_ns = restart_ns + 2 * poll_ms * 1_000_000
    publication_ns = capture_ns + (delay_ms + 2 * poll_ms) * 1_000_000
    planner = selector(confirmation_frames=1, max_inward_angle_deg=5.0)
    session = GraspPreparationSession(
        GraspTargetTracker(TrackingConfig(1, 80, .1, 500, 1, .1).build_tracker(),
                           projector(), planner.config), planner,
    )
    # Same physical region now has usable geometry; an expired planning result
    # from the first session must not restart its zero-speed wait or open jaws.
    stale_plan = planner.select((target(y=40, timestamp=100_000_000, frame=1),)).plan
    stale = _preparation(stale_plan, session_id=old_session, timestamp_ns=100_000_000)
    prepared = None
    for now in range(restart_ns, publication_ns + poll_ms * 1_000_000, poll_ms * 1_000_000):
        flow.observe_grasp_motion(motion_sample(now))
        if now == publication_ns:
            scene = replace(snapshot_at(2, capture_ns, (
                target(y=40, timestamp=capture_ns, frame=2),
            )), result_timestamp_ns=now, timing=None)
            flow._latest_perception = scene
            prepared = session.update(scene, session_id=flow.near_field_session_id, locked_ids=None)
            prepared = replace(prepared, prepared_timestamp_ns=now)
        decision = flow._step_near_field_grasp(now, 0.0, prepared or stale, True)
        if prepared is None:
            assert flow._near_field_pickup.active_plan is None
    assert flow._near_field_pickup.state is GripperWidthPickupState.OPENING, decision.reason
    assert decision.angular_velocity_rad_s == 0.0
    forward = flow._step_near_field_grasp(now + 100_000_000, 0.0, None, True)
    assert forward.linear_velocity_m_s > 0


@pytest.mark.parametrize("poll_ms, frame_ms, delay_ms, expected_ms", [
    (5, 80, 125, 300.0),
    (10, 250, 300, 800.0),
    (10, 400, 600, 1050.0),
])
def test_no_plan_window_uses_recent_distinct_results_and_stays_frozen(
        poll_ms, frame_ms, delay_ms, expected_ms):
    flow = pickup_flow()
    flow._near_field_grasp_config = replace(
        flow._near_field_grasp_config, no_plan_wait_ms=300, alignment_timeout_ms=1200,
    )
    # Collect timing during approach, before any stationary observation window.
    for index in range(8):
        capture = (index + 1) * frame_ms * 1_000_000
        result = capture + (delay_ms + (150 if index == 7 else 0)) * 1_000_000
        scene = replace(snapshot_at(index, capture, ()), result_timestamp_ns=result, timing=None)
        for timestamp in (result, result + poll_ms * 1_000_000):
            flow.step(timestamp, perception=scene, heading_rad=0.0, cumulative_distance_m=0.0)
    assert len(flow._near_field_result_timing) == 8

    start = result + 100_000_000
    flow._begin_near_field_grasp(start)
    for now in range(start, start + 100_000_001, poll_ms * 1_000_000):
        flow.observe_grasp_motion(motion_sample(now))
    assert flow.near_field_observation_window_open(now)
    assert flow._near_field_no_plan_wait_ms() == expected_ms
    started = flow._near_field_confirmation_started_ns
    for tick in range(now + poll_ms * 1_000_000, now + 1_200_000_001, poll_ms * 1_000_000):
        flow.observe_grasp_motion(motion_sample(tick))
        decision = flow._step_near_field_grasp(tick, 0.0, None, True)
        if decision.state is not MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            assert decision.state is MatchState.SEARCH_CLUSTER
            assert decision.angular_velocity_rad_s != 0
            assert expected_ms <= (tick - started) / 1e6 <= expected_ms + poll_ms
            break
    else:
        pytest.fail("The robot did not leave its expired observation window")
