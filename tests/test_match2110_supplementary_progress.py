"""21:10 t=164.4 s: an exhausted sweep must deliver after a blocked pickup."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.gripper_width_sequence import GraspPreparation
from rescue_vision.app.match import MatchState
from rescue_vision.app.near_field_grasp import GraspSelection, NearFieldHandoffPrior
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass
from test_gripper_width_sequence import motion_sample
from test_match import field_to_ground, observation, snapshot
from test_match_near_field import _sequence
from test_near_gripper_control import near


def exhausted_pickup():
    seq = _sequence(transports=1, config=load_runtime_config("configs/runtime.match.yaml").match)
    seq._started = True
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,) * 2
    seq._cargo_capture_floor_ns = 0
    seq._greedy_active = True
    seq._greedy_scan_attempted = seq._greedy_trip_scan_started = True
    seq._greedy_started_ns = 0
    seq._greedy_progress_rad = seq.config.spin_angle_rad
    seq._latest_heading_rad = 0.
    seq._latest_cumulative_distance_m = 0.
    seq._record_pose_history(0, 0., 0.)
    seq._record_pose_history(100_000_000, 0., 0.)
    scene = snapshot(1, 100_000_000, observation(1, 100_000_000, GroundPoint(350, 0)))
    seq._latest_perception = scene
    seq._update_tracker(100_000_000, scene)
    tracked, = seq._tracker.tracks
    seq._adopt_grasp_task(100_000_000, track_id=tracked.track_id,
        target_class=tracked.target_class, point=GroundPoint(350, 0), field=FieldPoint(350, 0))
    seq._begin_near_field_grasp(100_000_000, handoff_prior=NearFieldHandoffPrior(
        tracked.target_class, GroundPoint(350, 0), tracked.track_id))
    return seq


@pytest.mark.parametrize("dt,delay,period", [(0.005, 0.3, 0.25), (0.01, 0.6, 0.4)])
def test_exhausted_sweep_blocked_plan_returns_to_moving_delivery(dt, delay, period):
    seq = exhausted_pickup()
    seq.observe_grasp_motion(motion_sample(0))
    for ms in range(10, 701, 10):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
    capture = 100_000_000
    arrival = 700_000_000
    prepared = GraspPreparation(capture,
        GraspSelection(None, ("blocked_target:2:green_supply",)), (),
        session_id=seq.near_field_session_id, prepared_timestamp_ns=arrival)
    decision = seq._step_near_field_grasp(arrival, 0., prepared, True)
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert decision.reason == "greedy_return:no_safe_supplementary_grasp"
    assert seq.carried_target_count == 2
    assert seq.grasp_task is None
    assert not seq._greedy_active

    def scene(frame, stamp, pose):
        point = field_to_ground(pose, FieldPoint(350, 0))
        # The same failed physical target keeps receiving fresh frames and IDs.
        item = observation(frame, stamp, point)
        return snapshot(frame, stamp, item, *(
            (observation(frame, stamp, GroundPoint(900, 600), target_class=TargetClass.BLUE_DANGER),)
            if frame % 2 else ()
        ))

    plant = MotionPlant(seq, dt=dt, latency_s=delay, frame_interval_s=period, perception=scene)
    for _ in range(round(4 / dt)):
        seq._latest_near_observation = near(plant.time_ns // 1_000_000,
            (TargetClass.GREEN_SUPPLY,) * 2)
        moved = plant.tick()
        if moved.linear_velocity_m_s > 0.1:
            break
    else:
        pytest.fail(f"Delivery did not move: {moved.reason}")
    assert moved.state is MatchState.TRANSPORT_FORWARD
    assert all(d.state is not MatchState.TRANSPORT_NEAR_FIELD_GRASP for d in plant.records)
    assert seq.carried_target_count == 2


def test_supplementary_failure_survives_id_and_heading_changes_but_allows_real_change():
    seq = exhausted_pickup()
    seq._finish_greedy_pickup(200_000_000, "no_safe_supplementary_grasp")
    seq._greedy_active = True
    failed = seq._tracker.tracks[0]
    assert seq._supplementary_failure_unchanged(replace(failed, track_id=99), 200_000_000)
    # Turning in place cannot make an unchanged blocked core into a new attempt.
    seq._record_pose_history(200_000_000, math.pi / 2, 0.)
    assert seq._supplementary_failure_unchanged(replace(failed, track_id=99), 200_000_000)
    seq._fallback_field_position = FieldPoint(0, 100)
    assert not seq._supplementary_failure_unchanged(failed, 200_000_000)


def test_neighbor_and_changed_target_geometry_remain_eligible():
    seq = exhausted_pickup()
    seq._finish_greedy_pickup(200_000_000, "no_safe_supplementary_grasp")
    seq._record_pose_history(300_000_000, 0., 0.)
    fresh = snapshot(2, 300_000_000,
        observation(2, 300_000_000, GroundPoint(350, 70)))
    seq._tracker.reset()
    seq._update_tracker(300_000_000, fresh)
    seq._greedy_active = True
    assert not seq._supplementary_failure_unchanged(seq._tracker.tracks[0], 300_000_000)


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_pending_worker_without_plan_uses_short_observation_budget(poll_ms):
    seq = exhausted_pickup()
    seq._near_field_grasp_config = replace(seq._near_field_grasp_config,
        no_plan_wait_ms=600, alignment_timeout_ms=1200)
    seq.grasp_planning_pending = True
    for ms in range(0, 801, poll_ms):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms < 200:
            continue
        decision = seq._step_near_field_grasp(ms * 1_000_000, 0., None, None)
        if decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE:
            assert ms == 800
            assert decision.reason == "greedy_return:scene_evidence_unavailable"
            break
    else:
        pytest.fail(f"Pending computation consumed the confirmation budget: {decision.reason}")
