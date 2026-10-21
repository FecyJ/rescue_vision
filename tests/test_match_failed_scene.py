"""Failed inputs expire with the scene, while action deadlines stay bounded."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.app.cluster_breakup import GripperPosture
from test_match import observation, snapshot
from test_match_approach_continuity import approach_sequence


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
def test_failed_input_skipped_without_blocking_same_frame_neighbor_or_new_evidence(
    poll_ms, frame_ms, delay_ms,
):
    seq = approach_sequence()
    seq._started = True
    initial = snapshot(1, 0, observation(1, 0, GroundPoint(900, 0)),
        observation(1, 0, GroundPoint(900, 52), box_x=50))
    seq._latest_perception = initial
    seq._tracker.update(0, initial.observations)
    task = seq.grasp_task
    deadline = task.deadline_ns
    seq._remember_near_field_failure(delay_ms * 1_000_000, "confirmation_timeout")
    # Even terminating the session cannot recycle the failed pixels.
    seq._grasp_task = None
    for ms in range(0, frame_ms + delay_ms, poll_ms):
        now = ms * 1_000_000
        seq._record_pose_history(now, 0, 0)
        first, neighbor = seq._tracker.tracks
        assert seq._target_reuses_failed_scene(replace(first, track_id=99), now)
        assert not seq._target_reuses_failed_scene(neighbor, now)
        assert seq._find_approach_seed(now).track_id == neighbor.track_id
    capture = frame_ms * 1_000_000
    published = capture + delay_ms * 1_000_000
    seq._record_pose_history(published, 0, 0)
    fresh = replace(snapshot(2, capture,
        observation(2, capture, GroundPoint(900, 0))),
        result_timestamp_ns=published, timing=None)
    seq._latest_perception = fresh
    seq._update_tracker(published, fresh)
    seq._grasp_task = task
    assert not seq._target_reuses_failed_scene(seq._tracker.tracks[0], published)
    seq.state = MatchState.SEARCH_CLUSTER
    selected = seq._step_dynamic_cluster_search(published, 0)
    assert selected.state is MatchState.TRANSPORT_ALIGN_GREEN
    seq._record_pose_history(published + poll_ms * 1_000_000, 0, 0)
    aligned = seq._step_formal_green_align(published + poll_ms * 1_000_000)
    assert aligned.state is MatchState.TRANSPORT_APPROACH_GREEN
    moving = seq._step_formal_green_approach(published + poll_ms * 1_000_000, 0)
    assert moving.linear_velocity_m_s > 0
    assert seq.grasp_task is task and task.deadline_ns == deadline


@pytest.mark.parametrize("reason", ["confirmation_timeout", "no_safe_grasp_or_recovery",
    "target_geometry_lost"])
def test_evidence_failure_preserves_deadline_and_geometric_failure_relocates(reason):
    seq = approach_sequence()
    seq._latest_perception = snapshot(1, 0, observation(1, 0, GroundPoint(900, 0)))
    task = seq.grasp_task
    seq._record_pose_history(10_000_000, 0, 0)
    decision = seq._return_to_near_field_search(10_000_000, reason)
    if reason == "no_safe_grasp_or_recovery":
        from test_gripper_width_sequence import motion_sample
        seq._started = True
        assert decision.state is MatchState.RELOCATE_FORWARD
        assert seq.grasp_task is None
        assert seq._relocate_for_failed_grasp
        for ms in range(20,121,10):
            seq.observe_grasp_motion(motion_sample(ms*1_000_000))
            decision = seq.step(ms*1_000_000,perception=None,heading_rad=0.0,cumulative_distance_m=0.0,
                left_speed_feedback_m_s=0.0,right_speed_feedback_m_s=0.0)
            if decision.linear_velocity_m_s < 0:
                break
        assert decision.linear_velocity_m_s < 0, decision.reason
        return
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.angular_velocity_rad_s != 0
    assert seq.grasp_task is task
    assert "failed_scene_reused" in seq.approach_seed_diagnostic(10_000_000)


def test_safe_zone_route_reselection_does_not_write_failure_trace():
    seq = approach_sequence()
    task = seq.grasp_task
    decision = seq._start_path_reselection(0,
        posture=GripperPosture.CLOSED, reason="approach_target_in_safe_zone_reselect")
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert not seq._near_field_failures
    assert seq.grasp_task is task
    assert "physical_failure_recorded=false" in seq.near_field_last_failure_diagnostic
