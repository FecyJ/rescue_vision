"""A delayed/coasting target box must not collide with a newer camera view."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.perception.types import UndistortedBoundingBox
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot
from test_match_approach_continuity import approach_sequence
from test_match_breakup_latency import safe_zone_features


def scene(frame, capture_ns, *members, result_ns=None):
    result_ns = capture_ns if result_ns is None else result_ns
    return replace(snapshot(frame, capture_ns, *members),
        result_timestamp_ns=result_ns, timing=None,
        field_features=replace(safe_zone_features(frame, capture_ns,
            UndistortedBoundingBox(0, 0, 30, 30)), result_timestamp_ns=result_ns))


@pytest.mark.parametrize("mismatch", ["frame", "capture", "both"])
def test_bbox_exclusion_requires_frame_and_capture_identity(mismatch):
    seq = approach_sequence()
    frame = 2 if mismatch in {"frame", "both"} else 1
    capture = 10 if mismatch in {"capture", "both"} else 0
    seq._latest_perception = scene(frame, capture)
    assert not seq._target_overlaps_safe_zone_bbox(seq._selected_target())
    # A matching fresh observation supplies real image evidence.
    current = observation(frame, capture, GroundPoint(900, 0))
    assert seq._target_overlaps_safe_zone_bbox(current)
    assert seq.grasp_excluded_observation_indices(scene(frame, capture, current)) == {0}


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
def test_coasting_during_turn_and_peripheral_flicker_keeps_forward_progress(
    poll_ms, frame_ms, delay_ms,
):
    seq = approach_sequence()
    seq._started = True
    task = seq.grasp_task
    latest = snapshot(1, 0, observation(1, 0, GroundPoint(900, 0)))
    moving = False
    coasting_seen = False
    for ms in range(0, delay_ms + 2 * frame_ms + 1, poll_ms):
        now = ms * 1_000_000
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now, gyro=100_000))
        # Real turning changes the current ground ray, while the old box
        # remains in its original image coordinates.
        heading = ms / 10000
        if ms >= delay_ms and (ms - delay_ms) % frame_ms == 0:
            capture = (ms - delay_ms) * 1_000_000
            frame = (ms - delay_ms) // frame_ms + 2
            members = []
            if frame % 2:
                members.append(replace(observation(frame, capture, GroundPoint(900, -50),
                    box_x=50), result_timestamp_ns=now))
            if frame % 3:
                members.append(replace(observation(frame, capture, GroundPoint(1100, 300),
                    box_x=80), result_timestamp_ns=now))
            latest = scene(frame, capture, *members, result_ns=now)
        decision = seq.step(now, perception=latest, heading_rad=heading,
            cumulative_distance_m=0, left_speed_feedback_m_s=.1,
            right_speed_feedback_m_s=.12)
        assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN, decision.reason
        assert seq.grasp_task is task
        moving |= decision.linear_velocity_m_s > 0
        coasting_seen |= seq._selected_target().status.value == "coasting"
    assert moving and coasting_seen


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_new_same_frame_zone_evidence_reselects_without_extra_confirmation(poll_ms):
    seq = approach_sequence()
    seq._started = True
    capture = 400_000_000
    published = capture + 600_000_000
    for now in range(0, published + 1, poll_ms * 1_000_000):
        seq._record_pose_history(now, 0, 0)
    member = observation(2, capture, GroundPoint(900, 0))
    latest = scene(2, capture, member, result_ns=published)
    decision = seq.step(published, perception=latest, heading_rad=0,
        cumulative_distance_m=0, left_speed_feedback_m_s=0,
        right_speed_feedback_m_s=0)
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason == "approach_target_in_safe_zone_reselect"
    assert decision.linear_velocity_m_s == 0
