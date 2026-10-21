"""16:10 far approach must not enter pickup through an empty handoff prior."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.app.near_field_grasp import NearFieldHandoffPrior
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.tracking import TrackStatus
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot
from test_match_approach_continuity import approach_sequence


@pytest.mark.parametrize("state", [MatchState.TRANSPORT_ALIGN_GREEN, MatchState.TRANSPORT_APPROACH_GREEN])
def test_far_coasting_measurement_cannot_use_old_near_anchor(state):
    seq = approach_sequence()
    seq.state = state
    # The latest K0 is far away. Its capture pose is no longer available, while
    # the old entry anchor happens to be near the current robot pose.
    seq._green_target_field_point = FieldPoint(300, 0)
    seq._tracker._tracks[1] = replace(seq._selected_target(),
        ground_point=GroundPoint(1108, 0), status=TrackStatus.COASTING,
        last_seen_timestamp_ns=100_000_000, state_timestamp_ns=400_000_000)
    seq._pose_history.clear()
    seq._record_pose_history(400_000_000, 0, 0)
    session = seq.near_field_session_id
    decision = (seq._step_formal_green_align(400_000_000)
                if state is MatchState.TRANSPORT_ALIGN_GREEN
                else seq._step_formal_green_approach(400_000_000, 0))
    assert decision.state is state
    assert seq.near_field_session_id == session
    assert decision.reason.startswith("green_align_waiting_for_current_ground_point:")


@pytest.mark.parametrize("prior_kind", ["missing", "old_near"])
def test_handoff_entry_rechecks_selected_far_k0(prior_kind):
    seq = approach_sequence()
    target = seq._selected_target()
    prior = (None if prior_kind == "missing" else
             NearFieldHandoffPrior(target.target_class, GroundPoint(300, 0), target.track_id))
    session = seq.near_field_session_id
    decision = seq._begin_near_field_grasp(0, handoff_prior=prior)
    assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert seq.near_field_session_id == session
    assert seq.selected_track_id == target.track_id
    assert seq._step_formal_green_approach(0, 0).linear_velocity_m_s > 0


def test_coasting_near_target_preserves_handoff_identity():
    seq = approach_sequence()
    seq._tracker._tracks[1] = replace(seq._selected_target(),
        ground_point=GroundPoint(400, 0), status=TrackStatus.COASTING)
    prior = seq._selected_handoff_prior(0)
    assert prior is not None
    assert prior.source_track_id == 1
    assert prior.ground_point == GroundPoint(400, 0)
    assert seq._step_formal_green_approach(0, 0).state is MatchState.TRANSPORT_NEAR_FIELD_GRASP


@pytest.mark.parametrize("state", [MatchState.TRANSPORT_ALIGN_GREEN, MatchState.TRANSPORT_APPROACH_GREEN])
def test_lost_production_identity_cannot_handoff_from_reference(state):
    seq = approach_sequence()
    seq.state = state
    seq._selected_track_id = None
    seq._tracker.reset()
    seq._green_reference = GroundPoint(300, 0)
    seq._green_approach_base_distance_m = 0
    seq._green_approach_distance_m = 0
    decision = (seq._step_formal_green_align(0) if state is MatchState.TRANSPORT_ALIGN_GREEN
                else seq._step_formal_green_approach(0, 0))
    assert decision.state is state
    assert decision.reason.startswith("green_align_waiting_for_current_ground_point:")


def test_missing_k0_at_cached_endpoint_waits_for_measurement_then_resumes_far_approach():
    seq = approach_sequence()
    seq._step_formal_green_approach(0, 0)
    seq._tracker._tracks[1] = replace(seq._selected_target(), ground_point=None)
    seq._fallback_field_position = FieldPoint(500, 0)
    seq._record_pose_history(100_000_000, 0, .5)
    session = seq.near_field_session_id
    decision = seq._step_formal_green_approach(100_000_000, .5)
    assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert seq.near_field_session_id == session
    seq._update_tracker(200_000_000, snapshot(2, 200_000_000,
        observation(2, 200_000_000, GroundPoint(600, 0))))
    seq._record_pose_history(200_000_000, 0, .5)
    assert seq._step_formal_green_approach(200_000_000, .5).linear_velocity_m_s > 0


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
def test_delayed_coasting_far_handoff_keeps_approaching_until_real_near_range(
    poll_ms, frame_ms, delay_ms,
):
    seq = approach_sequence()
    seq._started = True
    seq.config = replace(seq.config, green_approach_speed_m_s=.4,
                         pickup_terminal_speed_gain_s_inv=4)
    seq._perception_interval_ns = frame_ms * 1_000_000
    seq._tracker._config = replace(seq._tracker._config, max_association_ground_mm=250)
    seq._tracker._tracks[1] = replace(seq._selected_target(),
        ground_point=GroundPoint(1108, 0), status=TrackStatus.COASTING)
    distances = {ms: 0.0 for ms in range(0, delay_ms + poll_ms, poll_ms)}
    for ms in distances:
        seq._record_pose_history(ms * 1_000_000, 0, 0)
    prior = NearFieldHandoffPrior(seq._selected_target().target_class, GroundPoint(300, 0), 1)
    session = seq.near_field_session_id
    decision = seq._begin_near_field_grasp(delay_ms * 1_000_000, handoff_prior=prior)
    assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert seq.near_field_session_id == session
    latest = replace(snapshot(1, 0, observation(1, 0, GroundPoint(1108, 0))),
                     result_timestamp_ns=delay_ms * 1_000_000, timing=None)
    distance = 0.0
    moved = False
    for ms in range(delay_ms, 7001, poll_ms):
        now = ms * 1_000_000
        distances[ms] = distance
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now, count=round(distance * 5e4)))
        if (ms - delay_ms) % frame_ms == 0:
            capture_ms = ms - delay_ms
            capture = capture_ms * 1_000_000
            frame = capture_ms // frame_ms + 2
            point = GroundPoint(1108 - distances[capture_ms] * 1000, 0)
            member = replace(observation(frame, capture, point), result_timestamp_ns=now)
            if frame % 3 == 0:
                member = replace(member, ground_point=None)
            members = [member]
            if frame % 2:
                members.append(replace(observation(frame, capture,
                    GroundPoint(1200 - distances[capture_ms] * 1000, 250), box_x=50),
                    result_timestamp_ns=now))
            latest = replace(snapshot(frame, capture, *members), result_timestamp_ns=now, timing=None)
        decision = seq.step(now, perception=latest, heading_rad=0,
                            cumulative_distance_m=distance)
        if decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            assert 1108 - distance * 1000 <= seq._near_field_handoff_range_mm() + 1e-6
            assert seq.near_field_handoff_prior.source_track_id == 1
            assert moved
            assert ms < 6500
            break
        assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN, decision.reason
        assert seq.near_field_session_id == session
        moved |= decision.linear_velocity_m_s > 0
        distance += decision.linear_velocity_m_s * poll_ms / 1000
    else:
        pytest.fail(f"No valid near handoff: {decision.reason}")


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_missing_k0_endpoint_wait_exits_without_restarting_deadline(poll_ms):
    seq = approach_sequence()
    seq._step_formal_green_approach(0, 0)
    seq._tracker._tracks[1] = replace(seq._selected_target(), ground_point=None)
    seq._fallback_field_position = FieldPoint(500, 0)
    session = seq.near_field_session_id
    for ms in range(100, 1101, poll_ms):
        now = ms * 1_000_000
        seq._record_pose_history(now, 0, .5)
        decision = seq._step_formal_green_approach(now, .5)
        if decision.state is MatchState.SEARCH_CLUSTER:
            assert ms <= 600 + poll_ms
            assert decision.angular_velocity_rad_s != 0
            break
        assert seq.near_field_session_id == session
    else:
        pytest.fail("Missing K0 kept restarting the endpoint wait")
    seq._update_tracker(now, snapshot(2, now, observation(2, now, GroundPoint(600, 0))))
    seq._begin_green_transport(now, seq._tracker.tracks[0])
    assert seq._step_formal_green_align(now).state is MatchState.TRANSPORT_APPROACH_GREEN
    assert seq._step_formal_green_approach(now, .5).linear_velocity_m_s > 0
