from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.app.near_gripper import EmptyCargoConfirmation
from test_gripper_width_sequence import motion_sample
from test_match_near_field import _sequence
from test_near_gripper_control import B, K, O, near


def test_empty_confirmation_counts_three_distinct_frames_and_ignores_polling():
    evidence = EmptyCargoConfirmation()
    for capture_ms in (100, 350, 600):
        observation = near(capture_ms + 300, (), capture_ms=capture_ms)
        for poll_ms in range(capture_ms + 300, capture_ms + 550, 5):
            assert evidence.observe(observation, poll_ms * 1_000_000,
                floor_ns=100_000_000, max_age_ns=1_200_000_000) is (capture_ms == 600)
        assert evidence.frames == (capture_ms - 100) // 250 + 1


@pytest.mark.parametrize('unresolved', [False, True])
def test_occupied_frame_resets_empty_progress_even_with_unresolved_count(unresolved):
    evidence = EmptyCargoConfirmation()
    for ms in (100, 350):
        assert not evidence.observe(near(ms, ()), ms * 1_000_000,
            floor_ns=0, max_age_ns=1_200_000_000)
    occupied = near(600, (K,))
    if unresolved:
        occupied = replace(occupied, targets=tuple(
            replace(t, instances_resolved=False) for t in occupied.targets))
    assert not evidence.observe(occupied, 600_000_000,
        floor_ns=0, max_age_ns=1_200_000_000)
    assert evidence.frames == 0
    for index, ms in enumerate((850, 1100, 1350), 1):
        assert evidence.observe(near(ms, ()), ms * 1_000_000,
            floor_ns=0, max_age_ns=1_200_000_000) is (index == 3)


@pytest.mark.parametrize('invalid', ['stale', 'pre_close', 'future', 'camera', 'coordinates', 'missing'])
def test_invalid_empty_frame_does_not_complete_confirmation(invalid):
    evidence = EmptyCargoConfirmation()
    for ms in (100, 350):
        evidence.observe(near(ms, ()), ms * 1_000_000,
            floor_ns=100_000_000, max_age_ns=1_200_000_000)
    observation, now = near(600, ()), 600_000_000
    if invalid == 'stale':
        now = 2_000_000_000
    elif invalid == 'pre_close':
        observation = near(600, (), capture_ms=50)
    elif invalid == 'future':
        observation = near(650, (), capture_ms=600)
    elif invalid == 'camera':
        observation = replace(observation, camera_id='main')
    elif invalid == 'coordinates':
        observation = replace(observation, coordinate_system='ground')
    else:
        observation = None
    assert not evidence.observe(observation, now,
        floor_ns=100_000_000, max_age_ns=1_200_000_000)
    assert evidence.frames == 0


def test_new_closure_requires_its_own_three_frames():
    evidence = EmptyCargoConfirmation()
    for ms in (100, 350):
        evidence.observe(near(ms, ()), ms * 1_000_000,
            floor_ns=0, max_age_ns=1_200_000_000)
    assert not evidence.observe(near(600, ()), 600_000_000,
        floor_ns=500_000_000, max_age_ns=1_200_000_000)
    assert evidence.frames == 1


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('empty_frames', [1, 2, 3, None])
def test_greedy_scan_with_intermittent_empty_frames_finishes_and_returns_to_transport(
    poll_ms, delay_ms, period_ms, empty_frames,
):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200, spin_angle_rad=1.5 * math.pi)
    flow._started = True
    flow._transport_target_classes = (K,)
    flow._latest_heading_rad = 0.0
    flow._begin_greedy_scan(0)
    latest = near(0, (K,))
    for ms in range(poll_ms, 6500, poll_ms):
        now = ms * 1_000_000
        if ms % 10 == 0:
            flow.observe_grasp_motion(replace(motion_sample(now), gyro_z_urad_s=-1_000_000))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture_ms = ms - delay_ms
            index = capture_ms // period_ms
            classes = (() if empty_frames is None or index % (empty_frames + 1) < empty_frames
                       else (K,))
            latest = near(ms, classes, capture_ms=capture_ms)
            # Outside orange/blue flickering does not interrupt empty evidence.
            if index % 2:
                outside = near(ms, (O, B), inside=False, enclosed=False, capture_ms=capture_ms)
                latest = replace(latest, targets=latest.targets + outside.targets)
        decision = flow.step(now, perception=None, near_observation=latest,
            heading_rad=-ms / 1000.0, cumulative_distance_m=0.0)
        assert flow.carried_target_count == 1
        assert flow._greedy_started_ns == 0
        assert 'near_closed_cargo_empty' not in decision.reason
        if decision.reason == 'greedy_return:scan_complete':
            assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
            assert not flow._greedy_active
            break
    else:
        pytest.fail('Flickering cargo prevented the scan from finishing')
    assert ms < 5000
    for next_ms in range(ms + poll_ms, ms + 310, poll_ms):
        now = next_ms * 1_000_000
        if next_ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now))
        action = flow.step(now, perception=None, near_observation=near(next_ms, (K,)),
            heading_rad=-ms / 1000.0, cumulative_distance_m=0.0,
            left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
        assert flow.state is not MatchState.TRANSPORT_GREEDY_SCAN
        if action.linear_velocity_m_s or action.angular_velocity_rad_s:
            break
    else:
        pytest.fail('Delivery did not resume a nonzero action')


@pytest.mark.parametrize('state', [MatchState.TRANSPORT_GREEDY_SCAN,
    MatchState.TRANSPORT_ALIGN_GREEN, MatchState.TRANSPORT_APPROACH_GREEN,
    MatchState.TRANSPORT_NEAR_FIELD_GRASP])
def test_empty_cargo_cannot_override_supplementary_pickup(state):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow._transport_target_classes = (K,)
    flow._greedy_active = True
    flow._greedy_progress_rad = 1.2
    flow._greedy_started_ns = 100_000_000
    flow.state = state
    for ms in (300, 600, 900, 1200):
        flow._latest_near_observation = near(ms, ())
        assert flow._maybe_restart_empty_grasp(ms * 1_000_000) is None
        assert flow.state is state
        assert flow.carried_target_count == 1
        assert flow._greedy_started_ns == 100_000_000
        assert flow._greedy_progress_rad == 1.2
    # Suppressed frames cannot trigger an immediate restart when pickup ends.
    flow._greedy_active = False
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    for index, ms in enumerate((1500, 1800, 2100), 1):
        flow._latest_near_observation = near(ms, ())
        decision = flow._maybe_restart_empty_grasp(ms * 1_000_000)
        if index < 3:
            assert decision is None
            assert flow.carried_target_count == 1
        else:
            assert decision is not None and flow.carried_target_count == 0
            assert decision.state is MatchState.SEARCH_CLUSTER


def test_supplementary_half_adjustment_retains_cargo_and_its_original_deadline():
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow._transport_target_classes = (K,)
    flow._greedy_active = True
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase = 'verify'
    flow._near_adjust_phase_ns = 100_000_000
    flow._near_adjust_deadline_ns = 2_000_000_000
    for ms in (300, 600, 900):
        flow._latest_near_observation = near(ms, ())
        decision = flow._step_near_cargo_adjustment(ms * 1_000_000)
        assert decision.state is MatchState.NEAR_CARGO_ADJUST
        assert flow.carried_target_count == 1
        assert flow._near_adjust_deadline_ns == 2_000_000_000
        assert 'empty_confirmation=0/3' in decision.reason


@pytest.mark.parametrize('classes', [(K, B), (O, K), (K, K, K, K)])
def test_supplementary_priority_keeps_explicit_cargo_violation_checks(classes):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow._started = True
    flow._transport_target_classes = (K,)
    flow._latest_heading_rad = 0.0
    flow._begin_greedy_scan(0)
    decision = flow.step(300_000_000, perception=None, near_observation=near(300, classes),
        heading_rad=0.0, cumulative_distance_m=0.0,
        left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.MISGRASP_OPEN
