from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.match import MatchState
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample
from test_near_gripper_control import B, G, O, near


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('phase', ['pickup', 'transport', 'half_adjustment'])
def test_post_close_empty_cargo_reenters_grasp_with_delayed_near_frames(phase, poll_ms, delay_ms, period_ms):
    flow = closed_transport()
    flow._greedy_active = False
    flow._greedy_pickup_enabled = False
    flow._near_gripper_closed_floor_ns = 500_000_000
    pickup = flow._near_field_pickup
    pickup._near_wait_deadline_ns = 3_000_000_000
    if phase == 'pickup':
        flow.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
        flow._transport_target_classes = ()
    elif phase == 'half_adjustment':
        flow.state = MatchState.NEAR_CARGO_ADJUST
        flow._near_adjust_phase = 'verify'
        flow._near_adjust_phase_ns = 500_000_000
        flow._near_adjust_deadline_ns = 3_000_000_000
    latest = near(500, (G,), capture_ms=450)
    for ms in range(500 + poll_ms, 3000, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture_ms = ms - delay_ms
            latest = near(ms, (), capture_ms=capture_ms)
            if capture_ms // period_ms % 2:
                # Flickering objects outside the closed gripper are not cargo.
                latest = replace(latest, targets=near(ms, (B, O), inside=False,
                    enclosed=False, capture_ms=capture_ms).targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0.0, cumulative_distance_m=0.0)
        if decision.state is MatchState.SEARCH_CLUSTER:
            assert latest.captured_timestamp_ns >= 500_000_000
            assert 'near_closed_cargo_empty' in decision.reason
            assert decision.angular_velocity_rad_s != 0
            assert flow.carried_target_count == 0
            assert not flow._greedy_active and not flow._near_cargo_count_uncertain
            assert pickup.result is None
            assert flow._transport_count == 1  # No delivery is counted.
            break
    else:
        pytest.fail('Empty cargo did not restart grasp within the observation window')
    repeated = flow.step((ms + poll_ms) * 1_000_000, perception=None,
                         near_observation=latest, heading_rad=0.0, cumulative_distance_m=0.0)
    assert repeated.state is MatchState.SEARCH_CLUSTER
    assert repeated.angular_velocity_rad_s != 0


@pytest.mark.parametrize('evidence', ['old', 'stale', 'missing', 'occupied', 'unresolved', 'danger'])
def test_empty_cargo_restart_requires_current_post_close_evidence(evidence):
    flow = closed_transport()
    flow._near_gripper_closed_floor_ns = 500_000_000
    observation = near(600, ())
    now = 600_000_000
    if evidence == 'old':
        observation = near(600, (), capture_ms=450)
    elif evidence == 'stale':
        now = 2_000_000_000
    elif evidence == 'missing':
        observation = None
    else:
        observation = near(600, (B,) if evidence == 'danger' else (G,))
        if evidence == 'unresolved':
            observation = replace(observation, targets=tuple(replace(t, instances_resolved=False)
                                  for t in observation.targets))
    decision = flow.step(now, perception=None, near_observation=observation,
                         heading_rad=0.0, cumulative_distance_m=0.0)
    assert 'near_closed_cargo_empty' not in decision.reason
    assert flow.carried_target_count > 0
    if evidence == 'danger':
        assert decision.state is MatchState.MISGRASP_OPEN


@pytest.mark.parametrize('state', [State.FORWARD, State.STOPPING, State.CLOSING])
def test_empty_frame_during_active_grasp_does_not_cancel_action(state):
    flow = closed_transport()
    flow.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
    flow._near_field_pickup.state = state
    flow._latest_near_observation = near(600, ())
    assert flow._maybe_restart_empty_grasp(600_000_000) is None
    assert flow.carried_target_count == 1


def test_empty_frame_after_d2_does_not_interrupt_delivery():
    flow = closed_transport()
    flow._safe_zone_phase = 'd2_line'
    # Use an actual phase governed by the delivery state machine.
    flow._safe_zone_phase = next(iter(flow._D2_DELIVERY_PHASES))
    flow._latest_near_observation = near(600, ())
    assert flow._maybe_restart_empty_grasp(600_000_000) is None
