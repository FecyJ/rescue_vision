"""Missing entry/count confirmation never blocks a committed pickup."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample, start
from test_match_near_field import _sequence
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('classes,transports', [((G,), 0), ((G, K), 1), ((O,), 1)])
@pytest.mark.parametrize('evidence', ['missing', 'old', 'uncertain'])
def test_unconfirmed_entry_continues_task_and_moves_past_old_deadline(
    poll_ms, delay_ms, period_ms, classes, transports, evidence,
):
    flow = _sequence(transports=transports, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._started = flow.near_camera_control = True
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select(tuple(target(i + 1, cls=cls, y=i * 40 - 20)
                                   for i, cls in enumerate(classes))).plan
    start(pickup, plan)
    latest = None
    closed_ms = None
    moved = False
    for ms in range(poll_ms, 5000, poll_ms):
        now = ms * 1_000_000
        distance = min(ms * .0003, plan.forward_distance_mm / 1000)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now, count=round(distance * 10000),
                gyro=300000 if closed_ms is not None else 0))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture_ms = ms - delay_ms
            if closed_ms is None:
                latest = near(ms, (), capture_ms=capture_ms)
            elif evidence == 'missing':
                latest = None
            elif evidence == 'old':
                latest = near(ms, classes, capture_ms=closed_ms - 10)
            else:
                latest = near(ms, classes, capture_ms=capture_ms)
                # Presence survives even when no green/black count is usable.
                latest = replace(latest, targets=tuple(replace(t,
                    instances_resolved=False, visible_area_px=10,
                    quality=('roi_clipped', 'occluded_or_irregular')) for t in latest.targets))
            if latest is not None and capture_ms // period_ms % 2:
                latest = replace(latest, targets=latest.targets + near(ms, (G, O, B),
                    inside=False, enclosed=False, capture_ms=capture_ms).targets)
        decision = flow.step(now, perception=None, near_observation=latest,
            heading_rad=0.0 if closed_ms is None else .1, cumulative_distance_m=distance,
            left_speed_feedback_m_s=0 if closed_ms is None else -.01,
            right_speed_feedback_m_s=0 if closed_ms is None else .01)
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.SEARCH_CLUSTER,
                                      MatchState.BREAKUP_SETTLE}
        if pickup.result is None:
            continue
        if closed_ms is None:
            closed_ms = ms
            assert pickup.motion_evidence.stationary_since(now) is not None
            # No post-close observation or extra control cycle is required.
            assert pickup.result.completed_timestamp_ns == now
            assert decision.state is (MatchState.TRANSPORT_GREEDY_SCAN
                                      if classes == (G, K) else MatchState.TRANSPORT_ALIGN_RED_ZONE)
        assert pickup.state is State.VERIFY_CARGO
        assert not pickup.result.capture_confirmed
        assert flow._transport_target_classes == classes
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert not flow._near_field_failures
        moved |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
        if now > pickup._near_wait_deadline_ns + 1_000_000_000:
            assert moved
            break
    else:
        pytest.fail('unconfirmed pickup failed to advance past its old verification deadline')


@pytest.mark.parametrize('late', [(G,), (G, B), (O, G), (O, K), (O, B)])
def test_late_actual_evidence_still_confirms_or_releases_by_class_presence(late):
    from test_actual_near_cargo import closed_transport
    flow = closed_transport()
    planned = (O,) if O in late else (G,)
    flow._transport_target_classes = planned
    flow._near_gripper_closed_floor_ns = 500_000_000
    pickup = flow._near_field_pickup
    pickup._near_capture_floor_ns = 500_000_000
    pickup._near_wait_deadline_ns = 900_000_000
    evidence = near(2400, late, capture_ms=2000)
    if len(late) > 1:
        evidence = replace(evidence, targets=tuple(replace(t,
            instances_resolved=False, visible_area_px=10,
            quality=('occluded_or_irregular',)) for t in evidence.targets))
    decision = flow.step(2_400_000_000, perception=None, near_observation=evidence,
        heading_rad=.1, cumulative_distance_m=.01,
        left_speed_feedback_m_s=-.01, right_speed_feedback_m_s=.01)
    if late == (G,):
        assert decision.state is not MatchState.MISGRASP_OPEN
        assert pickup.result.capture_confirmed
    else:
        assert decision.state is MatchState.MISGRASP_OPEN
        assert ('near_cargo_blue_danger' if B in late
                else 'near_cargo_injured_mixed_or_multiple') in decision.reason


def test_count_uncertainty_does_not_gate_supplementary_pickup():
    flow = _sequence(transports=1)
    flow._transport_target_classes = (G,)
    flow._near_cargo_count_uncertain = True
    assert flow._can_greedy_pickup()


@pytest.mark.parametrize('mode', ['motion', 'invalid', 'duplicate', 'stale'])
def test_failed_entry_does_not_close_without_real_stationary_evidence(mode):
    from test_gripper_width_sequence import sequence
    pickup = sequence(near_camera_control=True)
    plan = selector().select((target(cls=O),)).plan
    start(pickup, plan)
    distance = plan.forward_distance_mm / 1000
    assert pickup.step(200_000_000, None, cumulative_distance_m=distance).state is State.STOPPING
    sample_ns = 210_000_000
    pickup.observe_motion(motion_sample(sample_ns))
    now = sample_ns + 100_000_000
    if mode == 'motion':
        pickup.observe_motion(motion_sample(now, count=100, gyro=200000))
    elif mode == 'invalid':
        pickup.observe_motion(motion_sample(now, flags=SensorFlags(0)))
    elif mode == 'duplicate':
        pickup.observe_motion(replace(motion_sample(now), sample_timestamp_us=sample_ns // 1000))
    else:
        now += 1_000_000_000
    decision = pickup.step(now, None, cumulative_distance_m=distance, near_observation=near(now // 1_000_000, (O,)))
    assert decision.state in {State.STOPPING, State.ABORTED}
    assert decision.gripper_angles_deg is None and pickup.result is None


@pytest.mark.parametrize('evidence_kind', ['missing', 'old', 'tiny_green', 'uncertain_orange'])
@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_reclosed_cargo_uncertainty_cannot_timeout_into_release(
    evidence_kind, poll_ms, delay_ms, period_ms,
):
    from test_half_clamped_cargo import flow_with_half
    flow = flow_with_half()
    planned = (O,) if evidence_kind == 'uncertain_orange' else (G,)
    flow._transport_target_classes = planned
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_used = True
    flow._near_adjust_phase = 'verify'
    flow._near_adjust_phase_ns = flow._cargo_capture_floor_ns = 500_000_000
    flow._near_adjust_deadline_ns = 1_500_000_000
    latest = None
    resumed = moved = False
    for ms in range(600, 2600, poll_ms):
        now = ms * 1_000_000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            if evidence_kind == 'missing':
                latest = None
            else:
                latest = near(ms, planned, capture_ms=450 if evidence_kind == 'old' else ms - delay_ms)
                latest = replace(latest, targets=tuple(replace(t, instances_resolved=False,
                    visible_area_px=10, quality=('occluded_or_irregular',)) for t in latest.targets))
        decision = flow.step(now, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=0.,
            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.SEARCH_CLUSTER}
        assert flow._transport_target_classes == planned
        if now >= flow._near_adjust_deadline_ns:
            assert decision.state is not MatchState.NEAR_CARGO_ADJUST
        resumed |= decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
        moved |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
    assert resumed and moved
