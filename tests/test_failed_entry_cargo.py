from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample, start
from test_match_near_field import _sequence
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('classes', [(O,), (G, K)])
def test_missed_entry_accounts_for_exit_closure_before_selecting_another_class(
    poll_ms, delay_ms, period_ms, classes,
):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow._started = True
    flow.near_camera_control = True
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select(tuple(target(i + 1, cls=cls, y=i * 40 - 20)
                                   for i, cls in enumerate(classes))).plan
    start(pickup, plan)
    latest = None
    closing_ms = mechanical_ms = None
    exited_ms = None
    for ms in range(poll_ms, 6500, poll_ms):
        distance = min(ms * .0003, plan.forward_distance_mm / 1000)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000, count=round(distance * 10000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture_ms = ms - delay_ms
            # Open-jaw entry fails, but closing the exit jaws gathers the body.
            # No main-camera frame or new preparation ever arrives.
            observed = classes if mechanical_ms is not None and capture_ms >= mechanical_ms else ()
            latest = near(ms, observed, capture_ms=capture_ms)
            if capture_ms // period_ms % 2:
                latest = replace(latest, targets=latest.targets + near(
                    ms, (G, O, B), inside=False, enclosed=False, capture_ms=capture_ms).targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0.0, cumulative_distance_m=distance)
        assert decision.state not in {MatchState.SEARCH_CLUSTER, MatchState.TRANSPORT_APPROACH_GREEN}
        if pickup.state is State.CLOSING:
            closing_ms = closing_ms or ms
            assert pickup.motion_evidence.stationary_since(ms * 1_000_000) is not None
        if pickup.state is State.VERIFY_CARGO:
            mechanical_ms = mechanical_ms or ms
            assert pickup.result is None and flow.carried_target_count == 0
            assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
        if pickup.state is State.COMPLETE:
            exited_ms = ms
            assert pickup.result.capture_confirmed
            assert pickup.result.completed_timestamp_ns == mechanical_ms * 1_000_000
            assert flow._transport_target_classes == classes
            if classes == (O,):
                assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
                assert not flow._can_greedy_pickup()
                assert flow._safe_zone_transport_endpoint() == flow.config.safe_zone_injured_target_field
            else:
                assert decision.state is MatchState.TRANSPORT_GREEDY_SCAN
                assert flow.near_field_policy.allowed_classes == frozenset((G, K))
                assert flow.near_field_policy.max_targets == 1
            break
    assert closing_ms is not None and exited_ms is not None and exited_ms < 5500
    # The recovered cargo produces actual motion without a new main frame.
    advanced = flow.step((exited_ms + poll_ms) * 1_000_000, perception=None,
                         near_observation=latest, heading_rad=0.0, cumulative_distance_m=distance,
                         left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
    assert advanced.linear_velocity_m_s != 0 or advanced.angular_velocity_rad_s != 0


@pytest.mark.parametrize('evidence,expected_state', [
    ('empty', MatchState.SEARCH_CLUSTER),
    ('missing', MatchState.MISGRASP_OPEN),
    ('old', MatchState.MISGRASP_OPEN),
    ('unresolved_multiple', MatchState.MISGRASP_OPEN),
    ('mixed', MatchState.MISGRASP_OPEN),
    ('danger', MatchState.MISGRASP_OPEN),
    ('first_orange', MatchState.MISGRASP_OPEN),
    ('first_uncertain_green', MatchState.MISGRASP_OPEN),
])
def test_failed_entry_reselects_only_with_post_close_empty_cargo(evidence, expected_state):
    flow = _sequence(transports=0 if evidence.startswith('first_') else 1, max_observation_age_ms=1200)
    flow._started = True
    flow.near_camera_control = True
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select((target(cls=O),)).plan
    point = plan.members[0].observation.ground_point
    flow._latest_heading_rad = 0.0
    flow._adopt_grasp_task(0, track_id=1, target_class=O,
                          point=point, field=FieldPoint(point.x, point.y))
    flow.grasp_task.core = plan.members
    start(pickup, plan)
    latest = None
    closed_ms = None
    for ms in range(10, 6000, 10):
        distance = min(ms * .0003, plan.forward_distance_mm / 1000)
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000, count=round(distance * 10000)))
        if ms % 250 == 0:
            if closed_ms is None or evidence == 'empty':
                latest = near(ms, ())
            elif evidence == 'missing':
                latest = None
            elif evidence == 'old':
                latest = near(ms, (O,), capture_ms=closed_ms - 10)
            else:
                latest = near(ms, (O, G) if evidence == 'mixed' else (O, B) if evidence == 'danger'
                              else (O, O) if evidence == 'unresolved_multiple'
                              else (G,) if evidence == 'first_uncertain_green' else (O,))
                if evidence == 'unresolved_multiple':
                    latest = replace(latest, targets=tuple(replace(t, instances_resolved=False) for t in latest.targets))
                if evidence == 'first_uncertain_green':
                    latest = replace(latest, targets=(replace(latest.targets[0],
                        quality=('roi_clipped', 'occluded_or_irregular')),))
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0.0, cumulative_distance_m=distance)
        if pickup.state is State.VERIFY_CARGO:
            closed_ms = closed_ms or ms
        if decision.state is not MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            assert decision.state is expected_state
            assert flow.carried_target_count == 0 and pickup.result is None
            assert closed_ms is not None
            break
    else:
        pytest.fail('failed entry did not leave its cargo check within a bounded window')
    if evidence == 'empty':
        # The actual timeout/empty exit must retain physical failure memory,
        # rather than just testing the memory API with a fabricated failure.
        failure = flow._near_field_failures[-1]
        assert failure.target_class is O and failure.field_point is not None
        position = flow.estimated_field_position
        for next_ms in range(ms + 250, ms + 1250, 250):
            now = next_ms * 1_000_000
            flow._tracker.reset()
            observation = target(next_ms, cls=O, x=failure.field_point.x - position.x,
                                 y=failure.field_point.y - position.y,
                                 frame=next_ms, timestamp=now).observation
            flow._tracker.update(now, (observation,))
            assert flow._target_attempt_blocked(flow._tracker.tracks[0], now)
            assert flow._find_approach_seed(now) is None
        assert decision.angular_velocity_rad_s != 0


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('cause', ['contact', 'quality'])
@pytest.mark.parametrize('next_classes', [(O,), (O, O), (O, G), (O, B)])
def test_failed_entry_single_uncertain_orange_transports_then_checks_new_cargo(
    poll_ms, delay_ms, period_ms, cause, next_classes,
):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._started = True
    flow.near_camera_control = True
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select((target(cls=O),)).plan
    start(pickup, plan)
    latest = None
    mechanical_ms = pending_ms = None
    moved_pending = False
    for ms in range(poll_ms, 6500, poll_ms):
        now = ms * 1_000_000
        distance = min(ms * .0003, plan.forward_distance_mm / 1000)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now, count=round(distance * 10000),
                                                   gyro=300000 if pending_ms is not None else 0))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            if mechanical_ms is None or capture < mechanical_ms:
                # Force the actual WAIT_ENTRY timeout before exit closure.
                latest = near(ms, (), capture_ms=capture)
            elif pending_ms is None or capture < pending_ms + 2 * period_ms:
                latest = near(ms, (O,), capture_ms=capture)
                latest = replace(latest, targets=(replace(latest.targets[0],
                    instances_resolved=cause != 'contact',
                    quality=('unresolved_contact' if cause == 'contact' else 'occluded_or_irregular',)),))
            else:
                latest = near(ms, next_classes, capture_ms=capture)
            # Peripheral flicker is not additional cargo.
            if capture // period_ms % 2:
                latest = replace(latest, targets=latest.targets + near(ms, (G, B),
                    inside=False, enclosed=False, capture_ms=capture).targets)
        decision = flow.step(now, perception=None, near_observation=latest,
                             heading_rad=0.0 if pending_ms is None else .1,
                             cumulative_distance_m=distance,
                             left_speed_feedback_m_s=0 if pending_ms is None else -.01,
                             right_speed_feedback_m_s=0 if pending_ms is None else .01)
        if pickup.state is State.VERIFY_CARGO:
            mechanical_ms = mechanical_ms or ms
        if decision.state is MatchState.MISGRASP_OPEN:
            assert pending_ms is not None and moved_pending
            assert next_classes != (O,)
            assert ('near_cargo_blue_danger' if B in next_classes
                    else 'near_cargo_injured_mixed_or_multiple') in decision.reason
            break
        assert decision.state not in {MatchState.SEARCH_CLUSTER, MatchState.TRANSPORT_GREEDY_SCAN,
                                      MatchState.BREAKUP_SETTLE}
        if pickup.result is None:
            continue
        assert pickup._checking_failed_entry and mechanical_ms is not None
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert flow._transport_target_classes == (O,) and flow.carried_target_count == 1
        assert flow._safe_zone_transport_endpoint() == flow.config.safe_zone_injured_target_field
        assert not flow._can_greedy_pickup()
        assert pickup.result.completed_timestamp_ns == mechanical_ms * 1_000_000
        if pickup.result.capture_confirmed:
            assert next_classes == (O,) and pending_ms is not None and moved_pending
            assert pickup.result.observed_count_resolved and not flow._near_cargo_count_uncertain
            assert flow._stationary_motion.stationary_since(now) is None
            break
        pending_ms = pending_ms or ms
        assert pending_ms - mechanical_ms <= delay_ms + 2 * period_ms
        assert pickup.result.observed_classes == (O,) and not pickup.result.observed_count_resolved
        assert flow._near_cargo_count_uncertain
        moved_pending |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
    else:
        pytest.fail('failed-entry orange did not transport and consume new cargo evidence in time')


@pytest.mark.parametrize('mode', ['motion', 'invalid', 'duplicate', 'stale'])
def test_failed_entry_does_not_close_without_real_stationary_evidence(mode):
    from test_gripper_width_sequence import sequence
    pickup = sequence(near_camera_control=True)
    plan = selector().select((target(cls=O),)).plan
    start(pickup, plan)
    distance = plan.forward_distance_mm / 1000
    pickup.step(200_000_000, None, cumulative_distance_m=distance)
    deadline = pickup._near_wait_deadline_ns
    assert pickup.step(deadline, None, cumulative_distance_m=distance).state is State.STOPPING
    pickup.observe_motion(motion_sample(deadline))
    now = deadline + 100_000_000
    if mode == 'motion':
        pickup.observe_motion(motion_sample(now, count=100, gyro=200000))
    elif mode == 'invalid':
        pickup.observe_motion(motion_sample(now, flags=SensorFlags(0)))
    elif mode == 'duplicate':
        pickup.observe_motion(replace(motion_sample(now), sample_timestamp_us=deadline // 1000))
    else:
        now += 1_000_000_000
    decision = pickup.step(now, None, cumulative_distance_m=distance, near_observation=near(now // 1_000_000, (O,)))
    assert decision.state in {State.STOPPING, State.ABORTED}
    assert decision.gripper_angles_deg is None and pickup.result is None


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 500, 350), (5, 600, 400)])
@pytest.mark.parametrize('observed', [(K,), (G, K)])
@pytest.mark.parametrize('quality', [('unresolved_contact',), ('roi_clipped', 'occluded_or_irregular')])
@pytest.mark.parametrize('next_classes', [(G, K), (G, B), (G, G, G, K), (G, O)])
def test_failed_supplementary_entry_keeps_uncertain_supplies_then_rechecks(
    poll_ms, delay_ms, period_ms, observed, quality, next_classes,
):
    """1636: planned two blocks, only an irregular black silhouette registered."""
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._started = True
    flow.near_camera_control = True
    flow._transport_target_classes = (K,)
    flow._greedy_active = True
    flow._greedy_started_ns = 0
    flow._greedy_scan_attempted = True
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select((target(cls=K),)).plan
    start(pickup, plan)
    latest = None
    mechanical_ms = pending_ms = None
    moved_pending = False
    for ms in range(poll_ms, 6500, poll_ms):
        now = ms * 1_000_000
        distance = min(ms * .0003, plan.forward_distance_mm / 1000)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now, count=round(distance * 10000),
                gyro=300000 if pending_ms is not None else 0))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            if mechanical_ms is None or capture < mechanical_ms:
                latest = near(ms, (), capture_ms=capture)
            elif pending_ms is None or capture < pending_ms + 2 * period_ms:
                latest = near(ms, observed, capture_ms=capture)
                latest = replace(latest, targets=tuple(replace(t,
                    instances_resolved=quality != ('unresolved_contact',), quality=quality)
                    for t in latest.targets))
            else:
                latest = near(ms, next_classes, capture_ms=capture)
            if capture // period_ms % 2:
                latest = replace(latest, targets=latest.targets + near(ms, (G, O, B),
                    inside=False, enclosed=False, capture_ms=capture).targets)
        decision = flow.step(now, perception=None, near_observation=latest,
            heading_rad=0.0 if pending_ms is None else .1, cumulative_distance_m=distance,
            left_speed_feedback_m_s=0 if pending_ms is None else -.01,
            right_speed_feedback_m_s=0 if pending_ms is None else .01)
        if pickup.state is State.VERIFY_CARGO:
            mechanical_ms = mechanical_ms or ms
        if decision.state is MatchState.MISGRASP_OPEN:
            assert pending_ms is not None and moved_pending
            assert next_classes != (G, K)
            reason = ('near_cargo_blue_danger' if B in next_classes else
                      'near_cargo_injured_mixed_or_multiple' if O in next_classes else
                      'near_cargo_capacity_exceeded')
            assert reason in decision.reason
            break
        assert decision.state not in {MatchState.SEARCH_CLUSTER, MatchState.TRANSPORT_GREEDY_SCAN,
                                      MatchState.BREAKUP_SETTLE}
        if pickup.result is None:
            continue
        assert pickup._checking_failed_entry and mechanical_ms is not None
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert pickup.result.completed_timestamp_ns == mechanical_ms * 1_000_000
        if pickup.result.capture_confirmed:
            assert next_classes == (G, K) and pending_ms is not None and moved_pending
            assert flow._transport_target_classes == (G, K) and flow.carried_target_count == 2
            assert pickup.result.observed_count_resolved and not flow._near_cargo_count_uncertain
            break
        pending_ms = pending_ms or ms
        assert pending_ms - mechanical_ms <= delay_ms + 2 * period_ms
        assert flow._transport_target_classes == observed
        assert flow.carried_target_count == len(observed)
        assert pickup.result.observed_classes == observed and not pickup.result.observed_count_resolved
        assert flow._near_cargo_count_uncertain
        assert not flow._can_greedy_pickup()
        moved_pending |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
    else:
        pytest.fail('uncertain supplies did not transport and recheck new cargo within the deadline')
