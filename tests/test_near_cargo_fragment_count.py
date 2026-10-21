"""1738: fragmented black silhouettes must not release legal two-green/one-black cargo."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState
from rescue_vision.app.near_gripper import (
    half_clamped_adjustment,
    legal_observed_cargo,
    near_cargo_violation,
    observe_near_cargo,
)
from test_gripper_width_sequence import motion_sample
from test_match_near_field import _complete_supply_pickup, _sequence
from test_near_field_grasp import target
from test_near_gripper_control import B, G, K, O, near


def fragmented_black(now_ms, *, capture_ms=None, quality=('occluded_or_irregular',)):
    observation = near(now_ms, (G, G, K, K), capture_ms=capture_ms)
    return replace(observation, targets=tuple(
        replace(t, instances_resolved=False, quality=quality, visible_area_px=t.visible_area_px/2) if t.appearance_class is K else t
        for t in observation.targets))


@pytest.mark.parametrize('quality', [('occluded_or_irregular',), ('partial_shape',),
                                    ('roi_clipped', 'occluded_or_irregular')])
def test_fragmented_black_is_class_evidence_without_an_extra_object_count(quality):
    observation = fragmented_black(700, quality=quality)
    cargo = observe_near_cargo(observation)
    assert len(cargo.targets) == 4  # Keep all original contours.
    assert cargo.classes == (G, G, K)  # Two half-area black pieces make one black.
    assert cargo.count_resolved
    assert near_cargo_violation(cargo, first_delivery=False, capacity=3) is None
    assert legal_observed_cargo(observation, first_delivery=False, capacity=3) == (G, G, K)


@pytest.mark.parametrize('classes,quality,reason', [
    ((G, G, K, K), (), 'capacity_exceeded'),
    ((G, G, K, K), ('roi_clipped',), 'capacity_exceeded'),
    ((G, G, K, K), ('unresolved_contact',), 'capacity_exceeded'),
    ((G, G, K, K, K), ('occluded_or_irregular',), 'capacity_exceeded'),
    ((G, G, G, K), ('occluded_or_irregular',), 'capacity_exceeded'),
    ((G, G, K, B), ('occluded_or_irregular',), 'blue_danger'),
    ((O, G), ('occluded_or_irregular',), 'injured_mixed_or_multiple'),
])
def test_intact_count_lower_bound_and_distinct_classes_still_reject_illegal_cargo(classes, quality, reason):
    observation = near(700, classes)
    # Only the last component is uncertain: unrelated uncertainty must not
    # erase intact object counts or evidence of a different class.
    observation = replace(observation, targets=observation.targets[:-1] + (
        replace(observation.targets[-1], quality=quality,
                instances_resolved=quality != ('unresolved_contact',)),))
    violation = near_cargo_violation(observe_near_cargo(observation), first_delivery=False, capacity=3)
    assert reason in violation


def test_first_delivery_and_multiple_intact_contact_components_keep_their_rules():
    observation = near(700, (G, G))
    observation = replace(observation, targets=tuple(replace(t, instances_resolved=False,
        quality=('unresolved_contact',)) for t in observation.targets))
    assert 'first_delivery' in near_cargo_violation(
        observe_near_cargo(observation), first_delivery=True, capacity=3)
    assert 'first_delivery' in near_cargo_violation(
        observe_near_cargo(fragmented_black(700)), first_delivery=True, capacity=3)


def test_half_clamp_prediction_uses_same_fragment_count_evidence():
    observation = fragmented_black(700)
    observation = replace(observation, targets=(replace(observation.targets[0], half_clamped=True),
                                              *observation.targets[1:]))
    # Black fragments do not change the legal three-object area estimate.
    assert half_clamped_adjustment(observation, first_delivery=False, capacity=3) == .03
    resolved = near(700, (G, G, K))
    resolved = replace(resolved, targets=(replace(resolved.targets[0], half_clamped=True),
                                        *resolved.targets[1:]))
    assert half_clamped_adjustment(resolved, first_delivery=False, capacity=3) == .03
    full = near(700, (G, G, K, K))
    full = replace(full, targets=(replace(full.targets[0], half_clamped=True), *full.targets[1:]))
    assert half_clamped_adjustment(full, first_delivery=False, capacity=3) == -.06


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_confirmed_legal_trip_keeps_moving_through_delayed_black_fragments(poll_ms, delay_ms, period_ms):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow._started = True
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._latest_heading_rad = 0.
    members = (target(i=1, cls=G, y=-30), target(i=2, cls=G, y=0), target(i=3, cls=K, y=30))
    assert _complete_supply_pickup(flow, members).state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    pickup.state = GripperWidthPickupState.VERIFY_CARGO
    pickup._near_capture_floor_ns = pickup.result.completed_timestamp_ns + 100_000_000
    flow._latest_near_observation = near(700, (G, G, K), capture_ms=400)
    assert flow._near_cargo_conflict(700_000_000) is None
    assert flow._transport_target_classes == (G, G, K)
    assert pickup.result.capture_confirmed

    distance = heading = linear = angular = 0.
    latest = flow._latest_near_observation
    fragments_seen = 0
    moved_with_fragments = False
    for ms in range(800, 3301, poll_ms):
        now = ms * 1_000_000
        distance += linear * poll_ms / 1000
        heading += angular * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(replace(motion_sample(now, gyro=round(angular * 1e6)),
                left_encoder_count=round((distance - heading * .1175) * 10000),
                right_encoder_count=round((distance + heading * .1175) * 10000)))
        if ms >= 800 + delay_ms and (ms - 800 - delay_ms) % period_ms == 0:
            capture_ms = ms - delay_ms
            latest = (fragmented_black(ms, capture_ms=capture_ms) if fragments_seen < 4
                      else near(ms, (G, G, K), capture_ms=capture_ms))
            fragments_seen += 1
            if fragments_seen % 2:
                outside = near(ms, (O, B), inside=False, enclosed=False, capture_ms=capture_ms)
                latest = replace(latest, targets=latest.targets + outside.targets)
        decision = flow.step(now, perception=None, near_observation=latest, heading_rad=heading,
            cumulative_distance_m=distance, left_speed_feedback_m_s=linear - angular * .1175,
            right_speed_feedback_m_s=linear + angular * .1175)
        assert decision.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE,
                                  MatchState.TRANSPORT_FORWARD, MatchState.TRANSPORT_RELEASE}
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert flow._transport_target_classes == (G, G, K) and flow.carried_target_count == 3
        assert flow._near_field_pickup.result.capture_confirmed
        assert not flow._can_greedy_pickup()
        linear, angular = decision.linear_velocity_m_s, decision.angular_velocity_rad_s
        if any(t.quality == ('occluded_or_irregular',) for t in latest.targets):
            moved_with_fragments |= bool(linear or angular)
    assert fragments_seen >= 5 and moved_with_fragments
    # A later real fourth intact object still causes immediate release.
    decision = flow.step(3_400_000_000, perception=None,
        near_observation=near(3400, (G, G, K, K), capture_ms=3100),
        heading_rad=heading, cumulative_distance_m=distance,
        left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert decision.gripper_posture is GripperPosture.OPEN


@pytest.mark.parametrize('mode', ['old', 'before_close', 'wrong_camera', 'future_result'])
def test_invalid_extra_count_evidence_cannot_release_confirmed_cargo(mode):
    flow = _sequence(transports=1)
    flow._transport_target_classes = (G, G, K)
    flow._near_gripper_closed_floor_ns = 100_000_000
    flow.state = MatchState.TRANSPORT_FORWARD
    observation = near(1000, (G, G, K, K), capture_ms=900)
    if mode == 'old':
        observation = near(1000, (G, G, K, K), capture_ms=200)
    elif mode == 'before_close':
        observation = near(1000, (G, G, K, K), capture_ms=50)
    elif mode == 'wrong_camera':
        observation = replace(observation, camera_id='main')
    else:
        observation = replace(observation, published_timestamp_ns=1_100_000_000)
    flow._latest_near_observation = observation
    assert flow._near_cargo_conflict(1_000_000_000) is None
    assert flow._transport_target_classes == (G, G, K)
