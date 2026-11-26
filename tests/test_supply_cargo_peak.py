"""Preserve observed supply peaks and reject unprompted black shadow class changes."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import SupplyCargoPeak, observe_near_cargo
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample
from test_near_gripper_control import B, G, K, O, near


def test_peak_uses_highest_whole_frame_not_sum_of_class_peaks():
    peak = SupplyCargoPeak()
    assert peak.retain((G, G)) == (G, G)
    assert peak.retain((K, K)) == (K, K)
    assert peak.retain((K,)) == (K, K)
    assert peak.retain((G, G, K)) == (G, G, K)
    assert peak.retain((G, K)) == (G, G, K)
    assert peak.retain(()) == ()
    assert peak.classes == (G, G, K)
    assert peak.retain((O,)) == (O,)
    assert not peak.classes
    peak.retain((G, G, K))
    peak.reset()
    assert peak.retain((G,)) == (G,)


def test_irregular_fragments_do_not_inflate_peak_count():
    evidence = near(600, (G, K, K))
    evidence = replace(evidence, targets=(evidence.targets[0],)+tuple(
        replace(t, instances_resolved=False, quality=("occluded_or_irregular",), visible_area_px=t.visible_area_px/2) for t in evidence.targets[1:]))
    peak = SupplyCargoPeak()
    assert peak.observe(observe_near_cargo(evidence)) == (G, K)


def test_completed_black_pickup_keeps_class_allowed_through_partial_views():
    peak=SupplyCargoPeak()
    peak.retain((G,))
    peak.note_completed_pickup((K,))
    evidence=near(700,(G,K))
    assert peak.filter_unexpected_black(evidence) is evidence
    assert peak.classes==(G,)  # The action does not invent an observed quantity.
    peak.retain((G,))
    assert peak.filter_unexpected_black(evidence) is evidence
    peak.reset()
    peak.retain((G,))
    # Reliable occupied black instances survive even without a planned black pickup.
    assert observe_near_cargo(peak.filter_unexpected_black(evidence)).classes==(G,K)


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
@pytest.mark.parametrize('completed_observation', [(), (G,)])
def test_completed_supplementary_black_survives_delayed_green_only_and_irregular_views(poll_ms,delay_ms,period_ms,completed_observation):
    from rescue_vision.app.gripper_width_sequence import GripperWidthPickupResult,GripperWidthPickupState
    flow=closed_transport()
    flow._supply_cargo_peak.retain((G,))
    pickup=flow._near_field_pickup
    pickup.result=GripperWidthPickupResult((9,),(K.value,),600_000_000,pickup.closed_angles,
        observed_classes=completed_observation)
    pickup.state=GripperWidthPickupState.COMPLETE
    flow._near_field_session_id=9
    flow._near_field_decision(600_000_000,pickup._decision(600_000_000,'complete',brake=True))
    assert flow._transport_target_classes==((G,) if completed_observation else (G,K))
    assert flow._supply_cargo_peak.black_pickup_completed
    speed=distance=0.
    latest=near(700,(G,),capture_ms=550)
    retained=moved=False
    for ms in range(700,2800,poll_ms):
        distance+=speed*poll_ms/1000
        if ms%10==0:flow.observe_grasp_motion(motion_sample(ms*1_000_000,count=10000+round(distance*10000)))
        if ms>=700+delay_ms and (ms-700-delay_ms)%period_ms==0:
            latest=near(ms,(G,) if retained and ms//period_ms%2 else (G,K),capture_ms=ms-delay_ms)
            if ms//period_ms%2:
                if len(latest.targets)>1:
                    latest=replace(latest,targets=(latest.targets[0],replace(latest.targets[1],quality=('occluded_or_irregular',))))
        d=flow.step(ms*1_000_000,perception=None,near_observation=latest,heading_rad=0.,
            cumulative_distance_m=distance,left_speed_feedback_m_s=speed,right_speed_feedback_m_s=speed)
        assert d.state is not MatchState.MISGRASP_OPEN
        if len(latest.targets)>1:
            assert flow._near_cargo_observation() is latest
            retained|=flow._transport_target_classes==(G,K)
            moved|=bool(d.linear_velocity_m_s or d.angular_velocity_rad_s)
        if retained:
            assert flow._transport_target_classes==(G,K)
        speed=d.linear_velocity_m_s
    assert retained and moved


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_transport_keeps_highest_observed_supply_count_when_hsv_merges_or_misses(poll_ms, delay_ms, period_ms):
    flow = closed_transport()
    flow._greedy_active = False
    latest = None
    speed = distance = 0.
    peak_seen = False
    moved_after_merge = False
    for ms in range(500, 3000, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
                count=10000 + round(distance * 10000)))
        if ms >= 500 + delay_ms and (ms - 500 - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            classes = (G, G, K) if not peak_seen else (G, K)
            latest = near(ms, classes, capture_ms=capture)
            if peak_seen and capture // period_ms % 2:
                latest = replace(latest, targets=tuple(replace(t, instances_resolved=False,
                    quality=("unresolved_contact",)) for t in latest.targets))
            if capture // period_ms % 2:
                latest = replace(latest, targets=latest.targets+near(ms, (O, B),
                    inside=False, enclosed=False, capture_ms=capture).targets)
        d = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                      heading_rad=0., cumulative_distance_m=distance,
                      left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert d.state is not MatchState.MISGRASP_OPEN, d.reason
        if flow.carried_target_count == 3:
            peak_seen = True
        if peak_seen:
            assert flow._transport_target_classes == (G, G, K)
            assert flow.carried_target_count == 3
            assert not flow._can_greedy_pickup()
            moved_after_merge |= bool(d.linear_velocity_m_s or d.angular_velocity_rad_s)
        speed = d.linear_velocity_m_s
    assert peak_seen and moved_after_merge


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_confirmed_single_green_ignores_black_shadow_even_when_repeated_on_new_frames(poll_ms):
    flow = closed_transport()
    flow._transport_count = 0
    flow._greedy_active = False
    flow._latest_near_observation = near(600, (G,), capture_ms=550)
    assert flow._near_cargo_conflict(600_000_000) is None
    assert flow._supply_cargo_peak.classes == (G,)
    for ms in range(700, 1200, poll_ms):
        obs = near(ms, (G, K), capture_ms=600 + (ms // 100) * 10)
        flow._latest_near_observation = replace(obs, targets=(obs.targets[0],
            replace(obs.targets[1], instances_resolved=False, quality=("occluded_or_irregular",))))
        assert flow._near_cargo_conflict(ms * 1_000_000) is None
        assert flow._transport_target_classes == (G,)
        assert flow._supply_cargo_peak.classes == (G,)
    assert 'black_shadow_ignored=True' in flow.near_cargo_diagnostic(1_200_000_000)


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_first_green_moves_through_new_black_shadow_and_missing_green_geometry(poll_ms, delay_ms, period_ms):
    flow = closed_transport()
    flow._transport_count = 0
    flow._greedy_active = False
    flow._latest_near_observation = near(600, (G,), capture_ms=550)
    assert flow._near_cargo_conflict(600_000_000) is None
    latest = None
    speed = distance = 0.
    moved = shadow_seen = False
    for ms in range(700, 3000, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
                count=10000 + round(distance * 10000)))
        if ms >= 700 + delay_ms and (ms - 700 - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            latest = near(ms, (G, K), capture_ms=capture)
            # Unresolved mechanism shadow must not become a reliable black instance.
            latest = replace(latest, targets=(replace(latest.targets[0], instances_resolved=False,
                quality=("roi_clipped", "unresolved_contact")),
                replace(latest.targets[1], instances_resolved=False, quality=("occluded_or_irregular",))))
            shadow_seen = True
        d = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                      heading_rad=0., cumulative_distance_m=distance,
                      left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert d.state not in {MatchState.MISGRASP_OPEN, MatchState.NEAR_CARGO_ADJUST}, d.reason
        assert flow._transport_target_classes == (G,)
        assert flow._supply_cargo_peak.classes == (G,)
        if shadow_seen:
            moved |= bool(d.linear_velocity_m_s or d.angular_velocity_rad_s)
        speed = d.linear_velocity_m_s
    assert shadow_seen and moved


@pytest.mark.parametrize("carried", [(G,), (G, G, K)])
@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_closed_transport_recovers_only_after_majority_of_five_black_votes(
        carried, poll_ms, delay_ms, period_ms):
    flow = closed_transport()
    flow._transport_count = int(len(carried) > 1)
    flow._transport_target_classes = carried
    flow._supply_cargo_peak.retain(carried)
    flow._greedy_active = False
    flow._near_adjust_half_open_angles_deg = (63., 117.)
    flow.config = replace(flow.config, green_max_age_ms=1000, near_detection_max_wheel_speed_m_s=.5)
    first_capture_ms = 550
    flicker = (True, False, False, True, False, False, True, False, True, True)
    last_result_ms = first_capture_ms + (len(flicker) - 1) * period_ms + delay_ms
    latest = None
    moved_with_candidate = False
    for ms in range(first_capture_ms, last_result_ms + 1, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        result_offset = ms - first_capture_ms - delay_ms
        if result_offset >= 0 and result_offset % period_ms == 0:
            index = result_offset // period_ms
            capture_ms = ms - delay_ms
            # A green miss can hide the overcount in a frame that still sees the extra black.
            visible_load = carried[1:] if len(carried) > 1 and index in (3, 8) else carried
            classes = visible_load + (K,) if flicker[index] else visible_load
            latest = near(ms, classes, capture_ms=capture_ms)
            if flicker[index]:
                latest = replace(latest, targets=latest.targets[:-1] + (
                    replace(latest.targets[-1], quality=("roi_clipped",),
                            visible_area_px=1800, inside_closed_gripper=False,
                            closed_overlap_fraction=.6, inside_supply_count_region=True),))
            if index % 2:
                latest = replace(latest, targets=latest.targets + near(
                    ms, (O, B), enclosed=False, inside=False, capture_ms=capture_ms).targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0., cumulative_distance_m=0.,
                             left_speed_feedback_m_s=.04, right_speed_feedback_m_s=-.04)
        if ms == last_result_ms:
            assert decision.state is MatchState.MISGRASP_OPEN
            assert ("first_delivery_requires_single_green" if carried == (G,)
                    else "capacity_exceeded:4>3") in decision.reason
            assert "excess_black_votes=3/3" in decision.reason
            assert "excess_black_window_frames=5/5" in decision.reason
        else:
            assert decision.state is not MatchState.MISGRASP_OPEN, decision.reason
            assert flow._transport_target_classes == carried
            if latest is not None and flicker[index]:
                moved_with_candidate |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
    assert moved_with_candidate


@pytest.mark.parametrize("gap", ["invalid_telemetry", "expired_capture", "reclose"])
def test_black_votes_start_over_after_observation_or_close_boundary(gap):
    flow = closed_transport()
    flow._transport_count = 0
    flow._supply_cargo_peak.retain((G,))
    flow._greedy_active = False

    def check(result_ms, capture_ms):
        flow._latest_near_observation = near(result_ms, (G, K), capture_ms=capture_ms)
        return flow._near_cargo_conflict(result_ms * 1_000_000)

    assert check(850, 550) is None
    assert check(1100, 800) is None
    assert flow._excess_black_confirmation.votes == 2
    if gap == "invalid_telemetry":
        flow.near_detection_gate.observe_speed(1_150_000_000, (.0, None), .5)
        flow.near_detection_gate.observe_speed(1_300_000_000, (.0, .0), .5)
    elif gap == "reclose":
        flow._greedy_active = True  # A supplementary opening preserves the previous load peak.
        flow._decision(1_150_000_000, 0., 0., "open", posture=GripperPosture.OPEN)
        flow._decision(1_200_000_000, 0., 0., "close", posture=GripperPosture.CLOSED)
    else:
        assert check(2300, 800) is None
        assert flow._excess_black_confirmation.votes == 0
    assert check(2500, 1050) is None  # Old or before the new capture boundary.
    assert flow._excess_black_confirmation.votes == 0
    assert check(2800, 2500) is None
    assert check(3050, 2750) is None
    assert check(3300, 3000) == "near_cargo_first_delivery_requires_single_green"


@pytest.mark.parametrize("classes, reason", [
    ((G, G, K, K, B), "near_cargo_blue_danger"),
    ((G, G, K, K, O), "near_cargo_injured_mixed_or_multiple"),
    ((G, G, G, K, K), "near_cargo_capacity_exceeded:5>3"),
])
def test_black_candidate_does_not_delay_an_independent_violation(classes, reason):
    flow = closed_transport()
    flow._transport_target_classes = (G, G, K)
    flow._supply_cargo_peak.retain(flow._transport_target_classes)
    flow._latest_near_observation = near(850, classes, capture_ms=550)
    assert flow._near_cargo_conflict(850_000_000) == reason


@pytest.mark.parametrize("classes,reason", [((G, B), "blue_danger"), ((G, O), "injured"),
    ((G, G, G, G), "capacity_exceeded"), ((G, G), "first_delivery")])
def test_peak_and_shadow_filter_do_not_hide_real_rule_violations(classes, reason):
    flow = closed_transport()
    flow._transport_count = 0
    flow._greedy_active = False
    flow._latest_near_observation = near(600, (G,), capture_ms=550)
    assert flow._near_cargo_conflict(600_000_000) is None
    flow._latest_near_observation = near(700, classes)
    flow._latest_speed_feedback = (0., 0.)
    assert reason in flow._near_cargo_conflict(700_000_000)


def test_new_grasp_and_supplementary_pickup_can_establish_real_black_cargo():
    flow = closed_transport()
    flow._greedy_active = False
    flow._supply_cargo_peak.retain((G,))
    flow.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
    flow._latest_near_observation = near(600, (G, K))
    assert flow._near_cargo_observation() is flow._latest_near_observation
    flow._supply_cargo_peak.retain((G, K))
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert flow._near_cargo_observation() is flow._latest_near_observation


def test_release_and_confirmed_empty_reset_peak_but_micro_open_and_supplement_keep_it():
    flow = closed_transport()
    flow._supply_cargo_peak.retain((G, G, K))
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._decision(600_000_000, 0, 0, "micro", posture=GripperPosture.OPEN)
    assert flow._supply_cargo_peak.classes == (G, G, K)
    flow.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
    flow._greedy_active = True
    flow._decision(700_000_000, 0, 0, "supplement", posture=GripperPosture.OPEN)
    assert flow._supply_cargo_peak.classes == (G, G, K)
    flow._greedy_active = False
    flow.state = MatchState.MISGRASP_OPEN
    flow._decision(800_000_000, 0, 0, "release", posture=GripperPosture.OPEN)
    assert not flow._supply_cargo_peak.classes
    flow._supply_cargo_peak.retain((G, K))
    flow._restart_after_empty_cargo(900_000_000)
    assert not flow._supply_cargo_peak.classes


def test_old_frame_cannot_raise_peak_or_seed_shadow_filter():
    flow = closed_transport()
    flow._latest_near_observation = near(600, (G, G, K), capture_ms=450)
    assert flow._near_cargo_conflict(600_000_000) is None
    assert not flow._supply_cargo_peak.classes


def test_closed_green_peak_keeps_resolved_black_half_outside_count_envelope():
    peak = SupplyCargoPeak()
    peak.retain((G,))
    evidence = near(100, (K,), inside=False, enclosed=False)
    black = replace(evidence.targets[0], half_clamped=True)
    filtered = peak.filter_unexpected_black(replace(evidence, targets=(black,)))
    assert filtered.targets == (black,)
    assert not observe_near_cargo(filtered).classes
    irregular = replace(black, instances_resolved=False)
    assert not peak.filter_unexpected_black(replace(evidence, targets=(irregular,))).targets
