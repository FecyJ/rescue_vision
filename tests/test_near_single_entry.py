"""Near occupancy closes single, grouped and supplementary pickups promptly."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.near_gripper import closure_ready, observe_near_cargo
from test_gripper_width_sequence import motion_sample, sequence, start
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize("kind", [G, K, O])
@pytest.mark.parametrize("fraction,ready", [(.599999, False), (.60, True), (.958, True)])
def test_single_entry_ignores_area_counts_quality_and_inside_boolean(kind, fraction, ready):
    observation = near(200, (kind,))
    observation = replace(observation, targets=tuple(replace(
        t, closed_overlap_fraction=fraction, visible_area_px=1.,
        instances_resolved=False, inside_closed_gripper=False, inside_closure=False,
        quality=("unresolved_contact", "partial_shape")) for t in observation.targets))
    assert not observe_near_cargo(observation).count_resolved
    assert closure_ready(observation, (kind,)) is ready
    pickup = sequence(near_camera_control=True)
    plan = selector().select((target(x=440, cls=kind),)).plan
    start(pickup, plan)
    decision = pickup.step(200_000_000, None, cumulative_distance_m=.01,
                           near_observation=observation)
    assert decision.state is (State.STOPPING if ready else State.FORWARD)
    assert decision.gripper_angles_deg == (pickup.closed_angles if ready else None)


@pytest.mark.parametrize("extra", [(O,), (G,), (G, K, B)])
def test_near_object_count_does_not_veto_single_orange_entry(extra):
    observation = near(200, (O,) + extra)
    assert closure_ready(observation, (O,))
    assert not closure_ready(near(200, (G, K, B)), (O,))
    assert not closure_ready(observation, ())


@pytest.mark.parametrize("expected,observed,ready", [
    ((G, G), (G, G), True),
    ((G, K), (G, K), True),
    ((G, G, K), (G, G, K), True),
    ((G, G), (G,), False),
    ((G, G), (G, K), False),
    ((G, K), (G, G), False),
    ((G, G, K), (G, K), False),
    ((G, G), (G, G, K), True),
])
@pytest.mark.parametrize("fraction", [.899999, .90])
def test_group_entry_requires_each_expected_class_and_count_inside(expected, observed, ready, fraction):
    observation = near(200, observed)
    observation = replace(observation, targets=tuple(replace(
        t, closed_overlap_fraction=fraction, inside_closed_gripper=False,
        inside_closure=False, quality=("roi_clipped",)) for t in observation.targets))
    assert closure_ready(observation, expected, min_inside_fraction=.90) is (ready and fraction >= .90)


@pytest.mark.parametrize("resolved", [False, True])
def test_one_large_carried_silhouette_cannot_close_a_supplementary_pickup(resolved):
    observation = near(200, (G,))
    observation = replace(observation, targets=(replace(observation.targets[0],
        visible_area_px=observation.single_supply_area_px[0] * 3,
        instances_resolved=resolved),))
    assert not closure_ready(observation, (G, G), min_inside_fraction=.90)


@pytest.mark.parametrize("classes,carried", [((G, K), ()), ((G,), (G,))])
def test_match_group_closes_on_one_near_frame_without_waiting_for_load_votes(classes, carried):
    from rescue_vision.app.near_gripper import SupplyConfirmationWindow
    from test_match_near_field import _sequence

    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, near_detection_max_wheel_speed_m_s=.5)
    flow.near_camera_control = True
    flow._transport_target_classes = carried
    flow._near_supply_confirmation = SupplyConfirmationWindow(3, 5)
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    pickup.entry_min_inside_fraction = .90
    plan = selector().select(tuple(target(i+1, x=440, y=i*50, cls=kind)
                                  for i,kind in enumerate(classes))).plan
    start(pickup, plan)
    observation = near(600, carried + classes, capture_ms=300)
    flow._near_supply_confirmation.observe(observation)
    flow._latest_near_observation = observation
    flow._latest_speed_feedback = (.1, .1)
    decision = flow._step_near_field_grasp(600_000_000, .01, None, True)
    assert len(flow._near_supply_confirmation.frames) == 1
    assert pickup.state is State.STOPPING
    assert decision.gripper_angles_deg == pickup.closed_angles and decision.soft_brake
    assert pickup._close_command_ns == 600_000_000


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("classes,carried", [
    ((G, G), ()), ((G, K), ()), ((G, G, K), ()),
    ((G,), (G,)), ((G, G), (K,)), ((K,), (G, G)),
])
def test_group_closes_on_delayed_entry_before_endpoint_and_hands_off_without_new_images(
    poll_ms, delay_ms, period_ms, classes, carried,
):
    pickup = sequence(near_camera_control=True, max_observation_age_ms=1200,
                      entry_min_inside_fraction=.90, forward_speed_m_s=.1, cruise_speed_scale=1.5,
                      terminal_speed_gain_s_inv=8., deceleration_m_s2=.8)
    plan = selector().select(tuple(target(i + 1, x=440, y=(i - (len(classes)-1)/2)*50, cls=kind)
                                  for i, kind in enumerate(classes))).plan
    start(pickup, plan)
    distance = 0.
    latest = None
    close_ms = stopped_count = None
    expected = carried + classes
    for ms in range(poll_ms, 5000, poll_ms):
        if ms % 10 == 0:
            count = round(distance * 10000) if stopped_count is None else stopped_count
            pickup.observe_motion(motion_sample(ms * 1_000_000, count=count))
        if close_ms is None and ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture_ms = ms - delay_ms
            # First only the carried/partial load; then the last new object
            # remains at the mouth; finally every expected body reaches 90%.
            latest = near(ms, expected[:-1] if capture_ms < period_ms else expected,
                          capture_ms=capture_ms)
            if period_ms <= capture_ms < 2 * period_ms:
                latest = replace(latest, targets=latest.targets[:-1] + (
                    replace(latest.targets[-1], closed_overlap_fraction=.89),))
            if capture_ms // period_ms % 2:
                outside = near(ms, (B, O), inside=False, enclosed=False, capture_ms=capture_ms)
                latest = replace(latest, targets=latest.targets + outside.targets)
        decision = pickup.step(ms * 1_000_000, None, cumulative_distance_m=distance,
                               near_observation=latest, carried_classes=carried,
                               wheel_speeds_m_s=(.1, .1) if close_ms is None else (0., 0.),
                               near_detection_max_wheel_speed_m_s=.5)
        if ms < delay_ms + 2 * period_ms:
            assert decision.state is State.FORWARD
            assert decision.gripper_angles_deg is None and decision.linear_velocity_m_s > 0
            assert pickup._entry_capture_ns is None
        distance += decision.linear_velocity_m_s * poll_ms / 1000
        if decision.state is State.STOPPING:
            close_ms = close_ms or ms
            stopped_count = round(distance * 10000)
            assert close_ms == delay_ms + 2 * period_ms
            assert decision.soft_brake and decision.gripper_angles_deg == pickup.closed_angles
            assert decision.linear_velocity_m_s == 0 and pickup.result is None
            assert distance * 1000 < plan.forward_distance_mm - pickup.stop_tolerance_m * 1000
            latest = None
        if pickup.result is not None:
            assert close_ms is not None and ms - close_ms <= 100
            assert decision.gripper_angles_deg == pickup.closed_angles
            assert pickup.motion_evidence.stationary_since(ms * 1_000_000) is not None
            assert pickup.result.completed_timestamp_ns == close_ms * 1_000_000
            assert not pickup.result.capture_confirmed
            break
    else:
        pytest.fail("group did not close on entry and hand off after stopping")


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("classes,carried", [((G, K), ()), ((G,), (G,)), ((K,), (G, G))])
@pytest.mark.parametrize("evidence", ["missing", "only_carried", "partial", "unresolved"])
def test_group_without_complete_entry_keeps_moving_and_closes_on_checked_stop(
    poll_ms, delay_ms, period_ms, classes, carried, evidence,
):
    pickup = sequence(near_camera_control=True, max_observation_age_ms=1200,
                      entry_min_inside_fraction=.90, forward_speed_m_s=.3,
                      cruise_speed_scale=1.5, terminal_speed_gain_s_inv=8., deceleration_m_s2=.8)
    plan = selector().select(tuple(target(i+1, x=440, y=i*50, cls=kind)
                                  for i, kind in enumerate(classes))).plan
    start(pickup, plan)
    distance = 0.
    latest = None
    stop_ms = None
    for ms in range(poll_ms, 5000, poll_ms):
        if ms % 10 == 0:
            pickup.observe_motion(motion_sample(ms * 1_000_000, count=round(distance * 10000)))
        if evidence != "missing" and ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            latest = near(ms, carried if evidence == "only_carried" else carried + classes,
                          capture_ms=ms-delay_ms)
            if evidence == "partial":
                latest = replace(latest, targets=latest.targets[:-1] + (
                    replace(latest.targets[-1], closed_overlap_fraction=.89),))
            elif evidence == "unresolved":
                latest = replace(latest, targets=tuple(replace(t, instances_resolved=False,
                    visible_area_px=latest.single_supply_area_px[0]*3) for t in latest.targets))
        decision = pickup.step(ms * 1_000_000, None, cumulative_distance_m=distance,
                               near_observation=latest, carried_classes=carried)
        assert pickup._entry_capture_ns is None
        if decision.state is State.STOPPING:
            stop_ms = stop_ms or ms
            assert decision.linear_velocity_m_s == 0 and decision.gripper_angles_deg is None
            assert 0 <= plan.forward_distance_mm-distance*1000 <= pickup.stop_tolerance_m*1000
        elif pickup.result is None:
            assert decision.state is State.FORWARD and decision.linear_velocity_m_s > 0
        if pickup.result is not None:
            assert stop_ms is not None and ms-stop_ms <= 100
            assert decision.gripper_angles_deg == pickup.closed_angles
            assert not pickup.result.capture_confirmed
            break
        distance += decision.linear_velocity_m_s * poll_ms / 1000
    else:
        pytest.fail("uncertain group entry added a wait or failed to close at the checked stop")
