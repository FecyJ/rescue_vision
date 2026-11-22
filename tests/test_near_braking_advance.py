"""Pickup braking advances independently of delayed images, without a crawl tail."""
from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.match import MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample, prep, sequence, start
from test_near_envelope_stop import occupied
from test_near_field_grasp import selector, target
from test_near_gripper_control import G, K, O


def test_pickup_no_longer_scales_speed_gain_by_total_stroke():
    pickup = sequence(forward_speed_m_s=.6, cruise_speed_scale=1.5,
                      terminal_speed_gain_s_inv=.7, deceleration_m_s2=100.)
    plan = selector().select((target(x=440),)).plan
    start(pickup, plan)
    speeds = [pickup.step(ms * 1_000_000, None,
                         cumulative_distance_m=plan.forward_distance_mm / 1000 * fraction).linear_velocity_m_s
              for ms, fraction in enumerate((0., .25, .5), 1)]
    assert speeds == pytest.approx([.9, .9, .9])


def test_speed_envelope_uses_action_response_and_has_no_crawl_floor():
    pickup = sequence(forward_speed_m_s=.6, cruise_speed_scale=1.5, deceleration_m_s2=.8)
    plan = selector().select((target(x=440),)).plan
    start(pickup, plan)
    total_m = plan.forward_distance_mm / 1000
    for remaining_m in (.3, .1, .05, .01, .003):
        speed = pickup._forward_speed(plan, total_m - remaining_m)
        assert 0 < speed <= .9
        assert speed * .08 + speed**2 / (2 * .8) <= remaining_m + 1e-12
    assert pickup._forward_speed(plan, total_m - .001) == 0
    assert pickup._forward_speed(plan, total_m) == 0


def test_measured_braking_does_not_discard_remaining_encoder_stroke():
    pickup = sequence(near_camera_control=True, deceleration_m_s2=.8)
    plan = selector().select((target(x=440),)).plan
    start(pickup, plan)
    pickup.observe_motion(motion_sample(90_000_000, count=100))
    pickup.observe_motion(motion_sample(100_000_000, count=200))
    # 0.2 m/s: 20 ms telemetry + 40 ms command + 40 ms response + braking = 45 mm.
    distance = plan.forward_distance_mm / 1000 - .04
    advancing = pickup.step(120_000_000, None, cumulative_distance_m=distance,
                          wheel_speeds_m_s=(.2, .2))
    assert advancing.state is State.FORWARD
    assert advancing.linear_velocity_m_s > 0 and not advancing.soft_brake
    assert advancing.gripper_angles_deg is None and pickup.result is None
    assert pickup._forward_braking_distance_m == pytest.approx(.045)
    for ms in range(125, 200, 5):
        # Even a real early stop cannot stand in for arrival at the endpoint.
        decision = pickup.step(ms * 1_000_000, None, cumulative_distance_m=distance,
                               wheel_speeds_m_s=(0., 0.))
        assert decision.state is State.FORWARD and decision.linear_velocity_m_s > 0
        assert pickup.result is None


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("shortfall_mm", [5, 20, 50])
def test_early_real_stop_resumes_remaining_stroke_with_delayed_flickering_images(
    poll_ms, delay_ms, period_ms, shortfall_mm,
):
    pickup = sequence(near_camera_control=True, max_observation_age_ms=1200,
                      deceleration_m_s2=.8)
    plan = selector().select((target(x=440),)).plan
    start(pickup, plan)
    distance = (plan.forward_distance_mm - shortfall_mm) / 1000
    latest = None
    speed = 0.
    resumed_ms = None
    for ms in range(poll_ms, 2000, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            pickup.observe_motion(motion_sample(ms * 1_000_000, count=round(distance * 10000)))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            latest = prep(plan, (ms-delay_ms) * 1_000_000)
            if (ms-delay_ms) // period_ms % 2:
                latest = replace(latest, targets=latest.targets + (target(99, x=600, y=200),))
        decision = pickup.step(ms * 1_000_000, latest, cumulative_distance_m=distance,
                               wheel_speeds_m_s=(speed, speed))
        assert decision.state is not State.ABORTED, decision.reason
        speed = decision.linear_velocity_m_s
        if speed > 0:
            resumed_ms = resumed_ms or ms
        if distance * 1000 < plan.forward_distance_mm - pickup.stop_tolerance_m * 1000:
            assert pickup.result is None
            assert decision.gripper_angles_deg is None
            assert speed > 0
        if pickup.result is not None:
            assert decision.gripper_angles_deg == pickup.closed_angles
            assert pickup.progress_mm(distance) >= plan.forward_distance_mm - 2
            break
    assert resumed_ms == poll_ms
    assert pickup.result is not None


def simulate_pickup(poll_ms, delay_ms, period_ms, *, legacy=False, stroke_mm=200):
    """Synthetic plant: 40 ms target refresh, 40 ms response, measured encoder/IMU.

    Acceleration is 1.6 m/s². Planned deceleration is 0.8; legacy soft-braking
    uses the existing global 4 m/s². These are software timings, not vehicle data.
    """
    runtime = load_runtime_config("configs/runtime.match.yaml")
    pickup = runtime.build_match_sequence()._near_field_pickup
    assert pickup is not None
    pickup.entry_confirmation_enabled = False
    plan = selector().select((target(x=440),)).plan
    plan = replace(plan, forward_distance_mm=float(stroke_mm))
    start(pickup, plan)
    dt = poll_ms / 1000
    distance = speed = motor_target = 0.
    pending = []
    latest = None
    braking = False
    brake_started_ms = None
    peak_speed = 0.
    history = []
    for ms in range(poll_ms, 5000, poll_ms):
        while pending and pending[0][0] <= ms:
            _, motor_target = pending.pop(0)
        deceleration = 4. if legacy and braking else .8
        delta = motor_target - speed
        next_speed = speed + min(delta, 1.6 * dt) if delta > 0 else speed + max(delta, -deceleration * dt)
        distance += (speed + next_speed) * .5 * dt
        speed = next_speed
        peak_speed = max(peak_speed, speed)
        if ms % 10 == 0:
            pickup.observe_motion(motion_sample(ms * 1_000_000, count=round(distance * 10000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            # Peripheral targets flicker while published planning frames remain delayed.
            latest = prep(plan, (ms - delay_ms) * 1_000_000)
            if (ms - delay_ms) // period_ms % 2:
                latest = replace(latest, targets=latest.targets + (target(99, x=600, y=200),))
        if legacy:
            remaining = stroke_mm / 1000 - distance
            braking |= remaining <= 0
            if braking:
                target_speed = 0.
                brake_started_ms = brake_started_ms or ms
                if pickup.motion_evidence.stationary_since(ms * 1_000_000) is not None and speed == 0:
                    return ms, distance, peak_speed, history
            else:
                gain = min(8., .9 / (stroke_mm / 1000))
                bound = .8 * (math.sqrt(.15**2 + 2 * remaining / .8) - .15)
                target_speed = min(.9, max(.005, min(gain * remaining, bound)))
        else:
            decision = pickup.step(ms * 1_000_000, latest, cumulative_distance_m=distance,
                                   wheel_speeds_m_s=(speed, speed))
            assert decision.state is not State.ABORTED, decision.reason
            target_speed = decision.linear_velocity_m_s
            if decision.state is State.STOPPING:
                brake_started_ms = brake_started_ms or ms
                assert target_speed == 0 and not decision.soft_brake
                assert decision.gripper_angles_deg is None
            if brake_started_ms is not None:
                assert target_speed == 0, "braking must never resume endpoint crawling"
            if pickup.result is not None:
                assert decision.gripper_angles_deg == pickup.closed_angles
                assert pickup.motion_evidence.stationary_since(ms * 1_000_000) is not None
                assert speed <= pickup.alignment_motion_profile.stop_wheel_speed_m_s
                return ms, distance, peak_speed, history
        history.append((ms, distance, speed, target_speed))
        if ms % 40 == 0:
            pending.append((ms + 40, target_speed))
    pytest.fail(f"pickup did not complete: legacy={legacy}, distance={distance}, speed={speed}")


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("stroke_mm", [60, 200, 400])
def test_delayed_pickup_finishes_faster_without_restarting_brake(poll_ms, delay_ms, period_ms, stroke_mm):
    elapsed, distance, peak, _ = simulate_pickup(poll_ms, delay_ms, period_ms, stroke_mm=stroke_mm)
    legacy_elapsed, _, _, _ = simulate_pickup(poll_ms, delay_ms, period_ms, legacy=True, stroke_mm=stroke_mm)
    assert elapsed < legacy_elapsed
    assert elapsed < 2000
    assert peak <= .9
    assert abs(distance - stroke_mm / 1000) < .01
    assert distance >= stroke_mm / 1000 - .002


@pytest.mark.parametrize("classes,carried", [((G,), ()), ((K,), ()), ((O,), ()), ((G, K), ()), ((G,), (K,))])
def test_visual_single_close_still_overrides_distance_braking(classes, carried):
    pickup = sequence(near_camera_control=True, entry_min_inside_fraction=.9)
    plan = selector().select(tuple(target(i+1, x=440, y=i*50, cls=kind)
                                  for i, kind in enumerate(classes))).plan
    start(pickup, plan)
    distance = plan.forward_distance_mm / 1000 - .02
    decision = pickup.step(200_000_000, None, cumulative_distance_m=distance,
                           wheel_speeds_m_s=(.2, .2), carried_classes=carried,
                           near_detection_max_wheel_speed_m_s=.5,
                           near_observation=occupied(200, classes + carried, .9, capture_ms=100))
    assert decision.state is State.STOPPING
    single = len(classes) + len(carried) == 1
    assert decision.soft_brake is single
    assert (decision.gripper_angles_deg == pickup.closed_angles) is single


@pytest.mark.parametrize("failure", ["moving", "invalid", "duplicate", "stale", "missing_odometry", "danger"])
def test_predicted_stop_requires_real_control_evidence_and_clear_path(failure):
    pickup = sequence(near_camera_control=True)
    plan = selector().select((target(x=440),)).plan
    start(pickup, plan)
    distance = plan.forward_distance_mm / 1000
    pickup.observe_motion(motion_sample(90_000_000))
    pickup.observe_motion(motion_sample(100_000_000))
    assert pickup.step(100_000_000, None, cumulative_distance_m=distance,
                       wheel_speeds_m_s=(.2, .2)).state is State.STOPPING
    now = 110_000_000
    sample = motion_sample(now)
    if failure == "moving":
        sample = motion_sample(now, count=100)
    elif failure == "invalid":
        sample = motion_sample(now, flags=SensorFlags(0))
    elif failure == "duplicate":
        sample = replace(sample, sample_timestamp_us=100000)
    elif failure == "stale":
        now = 700_000_000
    if failure != "stale":
        pickup.observe_motion(sample)
    decision = pickup.step(now, None, cumulative_distance_m=None if failure == "missing_odometry" else distance,
                           path_clear=failure != "danger",
                           wheel_speeds_m_s=(.2, .2) if failure == "moving" else (0., 0.))
    assert pickup.result is None
    assert decision.state is (State.ABORTED if failure in {"missing_odometry", "danger"} else State.STOPPING)


def test_old_entry_frame_cannot_close_during_predicted_braking():
    pickup = sequence(near_camera_control=True)
    plan = selector().select((target(x=440),)).plan
    start(pickup, plan)
    distance = plan.forward_distance_mm / 1000 - .01
    decision = pickup.step(200_000_000, None, cumulative_distance_m=distance,
                           wheel_speeds_m_s=(.2, .2), near_detection_max_wheel_speed_m_s=.5,
                           near_observation=occupied(200, fraction=.99, capture_ms=0))
    assert decision.state is State.FORWARD and decision.linear_velocity_m_s > 0
    assert decision.gripper_angles_deg is None
    assert not decision.soft_brake and pickup._close_command_ns is None


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_predicted_stop_timeout_requires_new_scene_before_actual_retry(poll_ms, delay_ms, period_ms):
    pickup = sequence(near_camera_control=True, max_observation_age_ms=1200)
    plan = selector().select((target(x=440),)).plan
    start(pickup, plan)
    distance = plan.forward_distance_mm / 1000
    pickup.step(100_000_000, None, cumulative_distance_m=distance, wheel_speeds_m_s=(.2, .2))
    deadline = pickup._near_wait_deadline_ns
    failed = pickup.step(deadline, None, cumulative_distance_m=distance)
    assert failed.state is State.ABORTED and "stop_unconfirmed" in failed.reason
    # The same failed input cannot restart an identical zero-speed wait.
    for now in range(deadline + poll_ms*1_000_000, deadline + period_ms*1_000_000, poll_ms*1_000_000):
        assert pickup.step(now, prep(plan), cumulative_distance_m=distance).state is State.ABORTED
    capture_ns = deadline + period_ms*1_000_000
    # A newly observed, changed geometry at that region can produce a real new action.
    for stamp in range(capture_ns - 30_000_000, capture_ns + delay_ms*1_000_000 + 1, 10_000_000):
        pickup.observe_motion(motion_sample(stamp, count=round(distance*10000)))
    changed = selector().select((target(x=280, timestamp=capture_ns, frame=10),)).plan
    now = capture_ns + delay_ms*1_000_000
    waiting = replace(prep(changed, capture_ns, ready=False), checked_member_ids=None)
    assert pickup.step(now, waiting, cumulative_distance_m=distance).state is State.VERIFYING
    resumed = pickup.step(now + poll_ms*1_000_000, prep(changed, capture_ns), cumulative_distance_m=distance)
    assert resumed.state is State.OPENING and resumed.linear_velocity_m_s > 0


def test_formal_factory_shares_prediction_and_motor_deceleration_only_during_pickup():
    runtime = load_runtime_config("configs/runtime.match.yaml")
    match = runtime.build_match_sequence()
    pickup = match._near_field_pickup
    assert pickup is not None
    assert pickup.stop_tolerance_m == .002
    assert pickup.deceleration_m_s2 == .8
    assert match.motion_acceleration_limits is None
    match.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
    for state in (State.OPENING, State.FORWARD, State.STOPPING):
        pickup.state = state
        limits = match.motion_acceleration_limits
        assert limits.linear_deceleration_m_s2 == pickup.deceleration_m_s2
        assert limits.linear_acceleration_m_s2 is None
    pickup.state = State.VERIFY_CARGO
    assert match.motion_acceleration_limits is None


@pytest.mark.parametrize("value", [0, -1, float("nan"), True])
def test_stop_tolerance_rejects_invalid_values(value):
    from rescue_vision.config.near_field_grasp import NearFieldGraspConfig
    with pytest.raises(ValueError, match="stop_tolerance_mm"):
        NearFieldGraspConfig(stop_tolerance_mm=value)
