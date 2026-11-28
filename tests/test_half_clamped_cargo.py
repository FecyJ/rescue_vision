from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import half_clamped_adjustment
from rescue_vision.geometry.types import RawPixel
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample
from test_match_near_field import _sequence
from test_near_gripper_control import B, G, K, O, near


def half_observation(now_ms, cargo=(G,), half=K, *, capture_ms=None):
    observation = near(now_ms, cargo, capture_ms=capture_ms)
    extra = near(now_ms, (half,), inside=False, enclosed=False, capture_ms=capture_ms).targets[0]
    return replace(observation, targets=observation.targets + (
        replace(extra, half_clamped=True, closed_overlap_fraction=.25 if half in {O, B} else 0.,
                tip_front_fraction=.5, tip_rear_fraction=.5),))


@pytest.mark.parametrize("cargo,half,first,distance", [
    ((G,), K, False, None), ((G, G), K, False, None), ((G, G, K), G, False, None),
    ((G,), O, False, -.06), ((G,), B, False, -.06), ((O,), O, False, -.06),
    ((), O, False, .03), ((), G, True, None), ((G,), G, True, None),
])
def test_half_cargo_direction_uses_rules_for_entire_predicted_load(cargo, half, first, distance):
    assert half_clamped_adjustment(half_observation(200, cargo, half), first_delivery=first, capacity=3) == distance


@pytest.mark.parametrize("supply", [G, K])
def test_supply_crossing_is_considered_when_injured_half_triggers(supply):
    orange = half_observation(200, (), O)
    companion = half_observation(200, (), supply).targets[0]
    companion = replace(companion, closed_overlap_fraction=.2)
    observation = replace(orange, targets=(*orange.targets, companion))
    assert half_clamped_adjustment(observation, first_delivery=False, capacity=3) == -.06


def flow_with_half(state=MatchState.TRANSPORT_RELEASE):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._started = True
    flow.state = state
    flow._transport_target_classes = (G,)
    if state is MatchState.TRANSPORT_RELEASE:
        flow._safe_zone_phase = "stopping_before_calibration"
    return flow


def observe_half_prefix(flow, observation):
    """Supply the first two views before an existing test presents the third."""
    for offset in (2, 1):
        earlier = replace(observation, frame_sequence=observation.frame_sequence - offset,
            captured_timestamp_ns=observation.captured_timestamp_ns - offset * 1_000_000,
            published_timestamp_ns=observation.published_timestamp_ns - offset * 1_000_000)
        flow._latest_near_observation = earlier
        assert flow._maybe_adjust_half_clamped(earlier.published_timestamp_ns) is None


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_forward_requires_three_consecutive_views_of_the_same_post_close_half(
        poll_ms, delay_ms, period_ms):
    flow = flow_with_half()
    flow._transport_target_classes = (O,)
    first_capture_ms = 200
    flow._near_gripper_closed_floor_ns = (first_capture_ms + 1) * 1_000_000
    latest = None
    final_frame_ms = first_capture_ms + 7 * period_ms + delay_ms
    progress = [0, 1, 2, 1, 0, 1, 2, 3]
    for ms in range(100, final_frame_ms + 501, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        capture_ms = ms - delay_ms
        if capture_ms >= first_capture_ms and (capture_ms - first_capture_ms) % period_ms == 0:
            index = (capture_ms - first_capture_ms) // period_ms
            latest = near(ms, (O,), capture_ms=capture_ms)
            if index != 4:
                latest = half_observation(ms, (), O, capture_ms=capture_ms)
                half = latest.targets[-1]
                u = 600 if index == 3 else (400 + index)
                box = tuple(RawPixel(u + du, 450 + dv) for du, dv in ((-10, -10), (10, 10)))
                half = replace(half, rotated_box=box, center=RawPixel(u, 450), component_id=index)
                latest = replace(latest, targets=(*latest.targets[:-1], half))
            if index % 2:
                outside = near(ms, (G, B), inside=False, enclosed=False, capture_ms=capture_ms)
                latest = replace(latest, targets=latest.targets + outside.targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0., cumulative_distance_m=0.)
        if ms < final_frame_ms:
            assert decision.state is not MatchState.NEAR_CARGO_ADJUST
            assert decision.gripper_posture is GripperPosture.CLOSED
            assert flow._near_adjust_forward_confirmation.frames == (progress[index] if latest else 0)
        elif decision.state is MatchState.NEAR_CARGO_ADJUST and decision.linear_velocity_m_s > 0:
            assert decision.gripper_posture is GripperPosture.OPEN
            assert ms <= final_frame_ms + 100
            break
    else:
        pytest.fail("Three continuous post-close views did not start a forward pulse")


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("change", ["deeper", "deeper_at_tips", "better_tips", "new_body"])
def test_cancelled_half_requires_geometry_change_before_retry(
        poll_ms, delay_ms, period_ms, change):
    flow = flow_with_half()
    flow._transport_target_classes = (O,)
    latest = None
    first_capture_ms = 200
    cancelled_ms = first_capture_ms + 3 * period_ms + delay_ms
    retry_ms = cancelled_ms + 6 * period_ms
    for ms in range(100, retry_ms + 2 * period_ms + 151, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000, gyro=300_000 if ms <= cancelled_ms else 0))
        capture_ms = ms - delay_ms
        if capture_ms >= first_capture_ms and (capture_ms - first_capture_ms) % period_ms == 0:
            latest = (near(ms, (O,), capture_ms=capture_ms) if ms == cancelled_ms
                      else half_observation(ms, (), O, capture_ms=capture_ms))
            if change == "new_body" and ms == retry_ms - period_ms:
                flicker = near(ms, (K,), inside=False, enclosed=False).targets[0]
                flicker = replace(flicker, center=RawPixel(700, 450))
                latest = replace(latest, targets=(*latest.targets, flicker))
            if ms >= retry_ms:
                target = latest.targets[-1]
                if change == "deeper":
                    target = replace(target, closed_overlap_fraction=(
                        target.closed_overlap_fraction + flow.config.half_clamp_retry_min_overlap_gain))
                elif change == "deeper_at_tips":
                    target = replace(target, tip_rear_fraction=.65)
                elif change == "better_tips":
                    target = replace(target, half_clamp_boundary_source="measured_tips")
                else:
                    target = replace(target, rotated_box=(), center=RawPixel(790, 400))
                latest = replace(latest, targets=(*latest.targets[:-1], target))
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0., cumulative_distance_m=0.)
        if ms < retry_ms:
            assert decision.gripper_posture is GripperPosture.CLOSED
            if ms == cancelled_ms:
                assert decision.state is MatchState.TRANSPORT_RELEASE
                assert decision.reason == "near_half_adjustment_forward_cancelled:new_closed_frame_lacks_confirmed_half"
                assert flow._near_adjust_count == 0
            if cancelled_ms < ms < retry_ms:
                assert decision.state is not MatchState.NEAR_CARGO_ADJUST
        elif decision.state is MatchState.NEAR_CARGO_ADJUST and decision.linear_velocity_m_s > 0:
            assert ms <= retry_ms + (2 * period_ms if change == "new_body" else 0) + 100
            break
    else:
        pytest.fail("A new run of three frames did not advance after cancellation")


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("retreat_m", [.06, .10])
@pytest.mark.parametrize("half,sign,actual", [(O, 1, (O,)), (B, -1, (G,))])
def test_half_regrip_uses_one_open_loop_pulse_and_half_open_jaws_despite_encoder_overshoot(
    poll_ms, delay_ms, period_ms, retreat_m, half, sign, actual,
):
    flow = flow_with_half()
    flow._transport_target_classes = actual
    flow.config = replace(flow.config, half_clamp_illegal_retreat_distance_m=retreat_m)
    nominal_distance = .03 if sign > 0 else retreat_m
    distance = speed = 0.0
    latest = None
    opened_ms = closed_ms = finished_ms = None
    started_ms = None
    pulse_ms = 0
    deadline_ns = None
    for ms in range(poll_ms, 6000, poll_ms):
        distance += speed * poll_ms / 1000
        # Reproduce millimetre error/overshoot from 2120: these changes must
        # never reverse or prolong the pulse. No new main-camera frame arrives.
        feedback_distance = distance
        if flow._near_adjust_phase == "move":
            feedback_distance += .008 if ms // poll_ms % 2 else -.005
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
                count=10000 + round(feedback_distance * 10000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            if closed_ms is not None and capture >= closed_ms + 50:
                latest = near(ms, actual, capture_ms=capture)
            else:
                latest = half_observation(ms, () if half is O else (G,), half, capture_ms=capture)
                outside = near(ms, (K,), inside=False, enclosed=False, capture_ms=capture)
                if capture // period_ms % 2:
                    latest = replace(latest, targets=latest.targets + outside.targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0.0, cumulative_distance_m=feedback_distance,
                             left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        if decision.state is MatchState.NEAR_CARGO_ADJUST:
            started_ms = started_ms or ms
            deadline_ns = deadline_ns or flow._near_adjust_deadline_ns
            assert flow._near_adjust_deadline_ns == deadline_ns
            assert decision.angular_velocity_rad_s == 0
            if decision.gripper_posture is GripperPosture.OPEN:
                opened_ms = opened_ms or ms
                assert decision.gripper_angles_deg == (45.0, 135.0)
            if opened_ms is not None and decision.gripper_posture is GripperPosture.CLOSED:
                closed_ms = closed_ms or ms
                assert abs(speed) < .01
                assert flow._stationary_motion.stationary_since(ms * 1_000_000) is not None
            if decision.linear_velocity_m_s:
                assert flow._noncontact_key is None
                assert opened_ms is not None and ms - opened_ms >= 50
                assert sign * decision.linear_velocity_m_s == pytest.approx(.1)
                assert "open_loop_move" in decision.reason
                pulse_ms += poll_ms
            speed = decision.linear_velocity_m_s
        elif started_ms is not None:
            assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE, decision.reason
            assert flow._transport_target_classes == actual
            assert flow.carried_target_count == len(actual)
            assert latest.captured_timestamp_ns >= flow._cargo_capture_floor_ns
            finished_ms = ms
            break
    assert pulse_ms == pytest.approx(nominal_distance / .1 * 1000, abs=poll_ms)
    assert closed_ms is not None and finished_ms is not None
    assert finished_ms - started_ms < 4000
    assert flow._near_adjust_count == (1 if half != B else 0)


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("resume_transport", [False, True])
def test_three_ordinary_half_clamp_strokes_share_the_closed_load_limit(
        poll_ms, delay_ms, period_ms, resume_transport):
    flow = flow_with_half()
    flow.config = replace(flow.config, suspend_near_cargo_recovery_en_route=False)
    flow._transport_target_classes = (O,)
    latest = None
    distance = speed = 0.
    move_started_ms = []
    exit_ms = []
    deadlines = []
    previous_state = flow.state
    near_half = half_observation(0, (), O).targets[0]
    near_half = replace(near_half, closed_overlap_fraction=.08,
                        half_clamp_boundary_source="closed_profile_occluded")
    weak_view_captured = 0
    for ms in range(poll_ms, 18_001, poll_ms):
        distance += speed * poll_ms / 1000
        count = 10000 + round(distance * 10000)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000, count=count))
        capture_ms = ms - delay_ms
        if capture_ms >= period_ms and capture_ms % period_ms == 0:
            latest = near(ms, (), capture_ms=capture_ms)
            target = near_half
            # The first post-close view reports the same block with missing
            # jaw geometry, as in the 22:54 pickup that resumed transport.
            if (resume_transport and flow._near_adjust_phase == "verify"
                    and flow._near_adjust_count > weak_view_captured
                    and flow._near_adjust_count < 3
                    and capture_ms * 1_000_000 >= flow._near_adjust_phase_ns):
                weak_view_captured = flow._near_adjust_count
                target = replace(target, half_clamped=False, half_clamp_boundary_source=None,
                                 tip_front_fraction=None, tip_rear_fraction=None)
            outside = near(ms, (B,), inside=False, enclosed=False, capture_ms=capture_ms)
            latest = replace(latest, targets=(target, *(
                outside.targets if capture_ms // period_ms % 2 else ())))
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0., cumulative_distance_m=distance,
                             left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        adjusting = decision.state is MatchState.NEAR_CARGO_ADJUST
        next_speed = decision.linear_velocity_m_s if adjusting else 0.
        if next_speed > 0 and speed == 0:
            move_started_ms.append(ms)
            deadlines.append(flow._near_adjust_deadline_ns)
            assert decision.gripper_posture is GripperPosture.OPEN
        if not adjusting and previous_state is MatchState.NEAR_CARGO_ADJUST:
            exit_ms.append(ms)
            assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
            assert decision.gripper_posture is GripperPosture.CLOSED
        if len(move_started_ms) == 3 and exit_ms and exit_ms[-1] > move_started_ms[-1]:
            if ms == exit_ms[-1]:
                assert decision.reason == "near_half_adjustment_limit_reached"
            assert not adjusting and flow._near_adjust_count == 3
            if ms - exit_ms[-1] >= delay_ms + 4 * period_ms:
                break
        speed = next_speed
        previous_state = decision.state
    else:
        pytest.fail("The closed load did not use and exhaust three half-clamp strokes")
    assert len(move_started_ms) == 3
    expected_sessions = 3 if resume_transport else 1 if poll_ms == 5 else 2
    assert len(exit_ms) == len(set(deadlines)) == expected_sessions


@pytest.mark.parametrize("state", [MatchState.SEARCH_CLUSTER, MatchState.BREAKUP_SETTLE])
def test_other_flows_intercept_half_cargo_before_state_dispatch(state):
    flow = flow_with_half(state)
    for ms in (100, 110, 120):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    evidence = half_observation(200, (), O)
    observe_half_prefix(flow, evidence)
    decision = flow.step(200_000_000, perception=None, near_observation=evidence,
                         heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is MatchState.NEAR_CARGO_ADJUST
    assert decision.gripper_posture is GripperPosture.OPEN


@pytest.mark.parametrize("invalid", ["moving", "invalid_flags", "duplicate", "missing"])
def test_half_adjustment_does_not_open_or_move_without_actual_stop_evidence(invalid):
    flow = flow_with_half()
    for ms in (100, 110, 120):
        sample = motion_sample(ms * 1_000_000, gyro=300000 if invalid == "moving" else 0,
                               flags=SensorFlags.IMU_VALID if invalid == "invalid_flags" else None)
        if invalid == "duplicate":
            sample = replace(sample, sample_timestamp_us=100000)
        if invalid != "missing":
            flow.observe_grasp_motion(sample)
    evidence = half_observation(200, (), O)
    observe_half_prefix(flow, evidence)
    decision = flow.step(200_000_000, perception=None, near_observation=evidence,
                         heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is MatchState.NEAR_CARGO_ADJUST
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.linear_velocity_m_s == 0
    # A repeated camera frame cannot extend the attempt; expiry exits it.
    deadline = flow._near_adjust_deadline_ns
    decision = flow.step(deadline, perception=None, near_observation=evidence,
                         heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert "deadline" in decision.reason


def test_half_adjustment_ignores_old_capture_and_has_bounded_retry_after_new_close():
    flow = flow_with_half()
    flow._near_gripper_closed_floor_ns = 500_000_000
    decision = flow.step(600_000_000, perception=None, near_observation=half_observation(600, (), O, capture_ms=450),
                         heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is not MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_count = 3
    assert flow._maybe_adjust_half_clamped(600_000_000) is None
    flow._latest_near_observation = half_observation(605, (G,), O)
    assert flow._maybe_adjust_half_clamped(605_000_000) is None
    flow._decision(610_000_000, 0, 0, "new_grasp", posture=GripperPosture.OPEN)
    assert flow._near_adjust_count == 0
    flow._decision(710_000_000, 0, 0, "new_close")
    evidence = half_observation(900, (), O)
    observe_half_prefix(flow, evidence)
    flow._latest_near_observation = evidence
    assert flow._maybe_adjust_half_clamped(900_000_000).state is MatchState.NEAR_CARGO_ADJUST


def test_half_adjustment_path_blocked_exits_without_commanding_motion():
    flow = flow_with_half()
    for ms in range(100, 321, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms == 200:
            evidence = half_observation(ms, (), O)
            observe_half_prefix(flow, evidence)
            flow.step(ms * 1_000_000, perception=None, near_observation=evidence,
                      heading_rad=0.0, cumulative_distance_m=0.0)
    flow._near_field_segment_clear = lambda *args, **kwargs: False
    decision = flow.step(320_000_000, perception=None, heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert "path_blocked" in decision.reason and decision.linear_velocity_m_s == 0
    assert "breakup_requested=True" in decision.reason


def test_half_adjustment_new_danger_geometry_blocks_actual_micro_motion():
    from rescue_vision.geometry.types import GroundPoint
    from test_match import observation, snapshot
    flow = flow_with_half()
    for ms in range(100, 321, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms == 200:
            evidence = half_observation(ms, (), O)
            observe_half_prefix(flow, evidence)
            flow.step(ms * 1_000_000, perception=None, near_observation=evidence,
                      heading_rad=0.0, cumulative_distance_m=0.0)
    danger = snapshot(1, 320_000_000, observation(1, 320_000_000, GroundPoint(190, 0), target_class=B))
    decision = flow.step(320_000_000, perception=danger, heading_rad=0.0, cumulative_distance_m=0.0)
    # Main blue geometry still blocks the complete physical forward stroke;
    # it no longer changes the direction through predicted cargo membership.
    assert decision.state is MatchState.MISGRASP_OPEN
    assert "path_blocked:blue_arm_sweep" in decision.reason
    assert decision.linear_velocity_m_s == 0
    assert "breakup_requested=True" in decision.reason


@pytest.mark.parametrize("kind", ["old", "still_half", "supply_half", "illegal", "unresolved", "empty"])
def test_reclosed_half_adjustment_consumes_only_new_cargo_and_retries_legal_pinch(kind):
    flow = flow_with_half()
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_count = 1
    flow._near_adjust_phase = "verify"
    flow._near_adjust_phase_ns = flow._cargo_capture_floor_ns = 500_000_000
    flow._near_adjust_deadline_ns = 2_000_000_000
    evidence = near(600, (G, K))
    if kind == "old":
        evidence = near(600, (G, K), capture_ms=450)
    elif kind == "still_half":
        evidence = half_observation(600, (), O)
    elif kind == "supply_half":
        evidence = half_observation(600, (G,), K)
    elif kind == "illegal":
        evidence = near(600, (G, B))
    elif kind == "empty":
        evidence = near(600, ())
    else:
        evidence = replace(evidence, targets=tuple(replace(t, instances_resolved=False) for t in evidence.targets))
    decision = flow.step(600_000_000, perception=None, near_observation=evidence,
                         heading_rad=0.0, cumulative_distance_m=0.0)
    if kind in {"old", "still_half"}:
        assert decision.state is MatchState.NEAR_CARGO_ADJUST
        if kind == "still_half":
            assert flow._near_adjust_phase == "verify"
            for ms in (650, 700):
                decision = flow.step(ms * 1_000_000, perception=None, near_observation=half_observation(ms, (), O),
                                     heading_rad=0., cumulative_distance_m=0.)
            assert flow._near_adjust_phase == "stop"
            assert flow._near_adjust_deadline_ns == 2_000_000_000
            assert decision.gripper_posture is GripperPosture.CLOSED
    elif kind == "unresolved":
        assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
        assert flow._transport_target_classes == (G, K)
        assert not flow._near_cargo_count_uncertain
    elif kind == "supply_half":
        assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
        assert flow._transport_target_classes == (G,)
    elif kind == "empty":
        assert decision.state is MatchState.NEAR_CARGO_ADJUST
        for ms in (650,700):
            decision=flow.step(ms*1_000_000,perception=None,near_observation=near(ms,()),
                heading_rad=0.,cumulative_distance_m=0.)
        assert decision.state is MatchState.SEARCH_CLUSTER
    else:
        assert decision.state is MatchState.MISGRASP_OPEN


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5,300,250),(10,600,400)])
def test_longitudinal_orange_repeats_legal_pulse_and_advances_on_fresh_closed_view(
    poll_ms,delay_ms,period_ms,
):
    flow=flow_with_half()
    flow._transport_target_classes=(O,)
    latest=None
    speed=distance=0.
    moves=0
    previous_phase=""
    second_closed_ms=None
    original_deadline=None
    finished=None
    for ms in range(poll_ms,6000,poll_ms):
        distance+=speed*poll_ms/1000
        if ms%10==0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000,count=1000+round(distance*10000)))
        if ms>=delay_ms and (ms-delay_ms)%period_ms==0:
            capture=ms-delay_ms
            latest=(near(ms,(O,),capture_ms=capture)
                    if second_closed_ms is not None and capture>=second_closed_ms+50
                    else half_observation(ms,(),O,capture_ms=capture))
            if capture//period_ms%2:
                latest=replace(latest,targets=latest.targets+
                    near(ms,(G,B),inside=False,enclosed=False,capture_ms=capture).targets)
        decision=flow.step(ms*1_000_000,perception=None,near_observation=latest,
            heading_rad=0.,cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed,right_speed_feedback_m_s=speed)
        if decision.state is MatchState.NEAR_CARGO_ADJUST:
            original_deadline=original_deadline or flow._near_adjust_deadline_ns
            assert flow._near_adjust_deadline_ns==original_deadline
            phase=flow._near_adjust_phase
            if phase=="move" and previous_phase!="move":moves+=1
            if moves>=2 and phase=="close":second_closed_ms=second_closed_ms or ms
            previous_phase=phase
            speed=decision.linear_velocity_m_s
            if speed:assert speed==pytest.approx(.1)
        elif original_deadline is not None:
            assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE,decision.reason
            assert flow._transport_target_classes==(O,)
            assert decision.gripper_posture is GripperPosture.CLOSED
            finished=ms
            break
    assert moves==2 and second_closed_ms is not None and finished is not None
    assert finished*1_000_000<original_deadline


@pytest.mark.parametrize("invalid", ["old", "moving", "telemetry_invalid", "blue", "blocked", "deadline"])
def test_repeated_pinch_keeps_capture_motion_path_and_attempt_limits(invalid):
    flow=flow_with_half()
    flow._transport_target_classes=(O,)
    flow.state=MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase="verify"
    flow._near_adjust_phase_ns=flow._cargo_capture_floor_ns=500_000_000
    flow._near_adjust_deadline_ns=900_000_000
    for ms in (570,580,590):flow.observe_grasp_motion(motion_sample(ms*1_000_000))
    evidence=half_observation(600,(),O,capture_ms=550)
    if invalid=="old":evidence=replace(evidence,captured_timestamp_ns=450_000_000)
    elif invalid=="moving":
        for ms in (590,600):flow.observe_grasp_motion(motion_sample(ms*1_000_000,count=ms*100,gyro=300000))
    elif invalid=="telemetry_invalid":
        flow.observe_grasp_motion(motion_sample(600_000_000,flags=SensorFlags.IMU_VALID))
    elif invalid=="blue":evidence=near(600,(O,B))
    elif invalid=="blocked":flow._near_field_segment_clear=lambda *a:False
    if invalid in {"moving", "telemetry_invalid", "blocked"}:
        for ms in (570, 580):
            decision = flow.step(ms * 1_000_000, perception=None,
                near_observation=half_observation(ms, (), O, capture_ms=ms - 50),
                heading_rad=0., cumulative_distance_m=0.)
            assert flow._near_adjust_phase == "verify" and decision.linear_velocity_m_s == 0
    now=900_000_000 if invalid=="deadline" else 600_000_000
    decision=flow.step(now,perception=None,near_observation=evidence,heading_rad=0.,
        cumulative_distance_m=0.,left_speed_feedback_m_s=0.,right_speed_feedback_m_s=0.)
    assert decision.linear_velocity_m_s==0.
    assert flow._near_adjust_deadline_ns==900_000_000
    if invalid=="blue":assert decision.state is MatchState.MISGRASP_OPEN
    elif invalid=="deadline":assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    elif invalid=="old":assert flow._near_adjust_phase=="verify"
    elif invalid=="blocked":
        flow.observe_grasp_motion(motion_sample(650_000_000))
        decision=flow.step(650_000_000,perception=None,heading_rad=0.,cumulative_distance_m=0.)
        assert decision.state is MatchState.MISGRASP_OPEN and decision.linear_velocity_m_s==0.
    else:assert flow._near_adjust_phase=="stop"


def test_telemetry_failure_during_half_motion_cannot_move_or_complete_close():
    flow = flow_with_half()
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase = "move"
    flow._near_adjust_move_until_ns = 900_000_000
    flow._near_adjust_distance_m = .03
    flow._near_adjust_heading_rad = 0.0
    flow._near_adjust_deadline_ns = 2_000_000_000
    flow.observe_grasp_motion(motion_sample(600_000_000, flags=SensorFlags.IMU_VALID))
    decision = flow.step(600_000_000, perception=None, heading_rad=0.0, cumulative_distance_m=.01,
                         left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
    assert decision.state is MatchState.NEAR_CARGO_ADJUST and flow._near_adjust_phase == "move"
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert decision.gripper_posture is GripperPosture.OPEN


def test_production_half_open_angles_come_from_actual_calibrated_servo_endpoints():
    from rescue_vision.config import load_runtime_config
    from rescue_vision.app.match import MatchSequence
    config = load_runtime_config("configs/runtime.match.yaml")
    flow = MatchSequence.from_app_config(config)
    jaws = config.motion.gripper
    assert flow._near_adjust_half_open_angles_deg == (jaws.transport_left_angle_deg, jaws.transport_right_angle_deg)
    assert abs(jaws.closed_left_angle_deg - flow._near_adjust_half_open_angles_deg[0]) == 17
    assert abs(flow._near_adjust_half_open_angles_deg[1] - jaws.closed_right_angle_deg) == 17


def test_half_adjustment_cannot_close_until_real_motion_has_stopped_after_pulse():
    flow = flow_with_half()
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase = "move"
    flow._near_adjust_move_until_ns = 600_000_000
    flow._near_adjust_distance_m = .03
    flow._near_adjust_heading_rad = 0.0
    flow._near_adjust_deadline_ns = 2_000_000_000
    for ms in range(500, 611, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000, gyro=300000))
    stopped_command = flow.step(610_000_000, perception=None, heading_rad=0.0, cumulative_distance_m=.03,
                               left_speed_feedback_m_s=.1, right_speed_feedback_m_s=.1)
    assert flow._near_adjust_phase == "settle"
    assert stopped_command.gripper_angles_deg == (45.0, 135.0)
    assert stopped_command.gripper_posture is GripperPosture.OPEN
    assert stopped_command.linear_velocity_m_s == 0


@pytest.mark.parametrize("quality", ["partial_shape", "occluded_or_irregular", "unresolved_contact"])
def test_unusable_near_half_outline_does_not_trigger_adjustment_or_false_release(quality):
    evidence = half_observation(600, (G,), O)
    evidence = replace(evidence, targets=(evidence.targets[0],
        replace(evidence.targets[1], closed_overlap_fraction=0.0, quality=(quality,),
                instances_resolved=quality != "unresolved_contact")))
    assert half_clamped_adjustment(evidence, first_delivery=False, capacity=3) is None
    flow = flow_with_half()
    flow._latest_near_observation = evidence
    assert flow._maybe_adjust_half_clamped(600_000_000) is None
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_count = 1
    flow._near_adjust_phase = "verify"
    flow._near_adjust_phase_ns = flow._cargo_capture_floor_ns = 500_000_000
    flow._near_adjust_deadline_ns = 2_000_000_000
    decision = flow.step(600_000_000, perception=None, near_observation=evidence,
                         heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert flow._transport_target_classes == (G,)
    assert decision.gripper_posture is GripperPosture.CLOSED


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_single_legal_orange_in_near_image_advances_and_closes_without_false_half_release(
        poll_ms, delay_ms, period_ms):
    flow = flow_with_half()
    flow._transport_target_classes = (O,)
    latest = None
    speed = distance = 0.0
    opened_ms = closed_ms = started_ms = None
    forward_ms = 0
    for ms in range(poll_ms, 6000, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
                count=1000 + round(distance * 10000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            if closed_ms is not None and capture >= closed_ms + 50:
                latest = half_observation(ms, (O,), K, capture_ms=capture)
                # An irregular outline can still have a geometric half flag;
                # it must not turn the verified single orange into a release.
                latest = replace(latest, targets=(latest.targets[0],
                    replace(latest.targets[1], instances_resolved=False,
                            quality=("occluded_or_irregular",))))
            else:
                latest = half_observation(ms, (), O, capture_ms=capture)
            if capture // period_ms % 2:
                outside = near(ms, (G, B), inside=False, enclosed=False, capture_ms=capture)
                latest = replace(latest, targets=latest.targets + outside.targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0.0, cumulative_distance_m=distance,
                             left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        if decision.state is MatchState.NEAR_CARGO_ADJUST:
            started_ms = started_ms or ms
            assert decision.angular_velocity_rad_s == 0
            if decision.gripper_posture is GripperPosture.OPEN:
                opened_ms = opened_ms or ms
                assert decision.gripper_angles_deg == (45., 135.)
            if opened_ms is not None and decision.gripper_posture is GripperPosture.CLOSED:
                closed_ms = closed_ms or ms
                assert flow._stationary_motion.stationary_since(ms * 1_000_000) is not None
            if decision.linear_velocity_m_s:
                assert decision.linear_velocity_m_s == .1
                assert decision.gripper_posture is GripperPosture.OPEN
                assert ms - opened_ms >= 50
                forward_ms += poll_ms
        elif started_ms is not None:
            assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE, decision.reason
            assert flow._transport_target_classes == (O,)
            assert decision.gripper_posture is GripperPosture.CLOSED
            assert ms - started_ms < 4000
            assert forward_ms == pytest.approx(300, abs=poll_ms)
            assert latest.captured_timestamp_ns >= flow._cargo_capture_floor_ns
            break
        speed = decision.linear_velocity_m_s
    else:
        pytest.fail("Near-camera single orange did not complete the forward regrip")
