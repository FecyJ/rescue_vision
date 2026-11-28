from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import GroundPoint
from test_gripper_width_sequence import motion_sample, start
from test_half_clamped_cargo import half_observation, observe_half_prefix
from test_match import observation, snapshot
from test_match_near_field import _sequence
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


def pending_close(cls=O):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow.near_camera_control = True
    flow._started = True
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select((target(1, cls=cls),)).plan
    start(pickup, plan)
    pickup.state = State.CLOSING
    pickup._close_command_ns = pickup._phase_ns = 400_000_000
    pickup._near_processing_ns = 600_000_000
    pickup._near_interval_ns = 400_000_000
    flow._near_gripper_closed_floor_ns = 500_000_000
    return flow


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('cls,half', [(O, True), (O, False), (G, True), (K, True), (G, False)])
def test_transport_starts_before_slow_post_close_frame_and_reconciles_in_motion(poll_ms, delay_ms, period_ms, cls, half):
    flow = pending_close(cls)
    flow._heading_requires_visual_correction = True
    latest = None
    moved = False
    third_frame_ms = ((500 + period_ms - 1) // period_ms + 2) * period_ms + delay_ms
    for ms in range(450, third_frame_ms + poll_ms, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            capture = ms-delay_ms
            latest = (half_observation(ms, (), cls, capture_ms=capture) if half
                      else near(ms, (cls,), capture_ms=capture))
            if capture // period_ms % 2:
                outside = near(ms, (B,), inside=False, enclosed=False, capture_ms=capture)
                latest = replace(latest, targets=latest.targets+outside.targets)
        d = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                      heading_rad=0., cumulative_distance_m=0.,
                      left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        post_close = latest is not None and latest.captured_timestamp_ns >= 500_000_000
        if not post_close:
            assert d.state in {MatchState.TRANSPORT_RELEASE, MatchState.TRANSPORT_FORWARD,
                               MatchState.TRANSPORT_GREEDY_SCAN}
            assert flow._transport_target_classes == (cls,)
            assert not flow.near_field_result.capture_confirmed
            moved |= bool(d.linear_velocity_m_s or d.angular_velocity_rad_s)
            assert flow._near_field_pickup._near_wait_deadline_ns == 1_900_000_000
        else:
            assert moved, 'Slow perception must not hold the close/transport handoff'
            if half and cls is O:
                if ms < third_frame_ms:
                    assert d.state is not MatchState.NEAR_CARGO_ADJUST
                    continue
                assert d.state is MatchState.NEAR_CARGO_ADJUST
            elif half:
                assert d.state in {MatchState.TRANSPORT_RELEASE, MatchState.TRANSPORT_FORWARD,
                                   MatchState.TRANSPORT_GREEDY_SCAN}
                assert flow._near_adjust_forward_confirmation.frames == 0
                if ms < third_frame_ms:
                    continue
            else:
                assert flow.near_field_result.capture_confirmed
                assert flow._transport_target_classes == (cls,)
                assert ms <= 500 + delay_ms + period_ms + poll_ms
            break
    else:
        pytest.fail('Post-close cargo did not reconcile during transport')


@pytest.mark.parametrize('poll_ms', [5, 10])
def test_post_close_missing_or_old_frames_keep_frozen_cargo_and_move_immediately(poll_ms):
    flow = pending_close()
    moved_at = None
    for ms in range(450, 2200, poll_ms):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
        old = None if ms <= 500 else near(510, (O,), capture_ms=450)
        d = flow.step(ms*1_000_000, perception=None, near_observation=old,
                      heading_rad=0., cumulative_distance_m=0.,
                      left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert d.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD}
        assert flow._transport_target_classes == (O,)
        assert not flow.near_field_result.capture_confirmed
        assert flow._action_settle_phase is None
        if d.angular_velocity_rad_s or d.linear_velocity_m_s:
            moved_at = moved_at or ms
    assert moved_at is not None and moved_at <= 450 + poll_ms


@pytest.mark.parametrize('state', [State.SEARCH, State.ALIGNING, State.VERIFYING])
def test_closed_gripper_half_or_illegal_cargo_interrupts_near_planning_without_new_main_frame(state):
    for half in (True, False):
        flow = pending_close()
        flow._near_field_pickup.state = state
        flow._near_field_pickup.active_plan = None
        evidence = half_observation(900, (), O, capture_ms=550) if half else near(900, (O, O), capture_ms=550)
        for ms in (850, 860, 870):
            flow.observe_grasp_motion(motion_sample(ms*1_000_000))
        if half:
            observe_half_prefix(flow, evidence)
        d = flow.step(900_000_000, perception=None, near_observation=evidence,
                      heading_rad=0., cumulative_distance_m=0.)
        assert d.state is (MatchState.NEAR_CARGO_ADJUST if half else MatchState.MISGRASP_OPEN)


def test_main_second_orange_does_not_reverse_legal_half_regrip_before_pulse():
    flow = pending_close()
    flow._near_field_pickup.state = State.ALIGNING
    flow._near_field_pickup.active_plan = None
    evidence = half_observation(900, (), O, capture_ms=550)
    observe_half_prefix(flow, evidence)
    for ms in range(800, 951, 10):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
        if ms == 900:
            d = flow.step(ms*1_000_000, perception=None, near_observation=evidence,
                          heading_rad=0., cumulative_distance_m=0.)
            assert d.state is MatchState.NEAR_CARGO_ADJUST
            assert flow._near_adjust_distance_m == .03
    scene = snapshot(1, 950_000_000,
        observation(1, 950_000_000, GroundPoint(155, 0), target_class=O),
        observation(1, 950_000_000, GroundPoint(225, 10), target_class=O))
    d = flow.step(950_000_000, perception=scene, near_observation=evidence,
                  heading_rad=0., cumulative_distance_m=0.)
    assert d.linear_velocity_m_s == .1 and d.angular_velocity_rad_s == 0
    assert flow._near_adjust_distance_m == .03
    assert d.gripper_angles_deg == (45., 135.)


def test_main_second_orange_during_forward_pulse_keeps_original_motion_and_deadline():
    flow = pending_close()
    flow._near_field_pickup.state = State.ALIGNING
    flow._near_field_pickup.active_plan = None
    evidence = half_observation(900, (), O, capture_ms=550)
    observe_half_prefix(flow, evidence)
    for ms in range(800, 961, 10):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
        if ms >= 900:
            d = flow.step(ms*1_000_000, perception=None, near_observation=evidence,
                          heading_rad=0., cumulative_distance_m=0.)
    assert d.state is MatchState.NEAR_CARGO_ADJUST and d.linear_velocity_m_s == .1
    pulse_deadline = flow._near_adjust_move_until_ns
    scene = snapshot(1, 970_000_000,
        observation(1, 970_000_000, GroundPoint(155, 0), target_class=O),
        observation(1, 970_000_000, GroundPoint(225, 10), target_class=O))
    flow.observe_grasp_motion(motion_sample(970_000_000, count=10))
    d = flow.step(970_000_000, perception=scene, near_observation=evidence,
                  heading_rad=0., cumulative_distance_m=.001)
    assert d.state is MatchState.NEAR_CARGO_ADJUST
    assert d.linear_velocity_m_s == .1 and d.angular_velocity_rad_s == 0
    assert flow._near_adjust_distance_m == .03 and flow._near_adjust_move_until_ns == pulse_deadline


def test_late_closed_frame_cancels_first_forward_command_after_half_open():
    flow = pending_close()
    flow._near_field_pickup.state = State.ALIGNING
    flow._near_field_pickup.active_plan = None
    evidence = half_observation(900, (), O, capture_ms=550)
    observe_half_prefix(flow, evidence)
    for ms in range(800, 901, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    decision = flow.step(900_000_000, perception=None, near_observation=evidence,
                         heading_rad=0., cumulative_distance_m=0.)
    assert flow._near_adjust_phase == "open"
    assert decision.gripper_angles_deg == (45., 135.)

    flow.observe_grasp_motion(motion_sample(930_000_000))
    decision = flow.step(930_000_000, perception=None,
                         near_observation=near(930, (O,), capture_ms=750),
                         heading_rad=0., cumulative_distance_m=0.)
    assert flow._near_adjust_phase == "close"
    assert decision.linear_velocity_m_s == 0
    assert decision.gripper_angles_deg is None
    assert "new_closed_frame_lacks_confirmed_half" in decision.reason


def test_first_post_close_illegal_load_interrupts_active_transport():
    flow = pending_close()
    flow._heading_requires_visual_correction = True
    for ms in range(450, 801, 10):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
        d = flow.step(ms*1_000_000, perception=None,
                      near_observation=near(800, (O, O), capture_ms=550) if ms == 800 else None,
                      heading_rad=0., cumulative_distance_m=0.)
        if ms < 800:
            assert d.state is MatchState.TRANSPORT_RELEASE
    assert d.state is MatchState.MISGRASP_OPEN and 'injured_mixed_or_multiple' in d.reason


@pytest.mark.parametrize('half', [False, True])
def test_post_close_frame_available_on_mechanical_transition_is_checked_before_handoff(half):
    flow = pending_close()
    for ms in (450, 460, 470, 480, 490):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
    flow.observe_grasp_motion(motion_sample(500_000_000))
    evidence = half_observation(500, (), O) if half else near(500, (O, O))
    d = flow.step(500_000_000, perception=None, near_observation=evidence,
                  heading_rad=0., cumulative_distance_m=0.)
    if half:
        assert d.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
        assert flow._near_adjust_forward_confirmation.frames == 1
    else:
        assert d.state is MatchState.MISGRASP_OPEN


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_new_closed_near_half_load_changes_direction_during_braking_without_main_frame(
        poll_ms, delay_ms, period_ms):
    flow = pending_close()
    flow._near_field_pickup.state = State.ALIGNING
    flow._near_field_pickup.active_plan = None
    initial = half_observation(900, (), O, capture_ms=550)
    observe_half_prefix(flow, initial)
    latest = initial
    stationary_ms = 900 + delay_ms + period_ms + 200
    for ms in range(800, stationary_ms + 301, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
                gyro=300000 if ms < stationary_ms else 0))
        if ms == 900 + delay_ms:
            latest = half_observation(ms, (O,), O, capture_ms=900)
        elif ms >= 900 + delay_ms + period_ms and (ms-900-delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            latest = half_observation(ms, (O,), O, capture_ms=capture)
            # External targets flicker; they do not enter the load.
            if capture // period_ms % 2:
                outside = near(ms, (G, B), inside=False, enclosed=False, capture_ms=capture)
                latest = replace(latest, targets=latest.targets + outside.targets)
        if ms < 900:
            continue
        d = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                      heading_rad=0., cumulative_distance_m=0.)
        assert d.state is MatchState.NEAR_CARGO_ADJUST, d.reason
        if d.linear_velocity_m_s:
            assert d.linear_velocity_m_s == -.1
            assert d.gripper_angles_deg == (45., 135.)
            assert flow._near_adjust_observation.captured_timestamp_ns >= 900_000_000
            break
    else:
        pytest.fail("New closed near evidence did not switch the actual regrip pulse")


@pytest.mark.parametrize("phase", ["open", "move"])
@pytest.mark.parametrize("capture_ms,expected", [(800, "illegal"), (450, "ignored"), (910, "ignored")])
def test_delayed_closed_near_frame_is_consumed_but_open_motion_geometry_is_ignored(phase, capture_ms, expected):
    flow = pending_close()
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase = phase
    flow._near_adjust_phase_ns = 900_000_000  # Half-open command.
    flow._near_adjust_observation = half_observation(900, (), O, capture_ms=550)
    flow._near_adjust_distance_m = .03
    flow._near_adjust_heading_rad = 0.
    flow._near_adjust_move_until_ns = 1_100_000_000
    flow._near_adjust_deadline_ns = 3_000_000_000
    for ms in range(800, 961, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    evidence = half_observation(960, (O,), O, capture_ms=capture_ms)
    d = flow.step(960_000_000, perception=None, near_observation=evidence,
                  heading_rad=0., cumulative_distance_m=0.)
    if expected == "illegal" and phase == "move":
        assert d.state is MatchState.MISGRASP_OPEN and d.soft_brake
        assert d.linear_velocity_m_s == 0
        assert "new_illegal_near_load" in d.reason
    else:
        assert d.state is MatchState.NEAR_CARGO_ADJUST
        assert d.linear_velocity_m_s == (-.1 if expected == "illegal" else .1)
        assert d.gripper_angles_deg == (45., 135.)
    assert flow._near_adjust_deadline_ns == 3_000_000_000


def test_explicit_illegal_closed_near_cargo_interrupts_braking_before_half_open():
    flow = pending_close()
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase = "stop"
    flow._near_adjust_observation = half_observation(900, (), O, capture_ms=550)
    flow._near_adjust_distance_m = .03
    flow._near_adjust_deadline_ns = 3_000_000_000
    flow.observe_grasp_motion(motion_sample(1_000_000_000, gyro=300000))
    d = flow.step(1_000_000_000, perception=None, near_observation=near(1000, (O, B), capture_ms=700),
                  heading_rad=0., cumulative_distance_m=0.)
    assert d.state is MatchState.MISGRASP_OPEN
    assert "blue_danger" in d.reason and d.linear_velocity_m_s == 0
    assert d.gripper_angles_deg == (45.0, 135.0)
    assert flow._misgrasp_recheck_phase == "stop"


@pytest.mark.parametrize("kind", ["empty", "outside", "unusable", "stale"])
def test_new_non_supporting_frame_cancels_but_an_old_frame_does_not(kind):
    flow = pending_close()
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase = "stop"
    flow._near_adjust_interrupted_state = MatchState.TRANSPORT_RELEASE
    flow._transport_target_classes = (O,)
    initial = half_observation(900, (), O, capture_ms=550)
    flow._near_adjust_observation = initial
    flow._near_adjust_distance_m = .03
    flow._near_adjust_deadline_ns = 3_000_000_000
    if kind == "empty":
        latest = near(1000, (), capture_ms=700)
    elif kind == "outside":
        latest = near(1000, (O, B), inside=False, enclosed=False, capture_ms=700)
    else:
        latest = half_observation(1000, (), O, capture_ms=450 if kind == "stale" else 700)
        if kind == "unusable":
            latest = replace(latest, targets=(replace(latest.targets[0],
                instances_resolved=False, quality=("unresolved_contact",)),))
    for ms in range(800, 1061, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms >= 1000:
            d = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                          heading_rad=0., cumulative_distance_m=0.)
    if kind == "stale":
        assert d.state is MatchState.NEAR_CARGO_ADJUST
        assert d.linear_velocity_m_s == .1
    else:
        assert d.state is not MatchState.NEAR_CARGO_ADJUST
        assert d.gripper_angles_deg != (45., 135.)
    assert flow._near_adjust_observation is initial
    assert flow._near_adjust_deadline_ns == 3_000_000_000
