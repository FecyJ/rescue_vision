"""Safety-zone travel, cargo recovery and delivery phase boundaries."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.app.d3_delivery import D3DeliverySession
from rescue_vision.app.match import GripperPosture, MatchSequence, MatchState
from rescue_vision.app.gate_clearance import make_clearance_session
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.localization import FieldPose2D, SafeZoneCornerLocalizer, SafeZoneCornerLocalizerConfig
from rescue_vision.mission import SafetySignals
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import UndistortedBoundingBox
from test_gripper_width_sequence import motion_sample
from test_half_clamped_cargo import half_observation, observe_half_prefix
from test_match import make_static_map, safe_zone_snapshot_for_pose
from test_near_gripper_control import G, K, O, B, near


def delivery_sequence(*, checks_enabled: bool = True) -> MatchSequence:
    seq = MatchSequence.from_app_config(load_runtime_config('configs/runtime.match.yaml'))
    seq.config = replace(seq.config, grasp_load_violation_checks_enabled=checks_enabled)
    seq._started = True
    seq._transport_count = 1
    seq._transport_target_classes = (G,)
    seq._cargo_capture_floor_ns = 0
    seq._fallback_field_position = FieldPoint(-130, 815)
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = 'stopping_before_d2_opening'
    return seq


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
@pytest.mark.parametrize('colors', [(G,K), (G,O), (G,B), (G,G,G,K)])
def test_delayed_conflicting_cargo_does_not_interrupt_delivery_or_exit(poll_ms, delay_ms, period_ms, colors):
    seq = delivery_sequence()
    seq.config = replace(seq.config, safe_zone_d2_to_final_keep_closed=False)
    seq._transport_count = 0  # Reproduce 14:08 first-green delivery.
    distance = speed = angular = 0.0
    heading = math.pi / 2
    latest = None
    forward_ms = reverse_ms = None
    for ms in range(0, 8001, poll_ms):
        now = ms * 1_000_000
        distance += speed * poll_ms / 1000
        heading += angular * poll_ms / 1000
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now,
                count=30_000 + round(distance * 10000), gyro=round(angular * 1e6)))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            capture = ms-delay_ms
            # Conflicting closed cargo, empty frames and half-clamp flicker
            # cannot interrupt committed delivery even on the first trip.
            variant = (capture // period_ms) % 5
            latest = (half_observation(ms, colors, K, capture_ms=capture) if variant == 1
                      else near(ms, () if variant == 4 else colors, capture_ms=capture))
            outside = near(ms, (B,O), inside=False, enclosed=False, capture_ms=capture)
            latest = replace(latest, targets=latest.targets + outside.targets)
        decision = seq.step(now, perception=None, near_observation=latest,
            heading_rad=heading, cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.MISGRASP_BACKUP,
                                      MatchState.NEAR_CARGO_ADJUST}
        if decision.state is MatchState.TRANSPORT_FORWARD:
            start_ns = seq._safe_zone_final_forward_until_ns - round(
                seq.config.safe_zone_d2_to_final_duration_s * 1e9)
            open_ns = start_ns + round(seq.config.safe_zone_d2_to_final_open_delay_s * 1e9)
            assert decision.gripper_posture is (
                GripperPosture.OPEN if now >= open_ns else GripperPosture.TRANSPORT)
        speed, angular = decision.linear_velocity_m_s, decision.angular_velocity_rad_s
        if speed > 0:
            forward_ms = forward_ms or ms
        if speed < 0:
            reverse_ms = reverse_ms or ms
            assert decision.state is MatchState.RETURN_BACKUP
            assert decision.gripper_posture is GripperPosture.PARALLEL
        if decision.state is MatchState.SEARCH_CLUSTER:
            assert forward_ms is not None and reverse_ms is not None
            assert seq._transport_count == 1
            assert seq.carried_target_count == 0
            assert seq._near_cargo_checks_enabled() == (seq.near_detection_gate.snapshot()[0] is not None)
            return
        if decision.state is MatchState.RETURN_BACKUP:
            assert seq.carried_target_count == 0
            assert seq._delivered_supply_counts[G] == 1
        else:
            assert seq._transport_target_classes == (G,)
        if latest is not None:
            phase = 'disabled_by_speed' if seq.near_detection_gate.snapshot()[0] is None else 'disabled_after_d2'
            assert f'check_phase={phase}' in seq.near_cargo_diagnostic(now)
    pytest.fail(f'Delivery did not finish: {decision.reason}; {seq.safe_zone_diagnostic(None)}')


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('destination', ['d1', 'd2', 'd3'])
@pytest.mark.parametrize('carried', [(G,), (G, G, K)])
def test_approach_stays_closed_with_delayed_extra_black_and_half_clamp(
        poll_ms, delay_ms, period_ms, destination, carried):
    seq = delivery_sequence()
    seq.config = replace(seq.config, green_max_age_ms=1200, suspend_near_cargo_recovery_en_route=True)
    seq._transport_count = int(carried != (G,))
    seq._transport_target_classes = carried
    seq._supply_cargo_peak.retain(carried)
    seq._greedy_scan_attempted = True
    if destination == 'd3':
        seq._d3_delivery = D3DeliverySession(FieldPoint(-130, 1000), 0.0, 0)
    line = 'd1' if destination == 'd1' else 'd2'
    target = seq._safe_zone_d1_target() if line == 'd1' else seq._safe_zone_d2_target()
    seq._fallback_field_position = FieldPoint(target.x, target.y - 600)
    seq._safe_zone_phase = f'align_{line}_line'
    seq.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    latest = None
    moved_with_evidence = False
    saw_majority = False
    for ms in range(0, delay_ms + 7 * period_ms, poll_ms):
        now = ms * 1_000_000
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            index = capture // period_ms
            if index == 0:
                latest = half_observation(ms, carried, O, capture_ms=capture)
            elif index == 1:
                latest = near(ms, carried + (B,), capture_ms=capture)
            else:
                colors = carried if index == 4 else carried + (K,)
                latest = near(ms, colors, capture_ms=capture)
                if index % 2:
                    outside = near(ms, (B, O), capture_ms=capture, inside=False, enclosed=False)
                    latest = replace(latest, targets=latest.targets + outside.targets)
        decision = seq.step(now, perception=None, near_observation=latest,
                            heading_rad=math.pi/2, cumulative_distance_m=0.0,
                            left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
        assert decision.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD}, decision.reason
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert seq._transport_target_classes == carried
        assert seq._latest_near_observation is latest
        assert 'check_phase=recovery_disabled_en_route' in seq.near_cargo_diagnostic(now)
        moved_with_evidence |= latest is not None and decision.linear_velocity_m_s > 0
        saw_majority |= seq._excess_black_confirmation.votes >= seq._excess_black_confirmation.REQUIRED_VOTES
    assert moved_with_evidence and saw_majority


@pytest.mark.parametrize('destination', ['d1', 'd2', 'd3'])
@pytest.mark.parametrize('suspend_recovery', [False, True])
def test_delivery_alignment_recovery_follows_switch(destination, suspend_recovery):
    seq = delivery_sequence()
    seq.config = replace(seq.config, suspend_near_cargo_recovery_en_route=suspend_recovery)
    if destination == 'd3':
        seq._d3_delivery = D3DeliverySession(FieldPoint(-130, 1000), 0.0, 0)
    line = 'd1' if destination == 'd1' else 'd2'
    seq.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    seq._safe_zone_phase = f'align_{line}_line'
    target = seq._safe_zone_d1_target() if line == 'd1' else seq._safe_zone_d2_target()
    seq._fallback_field_position = FieldPoint(target.x, target.y - 600)
    obs = near(500, (G, B), capture_ms=200)
    seq.observe_grasp_motion(motion_sample(500_000_000))
    decision = seq.step(500_000_000, perception=None, near_observation=obs,
                        heading_rad=0.0, cumulative_distance_m=0.0,
                        left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
    assert seq._latest_near_observation is obs
    if suspend_recovery:
        assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
        assert decision.gripper_posture is GripperPosture.CLOSED
    else:
        assert decision.state is MatchState.MISGRASP_OPEN
        assert 'near_cargo_blue_danger' in decision.reason


def test_delivery_approach_allows_confirmed_half_clamp_with_suspension_off():
    seq = delivery_sequence()
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = 'forward_d2_line'
    obs = half_observation(900, capture_ms=600)
    observe_half_prefix(seq, obs)
    decision = seq.step(900_000_000, perception=None, near_observation=obs,
                        heading_rad=math.pi/2, cumulative_distance_m=0.0,
                        left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
    assert decision.state is MatchState.NEAR_CARGO_ADJUST


@pytest.mark.parametrize('suspend_recovery', [False, True])
def test_d1_arrival_checks_delayed_approach_frame_only_if_suspension_was_off(suspend_recovery):
    seq = delivery_sequence()
    seq.config = replace(seq.config, green_max_age_ms=1200,
                         suspend_near_cargo_recovery_en_route=suspend_recovery)
    seq._fallback_field_position = seq._safe_zone_d1_target()
    seq._safe_zone_phase = 'forward_d1_line'
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._transport_forward_base_distance_m = seq._transport_forward_distance_m = 0.0
    seq._d1_line_heading_rad = math.pi/2
    arrival_ms = None
    for ms in range(0, 501, 5):
        now = ms * 1_000_000
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now))
        decision = seq.step(now, perception=None, heading_rad=math.pi/2, cumulative_distance_m=0.0,
                            left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
        if seq._safe_zone_phase == 'stopping_before_calibration':
            arrival_ms = ms
            assert decision.state is MatchState.TRANSPORT_RELEASE
            break
    assert arrival_ms is not None and arrival_ms > 0
    captures = [(arrival_ms - 5, MatchState.MISGRASP_OPEN)]
    if suspend_recovery:
        captures = [(arrival_ms - 5, MatchState.TRANSPORT_RELEASE),
                    (arrival_ms + 5, MatchState.MISGRASP_OPEN)]
    for capture_ms, expected in captures:
        publish_ms = capture_ms + 300
        obs = near(publish_ms, (G, B), capture_ms=capture_ms)
        decision = seq.step(publish_ms * 1_000_000, perception=None, near_observation=obs,
                            heading_rad=math.pi/2, cumulative_distance_m=0.0,
                            left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
        assert seq._latest_near_observation is obs
        assert decision.state is expected
    assert 'near_cargo_blue_danger' in decision.reason


@pytest.mark.parametrize('flag', ['external_stop_requested', 'safety_accident', 'lost_control'])
@pytest.mark.parametrize('phase', ['align_d1_line', 'forward_d2_line', 'stopping_before_calibration',
                                   'stopping_before_d2_opening'])
def test_direct_safety_still_stops_during_delivery(flag, phase):
    seq = delivery_sequence()
    seq._safe_zone_phase = phase
    if phase == 'align_d1_line':
        seq.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    elif phase == 'forward_d2_line':
        seq.state = MatchState.TRANSPORT_FORWARD
    now = 500_000_000
    decision = seq.step(now, perception=None, near_observation=near(500, (G,O)),
        heading_rad=math.pi/2, cumulative_distance_m=0,
        safety=replace(SafetySignals.nominal(now), **{flag: True}))
    assert decision.state is MatchState.TERMINAL_STOP
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0


@pytest.mark.parametrize('invalid', ['moving', 'invalid_telemetry', 'telemetry_gap'])
@pytest.mark.parametrize('phase', ['stopping_before_calibration', 'stopping_before_d2_opening'])
def test_after_d1_still_requires_real_stop_and_valid_control_state(invalid, phase):
    seq = delivery_sequence()
    seq._safe_zone_phase = phase
    for ms in range(0, 301, 10):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000,
            gyro=300000 if invalid == 'moving' else 0,
            flags=SensorFlags(0) if invalid == 'invalid_telemetry' else None))
    now_ms = 700 if invalid == 'telemetry_gap' else 300
    decision = seq.step(now_ms * 1_000_000, perception=None,
        near_observation=near(now_ms, (G,)), heading_rad=math.pi/2,
        cumulative_distance_m=0)
    assert decision.state is MatchState.TRANSPORT_RELEASE
    assert seq._safe_zone_phase == phase
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert decision.gripper_posture is GripperPosture.CLOSED


def test_before_d1_old_capture_cannot_trigger_recovery():
    seq = delivery_sequence()
    seq._safe_zone_phase = 'forward_d1_line'
    seq._cargo_capture_floor_ns = 500_000_000
    seq._latest_near_observation = near(800, (G,O), capture_ms=400)
    assert seq._near_cargo_conflict(800_000_000) is None


@pytest.mark.parametrize('checks_enabled', [True, False])
def test_new_grasp_restores_half_clamp_and_respects_mixed_cargo_switch(checks_enabled):
    seq = delivery_sequence(checks_enabled=checks_enabled)
    seq.state = MatchState.RETURN_BACKUP
    seq._safe_zone_phase = 'idle'
    seq._latest_near_observation = half_observation(500)
    assert seq._maybe_adjust_half_clamped(500_000_000) is None
    seq._finish_safe_zone_exit(500_000_000)
    seq._decision(600_000_000, 0, 0, 'new_close', posture=GripperPosture.CLOSED)
    seq._latest_near_observation = near(800, (G,O))
    assert seq._near_cargo_conflict(800_000_000) == (
        'near_cargo_injured_mixed_or_multiple' if checks_enabled else None)
    evidence = half_observation(800)
    observe_half_prefix(seq, evidence)
    seq._latest_near_observation = evidence
    assert seq._maybe_adjust_half_clamped(800_000_000).state is MatchState.NEAR_CARGO_ADJUST


PRE_D2_PHASES = [
    'aligning_to_safe_zone_nominal', 'observing_nominal_safe_zone',
    'searching_any_safe_zone', 'stopping_at_search_zone',
    'waiting_for_safe_zone_search_path',
    'stopping_before_calibration', 'searching_safe_zone_keypoints',
    'stopping_after_bbox_keypoints', 'collecting_safe_zone_keys_closed',
    'reobserving_safe_zone_keypoints', 'scanning_safe_zone_keypoints',
    'reversing_for_safe_zone_keypoints', 'calibration_unavailable',
    'turning_for_safe_zone_calibration', 'stopping_before_calibration_reposition',
    'repositioning_for_calibration', 'aligning_after_calibration_failure',
    'retreating_after_calibration_failure', 'calibration_evidence_required',
    'stopping_for_destination_identity',
]


@pytest.mark.parametrize('phase', [
    'stopping_before_d2_opening', 'opening_at_d2', 'align_y_at_d2',
    'stopping_after_d2_heading', 'closing_before_final_forward', 'opening_before_final_forward',
    'forward_final_closed', 'forward_final_open', 'stopping_before_exit_opening',
    'opening_after_transport',
])
@pytest.mark.parametrize('colors', [(G,O), (G,B), (G,G,G,K), (O,O)])
def test_after_d2_pauses_violation_without_updating_cargo(phase, colors):
    seq = delivery_sequence()
    seq._safe_zone_phase = phase
    seq._latest_near_observation = near(500, colors)
    assert seq._near_cargo_conflict(500_000_000) is None
    assert seq._transport_target_classes == (G,)
    assert not seq._near_cargo_route_changed
    assert 'check_phase=disabled_after_d2' in seq.near_cargo_diagnostic(500_000_000)
    seq._latest_near_observation = half_observation(600)
    assert seq._maybe_adjust_half_clamped(600_000_000) is None
    seq._latest_near_observation = near(700, ())
    assert seq._maybe_restart_empty_grasp(700_000_000) is None


@pytest.mark.parametrize('state', [MatchState.GATE_CLEARANCE, MatchState.TWIST])
def test_d1_maneuvers_check_cargo_even_when_route_phase_is_idle(state):
    seq = delivery_sequence()
    seq.state = state
    seq._safe_zone_phase = 'idle'
    seq._gate_clearance = make_clearance_session(seq.config.gate_clearance,
        seq.estimated_field_position, seq._team_color, 0)
    decision = seq.step(500_000_000, perception=None, near_observation=near(500, (G,B)),
        heading_rad=math.pi/2, cumulative_distance_m=0)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert 'near_cargo_blue_danger' in decision.reason


@pytest.mark.parametrize("phase", ["observing_d1_safe_zone", "turning_for_safe_zone_calibration"])
def test_d1_view_recovery_handles_blue_in_the_claw_before_driving(phase):
    seq = delivery_sequence()
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = phase
    decision = seq.step(500_000_000, perception=None, near_observation=near(500, (G, B)),
        heading_rad=math.pi/2, cumulative_distance_m=0)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert "near_cargo_blue_danger" in decision.reason


def test_returning_to_center_still_handles_a_blue_block_in_the_claw():
    seq = delivery_sequence()
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = "repositioning_to_retry_transport"
    seq._safe_zone_calibration_reposition_target = FieldPoint(0.0, 0.0)
    decision = seq.step(500_000_000, perception=None, near_observation=near(500, (G, B)),
        heading_rad=math.pi/2, cumulative_distance_m=0)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert "near_cargo_blue_danger" in decision.reason


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
def test_delayed_legal_cargo_at_d1_allows_calibration_and_d2_motion(poll_ms, delay_ms, period_ms):
    seq = delivery_sequence()
    seq._breakup_static_map = make_static_map()
    seq._safe_zone_corner_localizer = SafeZoneCornerLocalizer(seq._breakup_static_map,
        SafeZoneCornerLocalizerConfig(max_observation_age_ms=1200))
    seq._fallback_field_position = seq._safe_zone_d1_target()
    seq._start_safe_zone_transport(0, transport_opened=False,
        posture=GripperPosture.CLOSED, reason='arrived_at_d1')
    assert seq._safe_zone_phase == 'stopping_before_calibration'
    distance = speed = angular = 0.0
    heading = math.pi / 2
    pending = []
    latest_main = latest_near = None
    for ms in range(0, 6001, poll_ms):
        now = ms * 1_000_000
        distance += speed * poll_ms / 1000
        heading += angular * poll_ms / 1000
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now,
                count=10000 + round(distance * 10000), gyro=round(angular * 1e6)))
        if ms % period_ms == 0:
            frame = ms // period_ms
            main = safe_zone_snapshot_for_pose(frame, now,
                FieldPose2D(seq.estimated_field_position, heading))
            zone = replace(main.field_features.safe_zones[0],
                box=UndistortedBoundingBox(20, 20, 80, 80))
            ready_ms = ms + delay_ms
            # Outside targets flicker while legal cargo and the independent
            # safe-zone pose become available at perception rate.
            cargo = near(ready_ms, (G,), capture_ms=ms)
            outside = near(ready_ms, (B,O), inside=False, enclosed=False, capture_ms=ms)
            cargo = replace(cargo, targets=cargo.targets + outside.targets)
            pending.append((ready_ms, replace(main, result_timestamp_ns=ready_ms*1_000_000,
                timing=None, field_features=replace(main.field_features,
                    result_timestamp_ns=ready_ms*1_000_000, safe_zones=(zone,))), cargo))
        while pending and pending[0][0] <= ms:
            _, latest_main, latest_near = pending.pop(0)
        decision = seq.step(now, perception=latest_main, near_observation=latest_near,
            heading_rad=heading, cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.NEAR_CARGO_ADJUST}
        assert seq._transport_target_classes == (G,)
        if latest_near is not None:
            assert 'check_phase=post_close' in seq.near_cargo_diagnostic(now)
        speed, angular = decision.linear_velocity_m_s, decision.angular_velocity_rad_s
        if seq._safe_zone_phase == 'forward_d2_line' and speed > 0:
            assert seq._safe_zone_calibration_pose is not None
            assert ms < 4000
            return
    pytest.fail(f'D1 did not advance: {decision.reason}; {seq.safe_zone_diagnostic(None)}')


@pytest.mark.parametrize('phase', PRE_D2_PHASES)
@pytest.mark.parametrize('colors,reason', [
    ((G,O), 'near_cargo_injured_mixed_or_multiple'),
    ((G,B), 'near_cargo_blue_danger'),
    ((G,G,G,K), 'near_cargo_capacity_exceeded:4>3'),
    ((O,O), 'near_cargo_injured_mixed_or_multiple'),
])
def test_before_d2_calibration_and_transport_reject_illegal_cargo(phase, colors, reason):
    seq = delivery_sequence()
    seq._safe_zone_phase = phase
    seq._latest_near_observation = near(500, colors)
    seq._latest_speed_feedback = (0.0, 0.0)
    assert seq._near_cargo_checks_enabled()
    assert seq._near_cargo_conflict(500_000_000) == reason
    assert seq._transport_target_classes == (G,)
    assert 'check_phase=post_close' in seq.near_cargo_diagnostic(500_000_000)


@pytest.mark.parametrize('phase', PRE_D2_PHASES)
def test_before_d2_also_updates_cargo_and_handles_half_clamp_and_empty(phase):
    seq = delivery_sequence()
    seq._safe_zone_phase = phase
    seq._latest_near_observation = near(500, (G,G))
    assert seq._near_cargo_conflict(500_000_000) is None
    assert seq._transport_target_classes == (G,G)
    seq._latest_near_observation = half_observation(600, half=O)
    assert seq._maybe_adjust_half_clamped(600_000_000).state is MatchState.NEAR_CARGO_ADJUST

    seq = delivery_sequence()
    seq._safe_zone_phase = phase
    for ms in (500, 750):
        seq._latest_near_observation = near(ms, ())
        assert seq._maybe_restart_empty_grasp(ms * 1_000_000) is None
        # Repeated polling of the same frame must not increase confirmation.
        assert seq._maybe_restart_empty_grasp((ms + 5) * 1_000_000) is None
    seq._latest_near_observation = near(1000, ())
    decision = seq._maybe_restart_empty_grasp(1_000_000_000)
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.angular_velocity_rad_s != 0
    assert seq.carried_target_count == 0
