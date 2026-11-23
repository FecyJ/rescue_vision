from __future__ import annotations

from collections import deque
from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupResult, GripperWidthPickupState
from rescue_vision.app.match import GripperPosture, MatchSequence, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.mission.state_machine import SafetySignals
from rescue_vision.perception import TargetClass
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot


G = TargetClass.GREEN_SUPPLY
K = TargetClass.BLACK_CORE
O = TargetClass.ORANGE_INJURED


@pytest.fixture
def config():
    config = load_runtime_config("configs/runtime.match.yaml")
    return replace(config, motion=replace(config.motion, max_linear_velocity_m_s=1.2))


def closed_pickup(config, picked, *, trips=0, carried=()):
    flow = MatchSequence.from_app_config(config)
    flow._started = True
    flow._fallback_field_position = FieldPoint(0.0, 0.0)
    flow.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
    flow._safe_zone_phase = "idle"
    flow._near_field_session_id = 1
    flow._transport_count = trips
    flow._transport_target_classes = carried
    flow._greedy_active = bool(carried)
    flow._greedy_started_ns = 900_000_000
    pickup = flow._near_field_pickup
    pickup.state = GripperWidthPickupState.VERIFY_CARGO
    pickup.result = GripperWidthPickupResult(tuple(range(1, len(picked) + 1)),
        tuple(kind.value for kind in picked), 1_000_000_000, pickup.closed_angles)
    for ms in range(900, 1000, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    return flow


def tick(flow, ms, *, distance=0.0, speed=0.0, scene=None, telemetry=True, safety=None):
    now = ms * 1_000_000
    if telemetry and ms % 10 == 0:
        count = round(distance * 100_000)
        flow.observe_grasp_motion(replace(motion_sample(now, count=ms),
            left_encoder_count=count, right_encoder_count=count))
    return flow.step(now, perception=scene, heading_rad=0.0, cumulative_distance_m=distance,
                     left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed, safety=safety)


@pytest.mark.parametrize("poll_ms,delay_ms,frame_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("picked,trips,carried,next_state", [
    ((G,), 0, (), MatchState.TRANSPORT_ALIGN_RED_ZONE),
    ((K,), 1, (), MatchState.TRANSPORT_GREEDY_SCAN),
    ((O,), 1, (), MatchState.TRANSPORT_ALIGN_RED_ZONE),
    ((G, K, G), 1, (), MatchState.TRANSPORT_ALIGN_RED_ZONE),
    ((K,), 1, (G,), MatchState.TRANSPORT_ALIGN_RED_ZONE),
])
def test_completed_grasps_reverse_100_mm_before_handoff(config, poll_ms, delay_ms, frame_ms,
                                                       picked, trips, carried, next_state):
    flow = closed_pickup(config, picked, trips=trips, carried=carried)
    commands = deque()
    speed = distance = target_speed = 0.0
    scene = None
    applied_at = 1000 + frame_ms
    for ms in range(1000, 2200, poll_ms):
        if ms >= applied_at and (ms - applied_at) % frame_ms == 0:
            stamp = (ms - delay_ms) * 1_000_000
            frame = 1 + (ms - applied_at) // frame_ms
            peripheral = (observation(frame, stamp, GroundPoint(550.0, 370.0)),) if frame % 2 else ()
            scene = replace(snapshot(frame, stamp, *peripheral), result_timestamp_ns=ms * 1_000_000, timing=None)
        decision = tick(flow, ms, distance=distance, speed=speed, scene=scene)
        assert decision.gripper_posture is GripperPosture.CLOSED
        if ms == 1000:
            assert decision.state is MatchState.GRASP_RETREAT
            assert decision.linear_velocity_m_s == -config.motion.max_linear_velocity_m_s
        if decision.state is not MatchState.GRASP_RETREAT:
            break
        assert decision.linear_velocity_m_s <= 0.0
        commands.append((ms + 80, decision.linear_velocity_m_s))
        if commands[0][0] <= ms:
            _, target_speed = commands.popleft()
        step_s = poll_ms / 1000
        speed += max(-config.motion.max_linear_acceleration_m_s2 * step_s,
                     min(config.motion.max_linear_deceleration_m_s2 * step_s, target_speed - speed))
        distance += speed * step_s
    assert decision.state is next_state, decision.reason
    assert distance == pytest.approx(-0.10, abs=0.008)
    assert abs(speed) <= config.motion.action_profile.stop_wheel_speed_m_s
    assert flow.carried_target_classes == carried + picked


def test_retreat_keeps_waiting_for_real_stop_and_refuses_stale_motion(config):
    flow = closed_pickup(config, (G,))
    assert tick(flow, 1000).linear_velocity_m_s < 0.0
    braking = tick(flow, 1200, distance=-0.10, speed=-0.15)
    assert braking.state is MatchState.GRASP_RETREAT
    assert braking.linear_velocity_m_s == 0.0
    stale = tick(flow, 1600, distance=-0.10, telemetry=False)
    assert stale.state is MatchState.GRASP_RETREAT
    assert stale.linear_velocity_m_s == 0.0
    assert "critical_motion_feedback_unavailable" in stale.reason
    for ms in range(1610, 1710, 10):
        resumed = tick(flow, ms, distance=-0.10)
        if resumed.state is not MatchState.GRASP_RETREAT:
            break
    assert resumed.state is MatchState.TRANSPORT_ALIGN_RED_ZONE


def test_new_blue_in_reverse_path_stops_retreat_and_resumes_transport(config):
    flow = closed_pickup(config, (G,))
    assert tick(flow, 1000).linear_velocity_m_s < 0.0
    blue = observation(1, 1_000_000_000, GroundPoint(-210.0, 0.0), target_class=TargetClass.BLUE_DANGER)
    scene = snapshot(1, 1_000_000_000, blue)
    blocked = tick(flow, 1010, distance=-0.01, speed=-0.18, scene=scene)
    assert blocked.state is MatchState.GRASP_RETREAT
    assert blocked.linear_velocity_m_s == 0.0
    assert "blocked_target:blue_danger" in blocked.reason
    for ms in range(1020, 1280, 10):
        resumed = tick(flow, ms, distance=-0.02, scene=scene)
        assert resumed.linear_velocity_m_s == 0.0
        if resumed.state is not MatchState.GRASP_RETREAT:
            break
    assert resumed.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    after = tick(flow, ms + 10, distance=-0.02, scene=scene)
    assert after.state is not MatchState.GRASP_RETREAT


def test_retreat_can_move_away_from_blue_in_front(config):
    flow = closed_pickup(config, (G,))
    blue = observation(1, 1_000_000_000, GroundPoint(140.0, 0.0), target_class=TargetClass.BLUE_DANGER)
    decision = tick(flow, 1000, scene=snapshot(1, 1_000_000_000, blue))
    assert decision.state is MatchState.GRASP_RETREAT
    assert decision.linear_velocity_m_s < 0.0


def test_far_close_also_starts_retreat(config):
    flow = closed_pickup(config, (G,))
    flow.state = MatchState.TRANSPORT_CLOSE_GRIPPER
    flow._gripper_phase_started_ns = 0
    decision = tick(flow, 1000)
    assert decision.state is MatchState.GRASP_RETREAT
    assert decision.linear_velocity_m_s == -config.motion.max_linear_velocity_m_s


@pytest.mark.parametrize("moved_forward", [True, False])
def test_only_half_clamp_that_collected_cargo_gets_a_retreat(config, moved_forward):
    flow = closed_pickup(config, (G,), carried=(G,))
    tick(flow, 1000)
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_moved_forward = moved_forward
    decision = flow._finish_near_cargo_adjustment(1_000_000_000, "near_half_adjustment_actual_cargo_verified")
    assert decision.state is (MatchState.GRASP_RETREAT if moved_forward else MatchState.TRANSPORT_ALIGN_RED_ZONE)


def test_retreat_yields_to_emergency_stop(config):
    flow = closed_pickup(config, (G,))
    assert tick(flow, 1000).linear_velocity_m_s < 0.0
    stopped = tick(flow, 1010, safety=SafetySignals(1_010_000_000, external_stop_requested=True))
    assert stopped.state is MatchState.TERMINAL_STOP
    assert stopped.linear_velocity_m_s == 0.0
