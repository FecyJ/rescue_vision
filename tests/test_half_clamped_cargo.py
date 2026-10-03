from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import half_clamped_adjustment
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception.near_camera import NearCameraDetector
from test_gripper_width_sequence import motion_sample
from test_match_near_field import _sequence
from test_near_gripper_control import B, G, K, O, near


def half_observation(now_ms, cargo=(G,), half=K, *, capture_ms=None):
    observation = near(now_ms, cargo, capture_ms=capture_ms)
    extra = near(now_ms, (half,), inside=False, enclosed=False, capture_ms=capture_ms).targets[0]
    return replace(observation, targets=observation.targets + (
        replace(extra, half_clamped=True, closed_overlap_fraction=.5),))


@pytest.mark.parametrize("cargo,half,first,distance", [
    ((G,), K, False, .01), ((G, G), K, False, .01), ((G, G, K), G, False, -.01),
    ((G,), O, False, -.01), ((G,), B, False, -.01), ((O,), O, False, -.01),
    ((), O, False, .01), ((), G, True, .01), ((G,), G, True, -.01),
])
def test_half_cargo_direction_uses_rules_for_entire_predicted_load(cargo, half, first, distance):
    assert half_clamped_adjustment(half_observation(200, cargo, half), first_delivery=first, capacity=3) == distance


@pytest.mark.parametrize("x,y,pinched", [(170, 620, True), (1190, 620, True), (700, 930, False)])
def test_raw_image_half_overlap_requires_jaw_arc_instead_of_rear_board(x, y, pinched):
    detector = NearCameraDetector(load_near_camera_detector_config("configs/near_camera.white_board.yaml"))
    image = np.full((1232, 1640, 3), 245, np.uint8)
    cv2.rectangle(image, (x, y), (x + 250, y + 250), (0, 245, 0), -1)
    target = detector.detect(CameraFrame(1, 0, image)).targets[0]
    assert .4 <= target.closed_overlap_fraction <= .6
    assert target.half_clamped is pinched


def flow_with_half(state=MatchState.TRANSPORT_ALIGN_RED_ZONE):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._started = True
    flow.state = state
    flow._transport_target_classes = (G,)
    flow._safe_zone_phase = "align_d1_line"
    return flow


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("half,sign,actual", [(K, 1, (G, K)), (B, -1, (G,))])
def test_half_regrip_moves_measured_centimetre_and_replans_without_main_frames(poll_ms, delay_ms, period_ms, half, sign, actual):
    flow = flow_with_half()
    distance = speed = 0.0
    latest = None
    opened_ms = closed_ms = finished_ms = None
    started_ms = None
    saw_motion = False
    for ms in range(poll_ms, 6000, poll_ms):
        # A simple encoder plant follows each command; no forced completion.
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000, count=1000 + round(distance * 10000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            if closed_ms is not None and capture >= closed_ms + 100:
                latest = near(ms, actual, capture_ms=capture)
            else:
                latest = half_observation(ms, (G,), half, capture_ms=capture)
                outside = near(ms, (O,), inside=False, enclosed=False, capture_ms=capture)
                if capture // period_ms % 2:
                    latest = replace(latest, targets=latest.targets + outside.targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0.0, cumulative_distance_m=distance,
                             left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        if decision.state is MatchState.NEAR_CARGO_ADJUST:
            started_ms = started_ms or ms
            if decision.gripper_posture is GripperPosture.OPEN:
                opened_ms = opened_ms or ms
            if opened_ms is not None and decision.gripper_posture is GripperPosture.CLOSED:
                closed_ms = closed_ms or ms
                assert sign * distance == pytest.approx(.01, abs=.0011)
                assert abs(speed) < .01
            if decision.linear_velocity_m_s:
                assert opened_ms is not None and ms - opened_ms >= 100
                assert sign * decision.linear_velocity_m_s > 0
                assert decision.gripper_posture is GripperPosture.OPEN
                saw_motion = True
            speed = decision.linear_velocity_m_s
        elif started_ms is not None:
            assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE, decision.reason
            assert flow._transport_target_classes == actual
            assert flow.carried_target_count == len(actual)
            assert latest.captured_timestamp_ns >= flow._cargo_capture_floor_ns
            finished_ms = ms
            break
    assert saw_motion and closed_ms is not None and finished_ms is not None
    assert finished_ms - started_ms < 4000
    assert flow._near_adjust_used


@pytest.mark.parametrize("state", [MatchState.SEARCH_CLUSTER, MatchState.GATE_CLEARANCE,
                                   MatchState.BREAKUP_SETTLE, MatchState.RETURN_BACKUP])
def test_other_flows_intercept_half_cargo_before_state_dispatch(state):
    flow = flow_with_half(state)
    for ms in (100, 110, 120):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    decision = flow.step(200_000_000, perception=None, near_observation=half_observation(200),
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
    decision = flow.step(200_000_000, perception=None, near_observation=half_observation(200),
                         heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is MatchState.NEAR_CARGO_ADJUST
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.linear_velocity_m_s == 0
    # A repeated camera frame cannot extend the attempt; expiry exits it.
    deadline = flow._near_adjust_deadline_ns
    decision = flow.step(deadline, perception=None, near_observation=half_observation(200),
                         heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert "deadline" in decision.reason


def test_half_adjustment_ignores_old_capture_and_has_bounded_retry_after_new_close():
    flow = flow_with_half()
    flow._near_gripper_closed_floor_ns = 500_000_000
    decision = flow.step(600_000_000, perception=None, near_observation=half_observation(600, capture_ms=450),
                         heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is not MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_used = True
    assert flow._maybe_adjust_half_clamped(600_000_000) is None
    flow._decision(610_000_000, 0, 0, "new_grasp", posture=GripperPosture.OPEN)
    flow._decision(710_000_000, 0, 0, "new_close")
    flow._latest_near_observation = half_observation(900)
    assert flow._maybe_adjust_half_clamped(900_000_000).state is MatchState.NEAR_CARGO_ADJUST


def test_half_adjustment_path_blocked_exits_without_commanding_motion():
    flow = flow_with_half()
    for ms in range(100, 321, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms == 200:
            flow.step(ms * 1_000_000, perception=None, near_observation=half_observation(ms),
                      heading_rad=0.0, cumulative_distance_m=0.0)
    flow._near_field_segment_clear = lambda *args, **kwargs: False
    decision = flow.step(320_000_000, perception=None, heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert "path_blocked" in decision.reason and decision.linear_velocity_m_s == 0


def test_half_adjustment_new_danger_geometry_blocks_full_open_jaw_sweep():
    from rescue_vision.geometry.types import GroundPoint
    from test_match import observation, snapshot
    flow = flow_with_half()
    for ms in range(100, 321, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms == 200:
            flow.step(ms * 1_000_000, perception=None, near_observation=half_observation(ms),
                      heading_rad=0.0, cumulative_distance_m=0.0)
    danger = snapshot(1, 320_000_000, observation(1, 320_000_000, GroundPoint(300, 0), target_class=B))
    decision = flow.step(320_000_000, perception=danger, heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert "path_blocked" in decision.reason


@pytest.mark.parametrize("kind", ["old", "still_half", "illegal", "unresolved", "empty"])
def test_reclosed_half_adjustment_consumes_only_new_cargo_and_exits_if_still_pinched(kind):
    flow = flow_with_half()
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_used = True
    flow._near_adjust_phase = "verify"
    flow._near_adjust_phase_ns = flow._cargo_capture_floor_ns = 500_000_000
    flow._near_adjust_deadline_ns = 2_000_000_000
    evidence = near(600, (G, K))
    if kind == "old":
        evidence = near(600, (G, K), capture_ms=450)
    elif kind == "still_half":
        evidence = half_observation(600)
    elif kind == "illegal":
        evidence = near(600, (G, B))
    elif kind == "empty":
        evidence = near(600, ())
    else:
        evidence = replace(evidence, targets=tuple(replace(t, instances_resolved=False) for t in evidence.targets))
    decision = flow.step(600_000_000, perception=None, near_observation=evidence,
                         heading_rad=0.0, cumulative_distance_m=0.0)
    if kind in {"old", "unresolved"}:
        assert decision.state is MatchState.NEAR_CARGO_ADJUST
    elif kind == "empty":
        assert decision.state is MatchState.SEARCH_CLUSTER
    else:
        assert decision.state is MatchState.MISGRASP_OPEN


def test_telemetry_failure_during_half_motion_cannot_move_or_complete_close():
    flow = flow_with_half()
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase = "move"
    flow._near_adjust_distance_m = .01
    flow._near_adjust_heading_rad = 0.0
    flow._near_adjust_deadline_ns = 2_000_000_000
    flow.observe_grasp_motion(motion_sample(600_000_000, flags=SensorFlags.IMU_VALID))
    decision = flow.step(600_000_000, perception=None, heading_rad=0.0, cumulative_distance_m=.01,
                         left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
    assert decision.state is MatchState.NEAR_CARGO_ADJUST and flow._near_adjust_phase == "move"
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert decision.gripper_posture is GripperPosture.OPEN
