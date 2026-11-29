from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from noncontact_support import MotionPlant
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.config.runtime import SafeZoneD2RetryConfig
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import normalize_angle
from rescue_vision.mission import SafetySignals
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import TargetClass
from rescue_vision.perception.near_camera import NearCameraDetector, NearCameraObservation
from rescue_vision.world import TeamColor
from test_gripper_width_sequence import motion_sample
from test_match import make_sequence, observation, runtime_config, snapshot, start_sequence

GREEN = TargetClass.GREEN_SUPPLY
BLACK = TargetClass.BLACK_CORE
ORANGE = TargetClass.ORANGE_INJURED
BLUE = TargetClass.BLUE_DANGER


def near_frame(frame, capture_ns, ready_ns, outside):
    return NearCameraObservation(
        "near", frame, capture_ns, ready_ns, (820, 616), (), None, None, (), 10., (1., 1.),
        safe_zone_border_visible=outside is not None, d2_in_gripper_below_fence_classes=outside,
    )


def delivery_sequence(*, team=TeamColor.RED, **retry_overrides):
    retry = SafeZoneD2RetryConfig(**({"enabled": True, "speed_m_s": .23, "duration_s": .25}
                                    | retry_overrides))
    seq = make_sequence(config=runtime_config(
        safe_zone_d2_retry=retry, safe_zone_d2_to_final_speed_m_s=.35,
        safe_zone_d2_to_final_duration_s=.36,
    ), initial_field_position=FieldPoint(-130, 815 if team is TeamColor.RED else -815), team_color=team)
    start_sequence(seq)
    seq._transport_target_classes = (GREEN,)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = "forward_final_closed"
    return seq


@pytest.mark.parametrize("dt,latency,interval", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("after_retry,expected,reason", [
    ((), 1, "clear"),
    (None, 1, "no_fence"),
    ((BLACK,), 2, "attempt_limit"),
    ((BLACK, BLUE), 2, "attempt_limit"),
])
def test_d2_rechecks_after_each_retry_with_no_new_main_frame(dt, latency, interval, after_retry, expected, reason):
    seq = delivery_sequence(retreat_distance_m=.08, retreat_speed_m_s=.42)

    def main_scene(frame, stamp, pose):
        targets = (observation(frame, stamp, GroundPoint(900, 600)),) if frame % 2 else ()
        return snapshot(frame, stamp, *targets)

    def near_scene(frame, capture, ready):
        # The residual black object need not match the green carried to this zone.
        classes = (BLACK,) if seq._safe_zone_d2_retry_attempts == 0 else after_retry
        return near_frame(frame, capture, ready, classes)

    plant = MotionPlant(seq, heading=math.pi / 2, dt=dt, latency_s=latency,
                        frame_interval_s=interval, perception=main_scene, near_perception=near_scene)
    retreat = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=2.1)
    position_before_retry = seq.estimated_field_position
    assert position_before_retry is not None
    assert position_before_retry.y == pytest.approx(815 + 1000 * plant.distance)
    for attempt in range(expected):
        if attempt:
            retreat = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=2.1)
        distance_before_retreat = plant.distance
        retreat_capture = plant.latest_near.captured_timestamp_ns
        assert retreat.state is MatchState.TRANSPORT_FORWARD
        assert retreat.linear_velocity_m_s == -.42
        assert retreat.gripper_posture is GripperPosture.CLOSED
        assert plant.latest.result_timestamp_ns < retreat.timestamp_ns
        assert plant.latest_near.published_timestamp_ns <= retreat.timestamp_ns
        assert retreat_capture >= seq._safe_zone_stop_since_ns

        retry_start = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=1.4)
        assert retry_start.linear_velocity_m_s == .23
        assert retry_start.gripper_posture is GripperPosture.CLOSED
        assert seq.estimated_field_position == position_before_retry
        assert abs(plant.linear) <= seq._motion_profile.stop_wheel_speed_m_s
        assert distance_before_retreat - plant.distance == pytest.approx(.08, abs=.025)
        assert seq.grasp_capture_pose(retreat.timestamp_ns + 100_000_000).position == position_before_retry
        assert seq._transport_count == 0
        distance_before_push = plant.distance
        stopped_command = plant.until(lambda d: d.linear_velocity_m_s == 0, seconds=.3)
        assert seq._safe_zone_final_forward_until_ns == retry_start.timestamp_ns + 250_000_000
        assert 150_000_000 <= stopped_command.timestamp_ns - retry_start.timestamp_ns <= 250_000_000
        assert stopped_command.state is MatchState.TRANSPORT_FORWARD
        assert seq.estimated_field_position == position_before_retry
        capture_time = (retry_start.timestamp_ns + stopped_command.timestamp_ns) // 2
        assert seq.grasp_capture_pose(capture_time).position == position_before_retry
        assert plant.distance > distance_before_push + .02
    release = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=2)
    assert release.gripper_posture is GripperPosture.PARALLEL
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records[:-1])
    assert f"safe_zone_d2_retry_result={reason}" in release.reason
    assert seq._transport_count == 1
    assert seq._safe_zone_d2_retry_attempts == expected
    assert abs(plant.linear) <= seq.config.safe_zone_calibration_stop_speed_threshold_m_s
    assert seq.estimated_field_position == position_before_retry
    distance_at_reverse = plant.distance
    assert distance_at_reverse > distance_before_push + .02
    assert seq._safe_zone_exit_base_distance_m == pytest.approx(distance_at_reverse)

    plant.until(lambda d: plant.distance < distance_at_reverse - .01,
                seconds=seq._gripper_full_travel_time_ns / 1e9 + .3)
    position_after_reverse = seq.estimated_field_position
    assert position_after_reverse.x == pytest.approx(position_before_retry.x)
    assert position_after_reverse.y == pytest.approx(
        position_before_retry.y + 1000 * (plant.distance - distance_at_reverse),
    )


@pytest.mark.parametrize("outside,expected", [(None, "no_fence"), ((), "clear"), ((BLUE,), "clear")])
def test_d2_reverses_without_retry_on_first_stopped_result(outside, expected):
    seq = delivery_sequence()
    plant = MotionPlant(seq, heading=math.pi / 2,
                        near_perception=lambda *times: near_frame(*times, outside))
    release = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=2.1)
    assert f"safe_zone_d2_retry_result={expected}" in release.reason
    assert release.gripper_posture is GripperPosture.PARALLEL
    assert not any(d.linear_velocity_m_s == .23 for d in plant.records)


@pytest.mark.parametrize("dt,latency,interval", [(.005, .3, .25), (.01, .6, .4)])
def test_d2_times_out_with_only_moving_frames_and_ignores_same_area_afterward(dt, latency, interval):
    seq = delivery_sequence(observation_timeout_s=.65)

    def moving_frames(frame, capture, ready):
        if capture < 1_450_000_000:
            return near_frame(frame, capture, ready, (GREEN,))
        return None

    plant = MotionPlant(seq, heading=math.pi / 2, dt=dt, latency_s=latency, frame_interval_s=interval,
                        near_perception=moving_frames)
    waiting = plant.until(lambda d: d.reason.startswith("safe_zone_d2_retry_waiting"), seconds=1.5)
    assert "confirmation=0/1" in waiting.reason
    assert "stationary_since_ns=" in waiting.reason and "ready_age_ms=" in waiting.reason
    reverse = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=.7)
    assert reverse.timestamp_ns == waiting.timestamp_ns + 650_000_000
    assert "safe_zone_d2_retry_result=observation_timeout" in reverse.reason
    plant.near_perception = lambda *times: near_frame(*times, (GREEN,))
    for _ in range(round((latency + interval + .03) / dt)):
        plant.tick()
    assert plant.latest_near.captured_timestamp_ns >= reverse.timestamp_ns
    assert seq._transport_count == 1
    assert not any(d.linear_velocity_m_s == .23 for d in plant.records)


@pytest.mark.parametrize("interruption", ["motion", "invalid_telemetry", "heading_gap", "emergency_stop"])
def test_d2_wait_never_starts_retry_without_valid_stop(interruption):
    seq = delivery_sequence()
    plant = MotionPlant(seq, heading=math.pi / 2)
    plant.until(lambda d: d.reason.startswith("safe_zone_d2_retry_waiting"), seconds=1.5)
    start = plant.time_ns
    distance = plant.distance
    if interruption == "heading_gap":
        seq.observe_heading_gap(start)
    ready = near_frame(2, start, start + 300_000_000, (GREEN,))
    for offset in range(10, 401, 10):
        now = start + offset * 1_000_000
        if interruption == "motion":
            distance += .001
        sample = motion_sample(now, count=round(distance * 10_000),
                               flags=SensorFlags(0) if interruption == "invalid_telemetry" else None)
        seq.observe_grasp_motion(sample)
        safety = None
        if interruption == "emergency_stop" and offset == 300:
            safety = replace(SafetySignals.nominal(now), external_stop_requested=True)
        decision = seq.step(now, perception=None, heading_rad=math.pi / 2, cumulative_distance_m=distance,
                            near_observation=ready if now >= ready.published_timestamp_ns else None,
                            safety=safety, left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.linear_velocity_m_s <= 0.
        if interruption in {"motion", "invalid_telemetry"} and offset >= 300:
            assert decision.state is MatchState.TRANSPORT_FORWARD
            assert "waiting_for_stop" in decision.reason
        elif interruption == "heading_gap" and decision.state is MatchState.RETURN_BACKUP:
            assert "safe_zone_d2_retry_result=feedback_gap" in decision.reason
            break
    assert seq._safe_zone_d2_retry_attempts == 0
    if interruption == "emergency_stop":
        assert decision.state is MatchState.TERMINAL_STOP


def test_d2_completes_committed_retry_when_blue_appears_during_retreat():
    seq = delivery_sequence()
    seq.config = replace(seq.config, finals_single_pickup=True, near_detection_max_wheel_speed_m_s=1.2)
    plant = MotionPlant(seq, heading=math.pi / 2, latency_s=.05, frame_interval_s=.05,
                        near_perception=lambda *times: near_frame(*times, (GREEN, BLUE)))
    retreat = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=2)
    plant.near_perception = lambda *times: near_frame(*times, (BLUE,))
    push = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=2)
    assert plant.latest_near.captured_timestamp_ns > retreat.timestamp_ns
    assert plant.latest_near.d2_in_gripper_below_fence_classes == (BLUE,)
    assert push.state is MatchState.TRANSPORT_FORWARD
    assert push.gripper_posture is GripperPosture.CLOSED
    assert push.linear_velocity_m_s == seq.config.safe_zone_d2_retry.speed_m_s
    release = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=2)
    assert "safe_zone_d2_retry_result=clear" in release.reason
    assert seq._safe_zone_d2_retry_attempts == 1
    assert release.gripper_posture is GripperPosture.PARALLEL


@pytest.mark.parametrize("interruption", ["blocked_retreat", "heading_gap"])
def test_d2_abandons_short_retreat_when_it_cannot_safely_push(interruption):
    seq = delivery_sequence()
    seq.config = replace(seq.config, near_detection_max_wheel_speed_m_s=1.2)
    plant = MotionPlant(seq, heading=math.pi / 2, latency_s=.05, frame_interval_s=.05,
                        near_perception=lambda *times: near_frame(*times, (GREEN,)))
    retreat = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=2)
    assert retreat.state is MatchState.TRANSPORT_FORWARD
    if interruption == "heading_gap":
        seq.observe_heading_gap(plant.time_ns)
    for _ in range(round(9 / plant.dt)):
        if interruption == "blocked_retreat":
            plant.decision = replace(plant.decision, linear_velocity_m_s=0.0)
        decision = plant.tick()
        assert decision.linear_velocity_m_s <= 0
        if decision.state is MatchState.RETURN_BACKUP:
            break
    else:
        pytest.fail("Short retreat did not yield to the normal exit")
    reason = {"blocked_retreat": "retreat_timeout", "heading_gap": "feedback_gap"}[interruption]
    assert f"safe_zone_d2_retry_result={reason}" in decision.reason
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.linear_velocity_m_s == 0
    assert seq._transport_count == 1
    assert seq._safe_zone_d2_retry_attempts == 1


def test_d2_retry_disabled_even_with_residual_object():
    seq = delivery_sequence(enabled=False)
    plant = MotionPlant(seq, heading=math.pi / 2,
                        near_perception=lambda *times: near_frame(*times, (GREEN,)))
    reverse = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=2)
    assert reverse.gripper_posture is GripperPosture.PARALLEL
    assert "safe_zone_d2_retry" not in reverse.reason
    assert not any(d.linear_velocity_m_s == .23 or "safe_zone_d2_retry" in d.reason for d in plant.records)


@pytest.mark.parametrize("draw_fence,include_residual,expected", [
    (True, True, (GREEN, BLUE)), (True, False, ()), (False, True, None),
])
def test_d2_near_scene_uses_local_sloped_fence_and_same_frame_claw_mask(draw_fence, include_residual, expected):
    config = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    labels = np.zeros((616, 820), dtype=np.uint8)
    image = np.full((616, 820, 3), 140, dtype=np.uint8)
    if draw_fence:
        purple = cv2.cvtColor(np.uint8([[[127, 180, 130]]]), cv2.COLOR_HSV2BGR)[0, 0]
        points = np.array([(0, 140), (819, 380), (819, 425), (0, 185)], dtype=np.int32)
        cv2.fillConvexPoly(image, points, tuple(map(int, purple)))
        # This gap models the arm occluding a sloped fence.
        image[:, 280:380] = 140
    cv2.rectangle(labels, (9, 270), (78, 355), 4, -1)  # Blue below fence but outside claw.
    cv2.rectangle(labels, (320, 227), (382, 272), 3, -1)  # In claw, above fence.
    if include_residual:
        cv2.rectangle(labels, (325, 305), (389, 377), 1, -1)
        cv2.rectangle(labels, (393, 384), (453, 450), 4, -1)
    image[labels > 0] = 100
    frame = CameraFrame(1, 1, image)
    with_check = NearCameraDetector(config, segment=lambda _: (labels, np.zeros_like(labels)),
                                    d2_delivery_check=True).detect(frame)
    without_check = NearCameraDetector(config, segment=lambda _: (labels, np.zeros_like(labels))).detect(frame)
    assert with_check.d2_in_gripper_below_fence_classes == expected
    assert with_check.present_classes == ({GREEN, ORANGE, BLUE} if include_residual else {ORANGE, BLUE})
    assert without_check.d2_in_gripper_below_fence_classes is None
    assert without_check.targets == with_check.targets


@pytest.mark.parametrize("values,invalid", [
    (None, None),
    ({"enabled": True, "duration_s": .4, "speed_m_s": .3, "max_attempts": 3,
      "observation_timeout_s": 1.2, "retreat_distance_m": .08, "retreat_speed_m_s": .42,
      "green_turn_enabled": True}, None),
    ({"green_turn_enabled": "false"}, "green_turn_enabled"),
    ({"max_attempts": False}, "max_attempts"),
    ({"retreat_distance_m": -1}, "retreat_distance_m"),
])
def test_d2_retry_config_loads_under_pre_match_features(tmp_path, values, invalid):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    raw["pre_match_features"]["finals_single_pickup_enabled"] = False
    if values is None:
        del raw["pre_match_features"]["safe_zone_d2_retry"]
    else:
        raw["pre_match_features"]["safe_zone_d2_retry"] = values
    config_path = tmp_path / "match.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    if invalid:
        with pytest.raises(ValueError, match=rf"pre_match_features\.safe_zone_d2_retry\.{invalid}"):
            load_runtime_config(config_path)
    else:
        sequence = load_runtime_config(config_path).build_match_sequence()
        assert sequence.config.safe_zone_d2_retry == SafeZoneD2RetryConfig(**(values or {}))


@pytest.mark.parametrize("dt,latency,interval", [(.005, .3, .25), (.01, .6, .4)])
def test_d2_repush_has_its_own_deadline_and_releases_only_after_clear_frame(dt, latency, interval):
    seq = delivery_sequence(duration_s=.5)

    def scene(frame, capture, ready):
        contents = (GREEN,) if not seq._safe_zone_d2_retry_attempts else ()
        return near_frame(frame, capture, ready, contents)

    plant = MotionPlant(seq, heading=math.pi / 2, dt=dt, latency_s=latency,
                        frame_interval_s=interval, near_perception=scene)
    first_push = plant.tick()
    first_deadline = seq._safe_zone_final_forward_until_ns
    assert first_deadline == first_push.timestamp_ns + 360_000_000
    retreat = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=2)
    assert retreat.reason.startswith("noncontact=safe_zone_d2_retry_retreat")
    assert retreat.timestamp_ns >= first_deadline
    repush = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=2)
    assert "retry_attempt=1/" in repush.reason
    retry_deadline = seq._safe_zone_final_forward_until_ns
    assert retry_deadline == repush.timestamp_ns + 500_000_000
    assert seq._transport_count == 0

    release = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=2)
    assert plant.latest_near.captured_timestamp_ns >= retry_deadline
    assert release.timestamp_ns >= plant.latest_near.published_timestamp_ns
    assert "safe_zone_d2_retry_result=clear" in release.reason
    assert release.gripper_posture is GripperPosture.PARALLEL
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records[:-1])


@pytest.mark.parametrize("dt,latency,interval,team", [
    (.005, .3, .25, TeamColor.RED), (.01, .6, .4, TeamColor.BLUE),
])
def test_green_repush_retreat_turns_and_corrects_before_pushing(dt, latency, interval, team):
    seq = delivery_sequence(team=team, green_turn_enabled=True)
    seq.config = replace(seq.config, finals_single_pickup=True)
    seq._motion_max_angular_rad_s = 3.0
    target_heading = seq._safe_zone_forward_heading_rad()
    plant = MotionPlant(seq, heading=target_heading + .1, dt=dt, latency_s=latency,
                        frame_interval_s=interval,
                        near_perception=lambda *times: near_frame(*times, (GREEN, BLUE)))
    retreat = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=1.8)
    assert retreat.reason.startswith("noncontact=safe_zone_d2_retry_green_retreat")
    first_deadline = seq._safe_zone_final_forward_until_ns

    # After commitment, peripheral blue flickers and the original green disappears.
    plant.near_perception = lambda frame, capture, ready: near_frame(
        frame, capture, ready, (BLUE,) if frame % 2 else (),
    )
    left = plant.until(lambda d: d.angular_velocity_rad_s > 0, seconds=1.5)
    left_start = plant.heading
    assert left.angular_velocity_rad_s == 3.0
    assert abs(plant.linear) <= seq._motion_profile.stop_wheel_speed_m_s
    right = plant.until(lambda d: d.angular_velocity_rad_s < 0, seconds=1.8)
    right_start = plant.heading
    assert right.reason.startswith("noncontact=safe_zone_d2_retry_green_turn_right")
    assert right.angular_velocity_rad_s == -3.0
    assert normalize_angle(right_start - left_start) == pytest.approx(math.pi / 4, abs=.20)
    assert plant.latest_near.d2_in_gripper_below_fence_classes in {(), (BLUE,)}
    plant.near_perception = None

    correction = plant.until(lambda d: d.angular_velocity_rad_s > 0, seconds=2.4)
    assert correction.reason.startswith("noncontact=safe_zone_d2_retry_green_align")
    assert normalize_angle(plant.heading - right_start) == pytest.approx(-math.pi / 2, abs=.20)
    assert seq._safe_zone_final_forward_until_ns == first_deadline
    observation_before_push = plant.latest_near

    push = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=2.0)
    assert push.linear_velocity_m_s == .23
    assert "retry_attempt=1/" in push.reason
    assert plant.latest_near is observation_before_push
    assert seq._safe_zone_final_forward_until_ns == push.timestamp_ns + 250_000_000
    assert abs(normalize_angle(plant.heading - target_heading)) <= seq.config.safe_zone_fallback_heading_tolerance_rad
    retry_actions = [d for d in plant.records if left.timestamp_ns <= d.timestamp_ns < push.timestamp_ns]
    assert all(d.linear_velocity_m_s == 0.0 for d in retry_actions)
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
    assert seq._transport_count == 0


@pytest.mark.parametrize("kind,green_turn_enabled", [(ORANGE, True), (GREEN, False)])
def test_d2_repush_keeps_straight_transition_without_green_turn(kind, green_turn_enabled):
    seq = delivery_sequence(green_turn_enabled=green_turn_enabled)
    seq.config = replace(seq.config, finals_single_pickup=True)
    plant = MotionPlant(seq, heading=math.pi / 2,
                        near_perception=lambda *times: near_frame(*times, (kind,)))
    retreat = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=2.0)
    push = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=1.2)
    assert retreat.reason.startswith("noncontact=safe_zone_d2_retry_retreat")
    assert push.linear_velocity_m_s == .23
    assert all(d.angular_velocity_rad_s == 0.0 for d in plant.records)


@pytest.mark.parametrize("interruption", ["heading_gap", "blocked_turn"])
def test_green_repush_exits_closed_when_turn_is_interrupted(interruption):
    seq = delivery_sequence(green_turn_enabled=True)
    plant = MotionPlant(seq, heading=math.pi / 2,
                        near_perception=lambda *times: near_frame(*times, (GREEN,)))
    plant.until(lambda d: d.reason.startswith("noncontact=safe_zone_d2_retry_green_turn_left")
                and d.angular_velocity_rad_s > 0, seconds=3)
    if interruption == "heading_gap":
        # Interrupt the turn after it has changed the heading.
        plant.until(lambda _: plant.heading >= math.pi / 2 + .25, seconds=1.0)
        seq.observe_heading_gap(plant.time_ns)
    assert plant.decision is not None
    first_after_turn = len(plant.records)
    for _ in range(round(9 / plant.dt)):
        if interruption == "blocked_turn":
            plant.decision = replace(plant.decision, angular_velocity_rad_s=0.0)
        decision = plant.tick()
        if decision.state is MatchState.RETURN_BACKUP:
            break
        assert decision.linear_velocity_m_s == 0.0
    else:
        pytest.fail("Interrupted turn did not yield to the D2 exit")
    result = "feedback_gap" if interruption == "heading_gap" else "green_turn_timeout"
    assert f"safe_zone_d2_retry_result={result}" in decision.reason
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert not any("green_turn_right" in d.reason for d in plant.records[first_after_turn:])
    if interruption == "heading_gap":
        assert decision.linear_velocity_m_s == 0.0
        assert decision.angular_velocity_rad_s < 0.0
        exit_drive = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=2.0)
        assert exit_drive.gripper_posture is GripperPosture.CLOSED
        assert plant.heading == pytest.approx(math.pi / 2, abs=seq.config.safe_zone_fallback_heading_tolerance_rad)
