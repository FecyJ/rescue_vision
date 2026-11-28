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
from rescue_vision.geometry.types import FieldPoint, GroundPoint, RawPixel
from rescue_vision.mission import SafetySignals
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import TargetClass
from rescue_vision.perception.near_camera import NearCameraDetector, NearCameraObservation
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


def delivery_sequence(**retry_overrides):
    retry = SafeZoneD2RetryConfig(**({"enabled": True, "speed_m_s": .23, "duration_s": .25}
                                    | retry_overrides))
    seq = make_sequence(config=runtime_config(
        safe_zone_d2_retry=retry, safe_zone_d2_to_final_speed_m_s=.35,
        safe_zone_d2_to_final_duration_s=.36, safe_zone_d2_to_final_keep_closed=True,
    ), initial_field_position=FieldPoint(-130, 815))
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
    ((BLACK, BLUE), 1, "danger_in_gripper"),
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
    closing = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=2)
    assert closing.gripper_posture is GripperPosture.CLOSED
    assert f"safe_zone_d2_retry_result={reason}" in closing.reason
    assert seq._transport_count == 1
    assert seq._safe_zone_d2_retry_attempts == expected
    assert abs(plant.linear) <= seq.config.safe_zone_calibration_stop_speed_threshold_m_s
    assert seq.estimated_field_position == position_before_retry
    distance_at_reverse = plant.distance
    assert distance_at_reverse > distance_before_push + .02
    assert seq._safe_zone_exit_base_distance_m == pytest.approx(distance_at_reverse)

    plant.until(lambda d: plant.distance < distance_at_reverse - .01, seconds=.3)
    position_after_reverse = seq.estimated_field_position
    assert position_after_reverse.x == pytest.approx(position_before_retry.x)
    assert position_after_reverse.y == pytest.approx(
        position_before_retry.y + 1000 * (plant.distance - distance_at_reverse),
    )


@pytest.mark.parametrize("outside,expected", [(None, "no_fence"), ((), "clear"), ((GREEN, BLUE), "danger_in_gripper")])
def test_d2_reverses_without_retry_on_first_stopped_result(outside, expected):
    seq = delivery_sequence()
    plant = MotionPlant(seq, heading=math.pi / 2,
                        near_perception=lambda *times: near_frame(*times, outside))
    closing = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=2.1)
    assert f"safe_zone_d2_retry_result={expected}" in closing.reason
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


@pytest.mark.parametrize("interruption", ["blocked_retreat", "heading_gap", "danger_in_gripper"])
def test_d2_abandons_short_retreat_when_it_cannot_safely_push(interruption):
    seq = delivery_sequence()
    seq.config = replace(seq.config, near_detection_max_wheel_speed_m_s=1.2)
    plant = MotionPlant(seq, heading=math.pi / 2, latency_s=.05, frame_interval_s=.05,
                        near_perception=lambda *times: near_frame(*times, (GREEN,)))
    retreat = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=2)
    assert retreat.state is MatchState.TRANSPORT_FORWARD
    if interruption == "heading_gap":
        seq.observe_heading_gap(plant.time_ns)
    if interruption == "danger_in_gripper":
        plant.near_perception = lambda *times: near_frame(*times, (GREEN, BLUE))
    for _ in range(round(9 / plant.dt)):
        if interruption == "blocked_retreat":
            plant.decision = replace(plant.decision, linear_velocity_m_s=0.0)
        decision = plant.tick()
        assert decision.linear_velocity_m_s <= 0
        if decision.state is MatchState.RETURN_BACKUP:
            break
    else:
        pytest.fail("Short retreat did not yield to the normal exit")
    reason = {"blocked_retreat": "retreat_timeout", "heading_gap": "feedback_gap",
              "danger_in_gripper": "danger_in_gripper"}[interruption]
    assert f"safe_zone_d2_retry_result={reason}" in decision.reason
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.linear_velocity_m_s == 0
    assert seq._transport_count == 1
    assert seq._safe_zone_d2_retry_attempts == 1


def test_d2_retry_disabled_even_with_residual_object():
    seq = delivery_sequence(enabled=False)
    plant = MotionPlant(seq, heading=math.pi / 2,
                        near_perception=lambda *times: near_frame(*times, (GREEN,)))
    reverse = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=1.5)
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


def test_d2_open_claw_waits_for_observed_inner_geometry():
    seq = delivery_sequence()
    seq.config = replace(seq.config, safe_zone_d2_to_final_keep_closed=False)
    seq._safe_zone_phase = "forward_final_open"
    geometry_visible = False

    def near_scene(frame, capture, ready):
        result = near_frame(frame, capture, ready, (BLACK,))
        if geometry_visible:
            return replace(result, gripper_polygon=(RawPixel(180, 230), RawPixel(600, 230), RawPixel(410, 610)))
        return result

    plant = MotionPlant(seq, heading=math.pi / 2, latency_s=.3, frame_interval_s=.25,
                        near_perception=near_scene)
    waiting = plant.until(lambda d: "waiting_for_gripper_geometry" in d.reason, seconds=2)
    assert waiting.linear_velocity_m_s == 0
    geometry_visible = True
    retry = plant.until(lambda d: d.linear_velocity_m_s == .23, seconds=1.5)
    assert retry.gripper_posture is GripperPosture.PARALLEL
    assert seq._safe_zone_d2_retry_attempts == 1


@pytest.mark.parametrize("values,invalid", [
    (None, None),
    ({"enabled": True, "duration_s": .4, "speed_m_s": .3, "max_attempts": 3,
      "observation_timeout_s": 1.2, "retreat_distance_m": .08, "retreat_speed_m_s": .42,
      "open_delay_s": .18}, None),
    ({"max_attempts": False}, "max_attempts"),
    ({"retreat_distance_m": -1}, "retreat_distance_m"),
    ({"open_delay_s": -1}, "open_delay_s"),
])
def test_d2_retry_config_loads_under_pre_match_features(tmp_path, values, invalid):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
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
@pytest.mark.parametrize("retry_delay_s", [None, 0., .18])
def test_d2_repush_uses_its_own_open_clock(dt, latency, interval, retry_delay_s):
    seq = delivery_sequence(duration_s=.5, open_delay_s=retry_delay_s)
    seq.config = replace(seq.config, safe_zone_d2_to_final_keep_closed=False,
                         safe_zone_d2_to_final_open_delay_s=.08)

    def scene(frame, capture, ready):
        contents = (GREEN,) if not seq._safe_zone_d2_retry_attempts else ()
        return replace(near_frame(frame, capture, ready, contents),
                       gripper_polygon=(RawPixel(180, 230), RawPixel(600, 230), RawPixel(410, 610)))

    plant = MotionPlant(seq, heading=math.pi / 2, dt=dt, latency_s=latency,
                        frame_interval_s=interval, near_perception=scene)
    push = plant.tick()
    first_open = plant.until(lambda d: d.gripper_posture is GripperPosture.PARALLEL, seconds=.35)
    assert (first_open.timestamp_ns - push.timestamp_ns) / 1e9 == pytest.approx(.08, abs=dt)
    retreat = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=2)
    assert retreat.reason.startswith("noncontact=safe_zone_d2_retry_retreat")
    repush = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=2)
    assert "retry_attempt=1/" in repush.reason
    delay_s = .08 if retry_delay_s is None else retry_delay_s
    retry_open = repush if delay_s == 0. else plant.until(lambda d: d.gripper_posture is GripperPosture.PARALLEL, seconds=.4)
    assert (retry_open.timestamp_ns - repush.timestamp_ns) / 1e9 == pytest.approx(delay_s, abs=dt)
    assert repush.gripper_posture is (GripperPosture.PARALLEL if delay_s == 0. else GripperPosture.TRANSPORT)
    assert retry_open.linear_velocity_m_s > 0
    assert seq._safe_zone_final_forward_until_ns == repush.timestamp_ns + 500_000_000
    assert seq._transport_count == 0
