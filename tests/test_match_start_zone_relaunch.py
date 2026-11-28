from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from rescue_vision.app import MatchPreflight, MatchSequence, MatchState
from rescue_vision.app import match_runtime
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import MatchOpeningStraight, load_runtime_config
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.mission import SafetySignals
from rescue_vision.motion.collision import CollisionEvidence
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception.near_camera import NearCameraDetector
from rescue_vision.perception import near_camera_worker
from noncontact_support import MotionPlant
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot
from test_match_control_recovery import hardware
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize("mode", ["hsv", "model"])
def test_start_zone_color_covers_the_closed_envelope(mode):
    profile = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    width, height = profile.image_size
    labels = np.zeros((height, width), np.uint8)
    seam = np.zeros_like(labels, dtype=np.float32)
    segment = (lambda _: (labels, seam)) if mode == "model" else None
    detector = NearCameraDetector(profile, segment=segment)
    hsv = np.full((height, width, 3), (0, 0, 230), dtype=np.uint8)
    polygon = np.asarray(profile.left_inner_edge_normalized + profile.right_inner_edge_normalized[::-1])
    envelope = labels.copy()
    cv2.fillPoly(envelope, [np.rint(polygon * (width, height)).astype(np.int32)], 255)
    inside = envelope != 0

    def detect():
        return detector.detect(CameraFrame(1, 100, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)))

    hsv[~inside] = (150, 180, 100)  # Even extensive purple outside does not count.
    assert detect().start_zone_purple_fraction is None
    hsv[:] = (0, 0, 230)
    hsv[inside] = (128, 190, 120)  # A purple fence can fill the gripper view.
    fence = detect()
    assert fence.safe_zone_border_visible and fence.start_zone_purple_fraction is None
    hsv[inside] = (150, 180, 100)
    assert detect().start_zone_purple_fraction == pytest.approx(1)
    hsv[height // 2:] = (178, 210, 150)  # A red carpet hides most of the floor.
    assert detect().start_zone_purple_fraction is None


@pytest.fixture
def match(request):
    config = load_runtime_config("configs/runtime.match.yaml")
    config = replace(
        config,
        match=replace(
            config.match, opening_actions=(MatchOpeningStraight(.15, .4, 0.),),
            opening_reverse_enabled=getattr(request, "param", False),
        ),
        near_field_grasp=replace(config.near_field_grasp, collect_black_core=True, max_targets=3),
    )
    sequence = MatchSequence.from_app_config(config, start_area=3)
    sequence.preflight(0, MatchPreflight(True, True, True, True, True, True))
    return sequence


def floor_frame(published_ms, capture_ms=None):
    return replace(near(published_ms, (), capture_ms=capture_ms), start_zone_purple_fraction=.91)


@pytest.mark.parametrize("poll_ms, delay_ms, frame_ms, completed", [(5, 300, 250, 0), (10, 600, 400, 2)])
@pytest.mark.parametrize("match", [False, True], indirect=True, ids=["forward", "reverse"])
def test_relaunch_reanchors_odometry_and_finishes_opening_without_a_new_main_frame(
    match, poll_ms, delay_ms, frame_ms, completed,
):
    launch_pose = match.config.start_pose(3).pose
    raw_heading = -2.0
    old_distance = 3.5
    assert match.step(50_000_000, perception=None, heading_rad=raw_heading, cumulative_distance_m=0.,
                      near_observation=floor_frame(50)).reason == "waiting_start"
    assert match.start(100_000_000).reason == "opening_started"
    assert match.near_field_policy.allowed_classes == {G}
    match.observe_grasp_motion(motion_sample(110_000_000))
    opening = match.step(110_000_000, perception=None, heading_rad=raw_heading, cumulative_distance_m=0.,
                         near_observation=floor_frame(105))
    assert opening.state is MatchState.OPENING_SEQUENCE
    assert match._start_zone_relaunch_ns == -1

    match.state = MatchState.TRANSPORT_FORWARD
    match._safe_zone_phase = "forward_final_closed"
    match._safe_zone_final_forward_until_ns = 10_000_000_000
    match._transport_count = completed
    match._transport_target_classes = (O,)
    if completed:
        match._delivered_supply_counts.update((G, K))
    delivered = match._delivered_supply_counts.copy()
    match._fallback_field_position = FieldPoint(200, 600)
    match._heading_offset_rad = -.35
    previous_session = match.near_field_session_id
    capture_ms = 1000 + frame_ms
    ready_ms = capture_ms + delay_ms
    floor = near(1000, ())
    old_scene = snapshot(2, 1_000_000_000, observation(2, 1_000_000_000, GroundPoint(480, 0)))
    for ms in range(1000, ready_ms + 1, poll_ms):
        now = ms * 1_000_000
        match.observe_grasp_motion(motion_sample(now))
        if ms == ready_ms:
            floor = floor_frame(ms, capture_ms)
            match.observe_collision(CollisionEvidence(now, "left", .4, 0., .2, .02))
        decision = match.step(now, perception=old_scene, heading_rad=raw_heading,
                              cumulative_distance_m=old_distance, left_speed_feedback_m_s=0.,
                              right_speed_feedback_m_s=0., near_observation=floor)
        if ms < ready_ms:
            assert decision.state is MatchState.TRANSPORT_FORWARD
    assert decision.reason.startswith("start_zone_relaunch")
    assert decision.state is MatchState.OPENING_SEQUENCE and decision.soft_brake
    assert match.estimated_field_position == launch_pose.position
    assert match.estimated_field_heading_rad == pytest.approx(launch_pose.heading_rad)
    assert match.grasp_capture_pose(old_scene.capture_timestamp_ns) is None
    assert match._tracker.tracks == ()
    assert match._collision_pending is None and match._noncontact_controller is None
    assert match._safe_zone_phase == "idle" and not match._transport_target_classes
    assert match.near_field_session_id == previous_session + 1
    assert match._transport_count == completed and match._delivered_supply_counts == delivered
    assert match.near_field_policy.allowed_classes == {G, K, O}

    plant = MotionPlant(match, heading=raw_heading, dt=poll_ms / 1000)
    plant.time_ns, plant.distance = decision.timestamp_ns, old_distance
    plant.latest = old_scene  # The producer has not published another result.
    direction = -1 if match.config.opening_reverse_enabled else 1
    plant.until(lambda d: d.linear_velocity_m_s * direction > 0, seconds=.2)
    plant.until(lambda d: d.state is MatchState.SEARCH_CLUSTER, seconds=2)
    assert plant.distance - old_distance == pytest.approx(direction * .15, abs=.02)
    position = match.estimated_field_position
    nominal_heading = math.radians(45)
    assert position.x - launch_pose.position.x == pytest.approx(150 * math.cos(nominal_heading), abs=20)
    assert position.y - launch_pose.position.y == pytest.approx(150 * math.sin(nominal_heading), abs=20)
    assert match._tracker.tracks == ()
    match._transport_target_classes = (K, G)
    assert match._cargo_is_legal()
    match._transport_target_classes = (K, B)
    assert not match._cargo_is_legal()


def test_run_mode_submits_opening_motion_from_near_worker(hardware, monkeypatch):
    hardware.enable_launch_calibration()
    hardware.set_poll_limit(160)
    original_start = MatchSequence.start
    sequences = []
    started_ns = None
    commands = []

    def start(sequence, now_ns):
        nonlocal started_ns
        original_start(sequence, now_ns)
        sequence.state = MatchState.SEARCH_CLUSTER
        sequence._heading_offset_rad = .8
        sequences.append(sequence)
        started_ns = now_ns

    def near_sample():
        if started_ns is None:
            return None
        start_ms = started_ns // 1_000_000
        elapsed_ms = (hardware.clock() - started_ns) // 1_000_000
        if elapsed_ms >= 620:
            return None, floor_frame(start_ms + 620, start_ms + 20)
        if elapsed_ms >= 10:
            return None, near(start_ms + 10, ())
        return None

    def drive(linear, angular, **kwargs):
        if linear > 0:
            commands.append(hardware.clock())
            sequences[0].state = MatchState.FINISH_STOP

    worker = MagicMock(worker_error=None)
    worker.latest.side_effect = near_sample
    calibration_factory = MagicMock(wraps=match_runtime.LaunchGripperCalibration)
    monkeypatch.setattr(match_runtime, "LaunchGripperCalibration", calibration_factory)
    monkeypatch.setattr(near_camera_worker, "NearCameraWorker", lambda *args: worker)
    monkeypatch.setattr(MatchSequence, "start", start)
    hardware.controller.drive_wheel_limited.side_effect = drive
    match_runtime._run_hardware(Path("configs/runtime.match.yaml"), start_area=3, observers_enabled=False)

    sequence, = sequences
    launch_pose = sequence.config.start_pose(3).pose
    assert sequence.estimated_field_position == launch_pose.position
    assert sequence.estimated_field_heading_rad == pytest.approx(launch_pose.heading_rad)
    assert len(commands) == 1
    assert 0 < commands[0] - sequence._start_zone_relaunch_ns <= 50_000_000
    calibration_factory.assert_called_once()


def test_relaunch_rearms_only_after_a_new_view_outside_the_start_zone(match):
    match.start(1)
    match.state = MatchState.SEARCH_CLUSTER

    def tick(ms, frame):
        now = ms * 1_000_000
        match.observe_grasp_motion(motion_sample(now))
        return match.step(now, perception=None, heading_rad=0., cumulative_distance_m=0.,
                          left_speed_feedback_m_s=0., right_speed_feedback_m_s=0., near_observation=frame)

    tick(1000, floor_frame(1000))
    assert not tick(1010, floor_frame(1010)).reason.startswith("start_zone_relaunch")
    tick(1020, near(1020, ()))
    assert tick(1030, floor_frame(1030)).reason.startswith("start_zone_relaunch")
    # Even after returning to a normal state, a fresh purple view alone cannot
    # trigger again until a newer frame shows that the car has left the floor.
    match.state = MatchState.SEARCH_CLUSTER
    assert not tick(1040, near(1020, ())).reason.startswith("start_zone_relaunch")
    assert not tick(1050, floor_frame(1050)).reason.startswith("start_zone_relaunch")
    tick(1060, near(1060, ()))
    assert tick(1070, floor_frame(1070)).reason.startswith("start_zone_relaunch")


@pytest.mark.parametrize("condition", ["stale", "moving", "invalid_imu", "terminal", "external_stop"])
def test_invalid_return_evidence_does_not_restart_motion(match, condition):
    match.start(1)
    match.state = MatchState.SEARCH_CLUSTER
    match.step(990_000_000, perception=None, heading_rad=0., cumulative_distance_m=0.,
               near_observation=near(990, ()))
    state = MatchState.TERMINAL_STOP if condition == "terminal" else MatchState.SEARCH_CLUSTER
    match.state = state
    capture = 1000 if condition == "stale" else 1800
    now_ms = 2100
    for ms in range(995, now_ms + 1, 5):
        flags = (SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID
                 if condition == "invalid_imu" and ms > capture else None)
        count = ms if condition == "moving" and ms > capture else 0
        match.observe_grasp_motion(motion_sample(ms * 1_000_000, count=count, flags=flags))
    now = now_ms * 1_000_000
    safety = SafetySignals(now, external_stop_requested=condition == "external_stop")
    decision = match.step(now, perception=None, heading_rad=0., cumulative_distance_m=0.,
                          near_observation=floor_frame(now_ms, capture), safety=safety)
    assert match._start_zone_relaunch_ns == -1
    if condition in {"terminal", "external_stop"}:
        assert decision.state is MatchState.TERMINAL_STOP
    else:
        assert decision.state is MatchState.SEARCH_CLUSTER and decision.angular_velocity_rad_s != 0
    match._transport_target_classes = (B,)
    assert not match._cargo_is_legal()
