from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from rescue_vision import config as config_module
from rescue_vision.app import match_runtime, safe_zone_d2
from rescue_vision.app.match import (
    GripperPosture, MatchPreflight, MatchSequence, MatchState, configure_match_team_color,
)
from rescue_vision.config import load_runtime_config
from rescue_vision.config.runtime import SafeZoneD2RetryConfig
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.localization import FieldPose2D
from rescue_vision.perception import SafeZoneColor, TargetClass, UndistortedBoundingBox
from rescue_vision.perception.near_camera import NearCameraObservation
from rescue_vision.world import TeamColor
from noncontact_support import MotionPlant
from test_match import field_to_ground, safe_zone_snapshot


@pytest.mark.parametrize("team,dt,latency,interval,exit_distance_m", [
    (TeamColor.RED, 0.005, 0.300, 0.250, None),
    (TeamColor.BLUE, 0.010, 0.600, 0.400, 1.2),
])
@pytest.mark.parametrize("retry_enabled", [False, True])
def test_hand_placed_d2_uses_visual_pose_then_pushes_and_stops_after_short_exit(
    team, dt, latency, interval, exit_distance_m, retry_enabled,
):
    config = configure_match_team_color(load_runtime_config("configs/runtime.match.yaml"), team)
    config = replace(config, match=replace(
        config.match, safe_zone_d2_retry=SafeZoneD2RetryConfig(enabled=retry_enabled),
        safe_zone_d2_to_final_keep_closed=True,
    ))
    match = MatchSequence.from_app_config(config)
    trial, prior = MatchSequence.for_safe_zone_d2(config, exit_distance_m=exit_distance_m)
    expected_distance_m = match.config.safe_zone_exit_distance_m * 0.75 if exit_distance_m is None else exit_distance_m
    assert trial.config == replace(
        match.config, required_transports=1, safe_zone_exit_distance_m=expected_distance_m,
        d3_delivery=replace(match.config.d3_delivery, enabled=False),
    )
    assert trial._safe_zone_d2_target() == match._safe_zone_d2_target()

    sign = 1 if team is TeamColor.RED else -1
    actual_pose = FieldPose2D(FieldPoint(prior.position.x - sign * 40, prior.position.y + sign * 20),
                              prior.heading_rad - 0.08)
    landmarks = config.world.static_map.safe_zone_landmarks_for(team)
    assert landmarks is not None

    def scene(frame, capture_ns, _pose):
        snapshot = safe_zone_snapshot(
            frame, capture_ns, field_to_ground(actual_pose, landmarks.ground_anchor_field),
            field_to_ground(actual_pose, landmarks.near_field_corner_a) if frame % 2 else None,
            field_to_ground(actual_pose, landmarks.near_field_corner_b),
            image_size=(1280, 720), box=UndistortedBoundingBox(360, 90, 920, 490),
        )
        features = snapshot.field_features
        zone = replace(features.safe_zones[0], physical_color=SafeZoneColor(team.value))
        return replace(snapshot, field_features=replace(features, safe_zones=(zone,)))

    preflight = MatchPreflight(True, True, True, True, True, True)
    trial.preflight(0, preflight)
    assert trial.start(1).state is MatchState.TRANSPORT_RELEASE
    odometry = config.motion.odometry
    counts_per_m = odometry.encoder_counts_per_revolution / (2 * math.pi * odometry.left_wheel_radius_mm / 1000)
    plant = MotionPlant(trial, heading=prior.heading_rad, dt=dt, latency_s=latency,
                        frame_interval_s=interval, perception=scene, encoder_counts_per_m=counts_per_m)
    calibrated = plant.until(lambda d: d.reason == "safe_zone_visual_calibrated_start_d2_line", seconds=2)
    assert all(d.linear_velocity_m_s == d.angular_velocity_rad_s == 0.0 for d in plant.records)
    assert trial.safe_zone_calibration_pose.position.x == pytest.approx(actual_pose.position.x)
    assert trial.safe_zone_calibration_pose.position.y == pytest.approx(actual_pose.position.y)
    assert trial.safe_zone_calibration_pose.heading_rad == pytest.approx(actual_pose.heading_rad)
    frame_at_calibration = plant.latest.frame_sequence
    plant.perception = None
    plant.pending.clear()
    approach = plant.until(lambda d: d.reason.startswith("noncontact=safe_zone_d2_forward")
                           and d.linear_velocity_m_s > 0.0, seconds=5)
    assert approach.timestamp_ns > calibrated.timestamp_ns
    assert plant.latest.frame_sequence == frame_at_calibration

    push = plant.until(lambda d: trial.safe_zone_final_push_active and d.linear_velocity_m_s > 0.0, seconds=10)
    assert push.linear_velocity_m_s == pytest.approx(config.match.safe_zone_d2_to_final_speed_m_s)
    assert push.gripper_posture is GripperPosture.CLOSED
    if retry_enabled:
        def near_scene(frame, stamp, ready):
            classes = (TargetClass.BLACK_CORE,) if trial._safe_zone_d2_retry_attempts == 0 else ()
            return NearCameraObservation(
                "near", frame, stamp, ready, (820, 616), (), None, None, (), 10., (1., 1.),
                safe_zone_border_visible=True, d2_in_gripper_below_fence_classes=classes,
            )

        plant.near_perception = near_scene
        plant.next_near_capture_ns = plant.time_ns + plant.interval_ns // 2
        retreat = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=3)
        assert retreat.state is MatchState.TRANSPORT_FORWARD
        assert retreat.gripper_posture is GripperPosture.CLOSED
        assert retreat.linear_velocity_m_s == -config.match.safe_zone_d2_retry.retreat_speed_m_s
        retry = plant.until(lambda d: "retry_attempt=1/2" in d.reason, seconds=2)
        assert retry.linear_velocity_m_s == config.match.safe_zone_d2_retry.speed_m_s
        assert trial._transport_count == 0
    closing = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=3)
    if retry_enabled:
        assert "safe_zone_d2_retry_result=clear" in closing.reason
    reverse = plant.until(lambda d: d.reason == "safe_zone_exit_reverse_open_loop", seconds=3)
    assert reverse.state is MatchState.RETURN_BACKUP
    assert reverse.gripper_posture is GripperPosture.CLOSED
    assert reverse.linear_velocity_m_s == -config.match.return_backup_speed_m_s
    braking = plant.until(lambda d: d.reason == "safe_zone_exit_distance_reached_wait_for_stop", seconds=3)
    expected_s = expected_distance_m / config.match.return_backup_speed_m_s
    assert (braking.timestamp_ns - reverse.timestamp_ns) / 1e9 == pytest.approx(expected_s, abs=dt)
    finished = plant.until(lambda d: d.state is MatchState.FINISH_STOP, seconds=3)
    assert finished.linear_velocity_m_s == finished.angular_velocity_rad_s == 0.0
    assert finished.gripper_posture is GripperPosture.CLOSED
    assert plant.linear == pytest.approx(0.0, abs=0.02)
    assert not any(d.state is MatchState.SEARCH_CLUSTER for d in plant.records)

    match.preflight(0, preflight)
    assert match.start(1).state is MatchState.OPENING_SEQUENCE


@pytest.mark.parametrize("args,distance_m", [([], None), (["--exit-distance-m", "1.2"], 1.2)])
def test_d2_cli_passes_trial_settings_to_match_runtime(monkeypatch, args, distance_m):
    run = Mock()
    monkeypatch.setattr(safe_zone_d2, "_run_hardware", run)
    monkeypatch.setattr(sys, "argv", ["rescue-vision-safe-zone-d2", "--team-color", "blue",
                                    "--local-preview", *args])
    safe_zone_d2.main()
    assert run.call_args.args == (Path("configs/runtime.match.yaml"),)
    assert run.call_args.kwargs["safe_zone_d2"] is True
    assert run.call_args.kwargs["safe_zone_d2_exit_distance_m"] == distance_m
    assert run.call_args.kwargs["team_color"] == "blue"
    assert run.call_args.kwargs["local_preview"]


@pytest.mark.parametrize("entry,expect_check", [("match", True), ("safe_zone_d2", True), ("grab_transport", False)])
def test_d2_retry_is_wired_into_shared_near_detector(monkeypatch, entry, expect_check):
    config = load_runtime_config("configs/runtime.match.yaml")
    config = replace(config, match=replace(config.match, safe_zone_d2_retry=SafeZoneD2RetryConfig(enabled=True)))
    monkeypatch.setattr(config_module, "load_runtime_config", lambda _: config)

    class DetectorReached(RuntimeError):
        pass

    def detector(self, profile_path, image_size, empty_reference, *, d2_delivery_check):
        assert d2_delivery_check is expect_check
        assert image_size == config.near_camera.image_size
        raise DetectorReached

    monkeypatch.setattr(type(config.near_detection), "detector", detector)
    with pytest.raises(DetectorReached):
        match_runtime._run_hardware(
            Path("configs/runtime.match.yaml"),
            safe_zone_d2=entry == "safe_zone_d2",
            sequence_factory=MatchSequence.from_app_config if entry == "grab_transport" else None,
            observers_enabled=False,
        )


@pytest.mark.parametrize("distance_m", [0.0, 2.0, float("nan")])
def test_d2_rejects_invalid_or_full_match_exit_distance(distance_m):
    config = load_runtime_config("configs/runtime.match.yaml")
    config = replace(config, match=replace(config.match, safe_zone_exit_distance_m=2.0))
    with pytest.raises(ValueError, match="positive and shorter than"):
        MatchSequence.for_safe_zone_d2(config, exit_distance_m=distance_m)
