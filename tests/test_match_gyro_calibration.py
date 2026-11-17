from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.match import MatchSequence
from rescue_vision.config import load_runtime_config
from rescue_vision.motion.gyro_calibration import GyroZCalibration
from rescue_vision.motion.gyro_verification import verify_runtime_gyro
from rescue_vision.motion.heading import HeadingTracker
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.motion.stationary import StationaryMotionEvidence
from rescue_vision.motion.wheel_feedback import WheelFeedbackWindow
from test_gripper_width_sequence import motion_sample, sequence


@pytest.mark.parametrize("sign", [-1, 1])
def test_bias_is_removed_once_and_small_real_turn_survives_noise(sign):
    calibration = GyroZCalibration(-.2, .01)
    heading = HeadingTracker(.001, .001, .2, sign, .16, gyro_calibration=calibration)
    wheels = WheelFeedbackWindow(.001, .001, 160_000_000, gyro_calibration=calibration)
    total = 0.
    for ms in range(0, 1001, 10):
        sample = motion_sample(ms * 1_000_000, gyro=-198_000)
        total += heading.observe(sample).delta_rad
        wheels.observe(sample)
    assert total == pytest.approx(sign * .002)
    assert wheels.angular_velocity_rad_s(1_000_000_000, wheel_track_m=.2, gyro_z_sign=sign) == pytest.approx(sign * .002)
    assert sample.gyro_z_urad_s == -198_000


def test_noise_allows_stopped_entry_but_motion_and_invalid_data_still_reject():
    evidence = StationaryMotionEvidence(
        max_gap_ns=250_000_000, max_gyro_rad_s=.03, exit_gyro_rad_s=.06,
        gyro_calibration=GyroZCalibration(.2, .001),
    )
    for ms in (0, 10):
        evidence.observe(motion_sample(ms * 1_000_000, gyro=232_000))
    assert evidence.stationary_since(10_000_000) == 10_000_000
    evidence.observe(motion_sample(20_000_000, gyro=200_000, flags=SensorFlags(12)))
    assert evidence.stationary_since(20_000_000) is None
    evidence.observe(motion_sample(30_000_000, gyro=400_000))
    assert evidence.since_ns is None
    assert evidence.invalid_reason == "rotation"
    for ms in (40, 50, 60):
        evidence.observe(motion_sample(ms * 1_000_000, gyro=200_000))
    evidence.observe(motion_sample(70_000_000, count=10, gyro=200_000))
    assert evidence.stationary_since(70_000_000) is None
    assert evidence.stationary_since(400_000_000) is None


def test_match_factory_uses_motion_calibration_and_start_pose_independently_of_fusion():
    config = load_runtime_config("configs/runtime.match.yaml")
    calibration = GyroZCalibration(.2, .001)
    config = replace(config, motion=replace(config.motion,
        odometry=replace(config.motion.odometry, gyro_calibration=calibration)))
    # Distinct fusion parameters must have no effect on the formal motion path.
    config = replace(config, localization=replace(config.localization,
        fusion=replace(config.localization.fusion,
            initial_pose=replace(config.localization.fusion.initial_pose, heading_rad=1.2),
            imu_frame_calibration=replace(config.localization.fusion.imu_frame_calibration,
                gyro_bias_rad_s=(0, 0, 10)), gyro_noise_std_rad_s=2)))
    flow = MatchSequence.from_app_config(config)
    assert flow.estimated_field_position == config.match.start_pose(config.match.start_area).pose.position
    assert flow._stationary_motion.gyro_calibration is calibration
    assert flow._near_field_pickup.motion_evidence is flow._stationary_motion
    for ms in (0, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000, gyro=202_000))
    feedback = flow._noncontact_feedback(10_000_000, 0.)
    assert feedback.angular_velocity_rad_s == pytest.approx(-.002)
    assert flow.grasp_stationary_since_ns(10_000_000) == 10_000_000
    # Invalid raw gyro zeros must not turn into a fictitious -bias rate.
    flow._latest_speed_feedback = (0., .02)
    flow.observe_grasp_motion(motion_sample(20_000_000, gyro=0, flags=SensorFlags(12)))
    assert flow._noncontact_feedback(20_000_000, 0.).angular_velocity_rad_s == pytest.approx(.02 / flow._motion_wheel_track_m)
    assert flow._stationary_motion.stationary_since(20_000_000) is None


def test_runtime_verifier_uses_saved_bias_but_keeps_raw_statistics():
    config = load_runtime_config("configs/runtime.match.yaml")
    samples = [motion_sample(ms * 1_000_000, gyro=200_000) for ms in range(0, 1001, 10)]
    report = verify_runtime_gyro(samples, config.motion.odometry.build_calibration(),
        wheel_track_m=.235, max_sample_gap_s=.16, gyro_calibration=GyroZCalibration(.2, .001))
    assert report["runtime_heading_deg"] == 0
    assert report["configured_mean_yaw_rate_deg_s"] == pytest.approx(0, abs=1e-12)
    assert report["gyro_mean_rad_s_sensor_frame"][2] == pytest.approx(.2)


@pytest.mark.parametrize("field,value", [
    ("gyro_z_bias_rad_s", float("nan")), ("gyro_z_bias_rad_s", True),
    ("gyro_z_noise_std_rad_s", -.1), ("gyro_z_noise_std_rad_s", float("inf")),
])
def test_invalid_motion_gyro_calibration_names_config_value(tmp_path, field, value):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["motion"]["odometry"][field] = value
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"motion.odometry.{field}"):
        load_runtime_config(path)


def test_mounting_flip_does_not_put_matrix_polarity_in_raw_z_recommendation():
    from manual_tests.imu_static_calibration import (
        RotationPhase, RotationObservation,
        analyze_rotation_phase, combine_rotation_reports,
    )
    phase = RotationPhase(1, 0, 0, 0, 1000, .033, .033, .235,
        observations=[RotationObservation(0, 0, (0, 0, -.5)),
                      RotationObservation(100_000, .05, (0, 0, -.5))])
    result = analyze_rotation_phase(phase,
        sensor_to_robot_rotation=((1., 0., 0.), (0., -1., 0.), (0., 0., -1.)),
        gyro_bias_rad_s_sensor_frame=(0., 0., 0.))
    report = combine_rotation_reports([result])
    assert report["gyro_z_sign"] == 1
    assert report["sensor_z_gyro_z_sign"] == -1
    assert report["sensor_z_sign_consistent"]


def test_near_turn_braking_uses_corrected_angular_rate(monkeypatch):
    from rescue_vision.app import gripper_width_sequence
    from test_near_field_grasp import selector, target

    pickup = sequence(gyro_calibration=GyroZCalibration(.2, .001))
    pickup._alignment_plan = selector().select((target(y=100),)).plan
    assert pickup._alignment_plan is not None
    pickup._alignment_start_heading_rad = 0.
    pickup._alignment_budget_rad = .5
    pickup.observe_motion(motion_sample(0, gyro=250_000))
    measured = []

    def speed_limit(remaining, rate, deceleration, delay):
        measured.append(rate)
        return .1

    monkeypatch.setattr(gripper_width_sequence, "angular_speed_limit_rad_s", speed_limit)
    pickup._angular(0)
    assert measured == pytest.approx([.05])


def test_encoder_gap_yaw_does_not_receive_gyro_bias_correction():
    heading = HeadingTracker(.001, .001, .2, -1, .16,
        gyro_calibration=GyroZCalibration(.2, .001))
    heading.observe(motion_sample(0, gyro=200_000))
    sample = replace(motion_sample(10_000_000, flags=SensorFlags(12)),
        left_encoder_count=-10, right_encoder_count=10)
    result = heading.observe(sample)
    assert result.source == "encoder"
    assert result.delta_rad == pytest.approx(.1)
    assert heading.observe(sample).delta_rad == 0


def test_hardware_runtime_injects_same_gyro_calibration(monkeypatch, tmp_path):
    from test_match_actions import test_hardware_entry_reaches_control_without_building_fusion
    from rescue_vision.app import match_runtime

    calibration = GyroZCalibration(.2, .001)
    original = match_runtime.HeadingTracker
    trackers = []

    def build_tracker(*args, **kwargs):
        tracker = original(*args, **kwargs)
        trackers.append(tracker)
        return tracker

    monkeypatch.setattr(match_runtime, "HeadingTracker", build_tracker)
    test_hardware_entry_reaches_control_without_building_fusion(
        monkeypatch, tmp_path, failure_phase=None, capture_enabled=False,
        near_capture_enabled=False, raw_capture_enabled=False, raw_before_start=False,
        near_preview_mode=None, raw_inference_enabled=False, gyro_calibration=calibration,
    )
    assert len(trackers) == 1
    assert trackers[0].gyro_calibration is calibration
