from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import SupplyConfirmationWindow, usable_half_clamped_targets
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.geometry.types import GroundPoint, RawPixel
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception.near_camera import NearCameraDetector, NearGripperTip
from test_gripper_width_sequence import motion_sample
from test_half_clamped_cargo import flow_with_half, half_observation
from test_match import observation, snapshot
from test_near_gripper_control import B, G, O, near


@pytest.mark.parametrize("kind,label", [(G, 1), (O, 3), (B, 4)])
def test_detector_reports_endpoint_support_separately_from_strict_crossing(monkeypatch, kind, label):
    labels = np.zeros((616, 820), np.uint8)
    labels[260:370, 478:560] = label
    image = np.full((616, 820, 3), 245, np.uint8)
    profile = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    no_seams = np.zeros_like(labels)

    def detect(right_u, tolerance):
        def measured(*args, left, **kwargs):
            return NearGripperTip(RawPixel(350 if left else right_u, 300), .9, ()), None, None

        monkeypatch.setattr("rescue_vision.perception.near_camera._gripper_tip", measured)
        detector = NearCameraDetector(replace(profile, half_clamp_endpoint_tolerance_px=tolerance),
                                      segment=lambda image: (labels, no_seams))
        return detector.detect(CameraFrame(1, 0, image))

    assert usable_half_clamped_targets(detect(480, 0))[0].appearance_class is kind
    for tolerance, expected in [(0, False), (2, False), (4, True)]:
        result = detect(475, tolerance)
        target, = result.targets
        assert target.appearance_class is kind
        assert target.near_half_clamp_endpoint is expected
        assert not usable_half_clamped_targets(result)


@pytest.mark.parametrize("value", [-1, float("inf"), True, "4"])
def test_profile_rejects_invalid_endpoint_tolerance(tmp_path, value):
    profile = Path("configs/near_camera.white_board.yaml")
    values = yaml.safe_load(profile.read_text())
    path = tmp_path / profile.name
    del values["half_clamp_endpoint_tolerance_px"]
    path.write_text(yaml.safe_dump(values))
    assert load_near_camera_detector_config(path).half_clamp_endpoint_tolerance_px == 4
    values["half_clamp_endpoint_tolerance_px"] = value
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="half_clamp_endpoint_tolerance_px"):
        load_near_camera_detector_config(path)


@pytest.mark.parametrize("kind", [O, G])
@pytest.mark.parametrize("poll,delay,period", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("interruption", ["jitter", "weak_tip", "expired", "enclosed", "outside", "old",
                                          "danger", "invalid_motion", "moving"])
def test_confirmed_forward_rechecks_the_same_half_clamp(
    kind, poll, delay, period, interruption,
):
    flow = flow_with_half()
    flow.config = replace(flow.config, green_max_age_ms=1600)
    flow._transport_target_classes = (kind,)
    flow._near_field_pickup._near_interval_ns = period * 1_000_000
    flow._near_supply_confirmation = SupplyConfirmationWindow(3, 5) if kind is G else None
    first_capture = 200
    confirmed_ms = first_capture + 5 * period + delay
    jitter_ms = confirmed_ms + period
    next_result_ms = jitter_ms + period
    latest = None
    first_pulse_ms = None
    cancelled = False
    motion_resumes = interruption not in {"invalid_motion", "moving"}
    deadline_ns = None
    for ms in range(100, next_result_ms + 351, poll):
        if ms % 10 == 0:
            flags = SensorFlags.IMU_VALID if interruption == "invalid_motion" and ms >= jitter_ms else None
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000, flags=flags,
                gyro=300_000 if not motion_resumes or ms < jitter_ms + 20 else 0))
        capture = ms - delay
        if capture >= first_capture and (capture - first_capture) % period == 0:
            frame_index = (capture - first_capture) // period
            latest = half_observation(ms, (), kind, capture_ms=capture)
            target = latest.targets[0]
            if frame_index < 3 or ms == jitter_ms:
                target = replace(target, half_clamped=False, near_half_clamp_endpoint=True)
            if ms == jitter_ms and interruption in {"weak_tip", "expired"}:
                target = replace(target, near_half_clamp_endpoint=False, tip_front_fraction=None,
                                 tip_rear_fraction=None)
                latest = replace(latest, quality=("right_tip_weak_edge",))
            if ms == jitter_ms and interruption == "enclosed":
                target = replace(near(ms, (kind,)).targets[0], tip_front_fraction=0., tip_rear_fraction=1.)
            if ms == jitter_ms and interruption == "outside":
                target = replace(target, center=RawPixel(790, 400), rotated_box=())
            if ms == jitter_ms and interruption == "old":
                latest = replace(latest, captured_timestamp_ns=(capture - 2 * period) * 1_000_000)
                target = replace(target, near_half_clamp_endpoint=False, tip_front_fraction=0., tip_rear_fraction=1.)
            if ms >= next_result_ms and interruption == "expired":
                if cancelled:
                    target = replace(target, half_clamped=False, near_half_clamp_endpoint=True)
                else:
                    target = replace(target, half_clamped=False, tip_front_fraction=None, tip_rear_fraction=None)
                    latest = replace(latest, quality=("right_tip_weak_edge",))
            outside = near(ms, (B,), enclosed=False, inside=False).targets if frame_index % 2 else ()
            latest = replace(latest, targets=(target, *outside))
        main = None
        if interruption == "danger" and ms >= jitter_ms:
            main = snapshot(ms, ms * 1_000_000,
                            observation(ms, ms * 1_000_000, GroundPoint(155, 0), target_class=B))
        decision = flow.step(ms * 1_000_000, perception=main, near_observation=latest,
                             heading_rad=0., cumulative_distance_m=0.)
        if cancelled:
            assert decision.state is not MatchState.NEAR_CARGO_ADJUST
            continue
        if ms < confirmed_ms:
            assert decision.state is not MatchState.NEAR_CARGO_ADJUST
        elif ms == confirmed_ms:
            assert decision.state is MatchState.NEAR_CARGO_ADJUST
            deadline_ns = flow._near_adjust_deadline_ns
        if ms >= confirmed_ms:
            assert flow._near_adjust_deadline_ns == deadline_ns
            if decision.state is MatchState.NEAR_CARGO_ADJUST and decision.linear_velocity_m_s > 0:
                first_pulse_ms = ms
                break
            if decision.state is not MatchState.NEAR_CARGO_ADJUST:
                cancelled = True
                if interruption == "expired":
                    assert "half_geometry_recheck_expired" in decision.reason
                    continue
                elif interruption == "danger":
                    assert "blue_arm_sweep" in decision.reason
                break
            if ms < jitter_ms + 20 or interruption in {"invalid_motion", "moving"}:
                assert decision.gripper_posture is GripperPosture.CLOSED
    if interruption in {"jitter", "old", "weak_tip"}:
        earliest = next_result_ms if interruption == "weak_tip" else jitter_ms + 20
        assert first_pulse_ms is not None and earliest <= first_pulse_ms <= earliest + 150
    else:
        assert first_pulse_ms is None
        assert cancelled is (interruption not in {"invalid_motion", "moving"})


@pytest.mark.parametrize("same_body", [True, False])
def test_endpoint_tolerance_can_continue_confirmed_blue_retreat_after_reclosure(same_body):
    flow = flow_with_half()
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase = "verify"
    flow._near_adjust_phase_ns = 500_000_000
    flow._near_adjust_distance_m = -.06
    flow._near_adjust_deadline_ns = 2_000_000_000
    flow._near_adjust_observation = half_observation(200, (G,), B)
    latest = half_observation(900, (G,), B, capture_ms=600)
    blue = replace(latest.targets[-1], half_clamped=False, near_half_clamp_endpoint=True)
    if not same_body:
        blue = replace(blue, center=RawPixel(790, 400), rotated_box=(), closed_overlap_fraction=0.)
    for ms in range(850, 1011, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms >= 900:
            decision = flow.step(ms * 1_000_000, perception=None,
                near_observation=replace(latest, targets=(latest.targets[0], blue)),
                heading_rad=0., cumulative_distance_m=0.)
    if same_body:
        assert decision.state is MatchState.NEAR_CARGO_ADJUST
        assert decision.linear_velocity_m_s == -.1
        assert flow._near_adjust_deadline_ns == 2_000_000_000
    else:
        assert decision.state is not MatchState.NEAR_CARGO_ADJUST
        assert decision.linear_velocity_m_s >= 0
