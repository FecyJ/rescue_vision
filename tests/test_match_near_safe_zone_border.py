from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupResult, GripperWidthPickupState
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.supply_entry import SupplyEntryWindow, SupplyOverloadCount
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.perception.near_camera import NearCameraDetector
from test_gripper_width_sequence import motion_sample
from test_half_clamped_cargo import half_observation
from test_match_d2_cargo import delivery_sequence
from test_misgrasp_retaining_recheck import verifying_flow
from test_near_camera_detection import PROFILE, color
from test_near_gripper_control import B, G, O, near


@pytest.mark.parametrize("mode", ["hsv", "model"])
def test_near_detector_reports_same_frame_border_separately_from_cargo(mode):
    profile = load_near_camera_detector_config(PROFILE)
    height, width = profile.image_size[::-1]
    raw = np.full((height, width, 3), 245, np.uint8)
    blue = np.s_[330:490, 340:470]
    raw[blue] = color(105)
    raw[:120] = color(151)  # 紫色出发区
    labels = np.zeros((height, width), np.uint8)
    labels[blue] = 4
    seam = np.zeros_like(labels, dtype=np.float32)
    segment = (lambda _raw: (labels, seam)) if mode == "model" else None
    detector = NearCameraDetector(profile, segment=segment)
    bare = detector.detect(CameraFrame(1, 100, raw))
    assert not bare.safe_zone_border_visible
    assert bare.present_classes == {B}

    raw = raw.copy()
    raw[135:580, -9:] = color(127, 170, 135)
    bordered = detector.detect(CameraFrame(2, 200, raw))
    assert bordered.safe_zone_border_visible
    assert bordered.present_classes == {B}
    assert (bordered.frame_sequence, bordered.captured_timestamp_ns) == (2, 200)


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("expected", [MatchState.MISGRASP_OPEN, MatchState.NEAR_CARGO_ADJUST])
def test_transport_keeps_moving_with_delayed_border_frames_and_recovers_on_clear(
        poll_ms, delay_ms, period_ms, expected):
    flow = delivery_sequence()
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    flow._safe_zone_phase = "align_d1_line"
    flow._greedy_scan_attempted = True
    d1 = flow._safe_zone_d1_target()
    flow._fallback_field_position = FieldPoint(d1.x, d1.y - 800)
    heading = math.pi / 2
    distance, speed = 0.0, 0.0
    latest = None
    moved_with_border = False
    start_ms = delay_ms + period_ms
    clear_ms = start_ms + 5 * period_ms
    for ms in range(0, clear_ms + poll_ms, poll_ms):
        now = ms * 1_000_000
        distance += speed * poll_ms / 1000
        flow.observe_grasp_motion(motion_sample(now, count=10_000 + round(distance * 10_000)))
        if ms >= start_ms and (ms - start_ms) % period_ms == 0:
            capture = ms - delay_ms
            index = (ms - start_ms) // period_ms
            observed = (near(ms, (G, B), capture_ms=capture) if expected is MatchState.MISGRASP_OPEN
                        else half_observation(ms, (G,), B, capture_ms=capture))
            if index % 2:
                outside = near(ms, (O,), inside=False, enclosed=False, capture_ms=capture)
                observed = replace(observed, targets=observed.targets + outside.targets)
            latest = replace(observed, safe_zone_border_visible=ms < clear_ms)
        # An older, unflagged result cannot restore the cargo checks.
        observation = (near(ms, (G, B), capture_ms=1) if ms == start_ms + poll_ms else latest)
        decision = flow.step(now, perception=None, near_observation=observation,
                             heading_rad=heading, cumulative_distance_m=distance,
                             left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        if ms == clear_ms:
            assert decision.state is expected, decision.reason
            break
        assert decision.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD}
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert flow.carried_target_classes == (G,)
        if latest is not None:
            assert flow._latest_near_observation is latest
            assert "check_phase=disabled_by_safe_zone_border" in flow.near_cargo_diagnostic(now)
            moved_with_border |= decision.linear_velocity_m_s > 0.0
        speed = min(0.15, decision.linear_velocity_m_s)
    assert moved_with_border


def test_post_close_border_frame_hands_off_planned_load():
    flow = delivery_sequence()
    flow.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
    flow._safe_zone_phase = "idle"
    flow._transport_target_classes = ()
    pickup = flow._near_field_pickup
    assert pickup is not None
    pickup.state = GripperWidthPickupState.VERIFY_CARGO
    pickup._near_capture_floor_ns = 200_000_000
    pickup.result = GripperWidthPickupResult((1,), (G.value,), 100_000_000, pickup.closed_angles)
    observation = replace(near(550, (G, B), capture_ms=250), safe_zone_border_visible=True)
    decision = flow.step(550_000_000, perception=None, near_observation=observation,
                         heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is MatchState.TRANSPORT_GREEDY_SCAN, decision.reason
    assert decision.linear_velocity_m_s == 0.0
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert flow.carried_target_classes == (G,)
    assert not pickup.result.capture_confirmed


def test_border_excludes_near_overload_and_votes_but_preserves_far_overload():
    flow = delivery_sequence()
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    flow._safe_zone_phase = "align_d1_line"
    window = SupplyOverloadCount(SupplyEntryWindow(0, (), close_command_ns=1), 0,
                                 closed_counts=(4, 0))
    flow._supply_overload = window
    assert flow._supply_overload_reason(300_000_000) is not None
    for ms in (500, 750, 1000, 1250, 1500, 1750):
        observation = replace(near(ms, (), capture_ms=ms - 300), safe_zone_border_visible=True)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=observation,
                             heading_rad=0.0, cumulative_distance_m=0.0)
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert flow.carried_target_classes == (G,)
    assert not flow._near_supply_confirmation.frames
    assert flow._supply_overload_reason(1_750_000_000) is None

    window.far_entries.update({1, 2, 3, 4})
    assert flow._supply_overload_reason(1_750_000_000) == "near_cargo_capacity_exceeded:4>3:entry_count"


@pytest.mark.parametrize("recovery", [MatchState.MISGRASP_OPEN, MatchState.NEAR_CARGO_ADJUST])
def test_border_during_recheck_resumes_transport_with_closed_gripper(recovery):
    flow = verifying_flow()
    if recovery is MatchState.NEAR_CARGO_ADJUST:
        flow.state = recovery
        flow._near_adjust_phase = "verify"
        flow._near_adjust_phase_ns = 500_000_000
        flow._near_adjust_deadline_ns = 2_000_000_000
    observation = replace(near(950, (O, B), capture_ms=650), safe_zone_border_visible=True)
    decision = flow.step(950_000_000, perception=None, near_observation=observation,
                         heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.reason.endswith("skipped_safe_zone_border"), decision.reason
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert flow.carried_target_classes == (O,)
