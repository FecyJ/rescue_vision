"""Misgrasp first retains cargo, retreats and consumes a stopped near capture."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample
from test_match_near_field import _sequence
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("distance_m,speed_m_s", [(.04, .08), (.09, .15)])
@pytest.mark.parametrize("speed_gate", [.02, .5])
@pytest.mark.parametrize("initial,actual,transports", [
    ((O, G), (O,), 1), ((G, B), (G,), 1),
    ((G, G, G, K), (G, K), 1), ((G, G), (G,), 0),
])
def test_retreat_rechecks_new_stopped_capture_and_continues(
        poll_ms, delay_ms, period_ms, distance_m, speed_m_s, speed_gate, initial, actual, transports):
    flow = _sequence(transports=transports)
    flow.config = replace(flow.config, green_max_age_ms=1800,
        near_detection_max_wheel_speed_m_s=speed_gate,
        misgrasp_recheck_distance_m=distance_m, misgrasp_recheck_speed_m_s=speed_m_s)
    flow._started = True
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    flow._safe_zone_phase = "align_d1_line"
    flow._transport_target_classes = (O,) if O in initial else (G,)
    distance = speed = 0.0
    started = closed = verified = None
    latest = None
    phase_floor = None
    for ms in range(poll_ms, 8000, poll_ms):
        now = ms * 1_000_000
        distance += speed * poll_ms / 1000
        flow.observe_grasp_motion(motion_sample(now, count=10000 + round(distance * 10000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            classes = actual if verified is not None and capture > verified else initial
            latest = near(ms, classes, capture_ms=capture)
        decision = flow.step(now, perception=None, near_observation=latest,
            heading_rad=0, cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        speed = decision.linear_velocity_m_s
        if flow._misgrasp_recheck_phase != "idle":
            started = started or ms
            if flow._misgrasp_recheck_phase in {"close", "verify"}:
                closed = closed or ms
                assert decision.gripper_posture is GripperPosture.CLOSED
                assert decision.gripper_angles_deg is None
                assert speed == 0
                assert flow._stationary_motion.stationary_since(now) is not None
                assert -distance == pytest.approx(distance_m, abs=.004)
            else:
                assert decision.gripper_angles_deg == (45, 135)
            assert speed <= 0 and abs(speed) <= speed_m_s + 1e-9
            if flow._misgrasp_recheck_phase == "verify":
                verified = verified or ms
                assert ms - closed >= flow._gripper_full_travel_time_ns / 1e6
                phase_floor = phase_floor or flow._misgrasp_recheck_phase_ns
                assert flow._misgrasp_recheck_phase_ns == phase_floor
                assert speed == 0
                assert flow._stationary_motion.stationary_since(now) is not None
        elif started is not None:
            assert decision.reason == "misgrasp_recheck_legal_continue", decision
            assert decision.gripper_posture is GripperPosture.CLOSED
            assert flow._transport_target_classes == actual
            assert flow.carried_target_count == len(actual)
            assert latest.captured_timestamp_ns > phase_floor
            assert not flow._misgrasp_breakup_active
            assert -distance == pytest.approx(distance_m, abs=.004)
            assert ms - verified <= delay_ms + 2 * period_ms + poll_ms
            return
    pytest.fail(f"No recovery: {decision}, phase={flow._misgrasp_recheck_phase}")


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_retreat_closes_without_new_image_and_rejects_capture_during_closure(poll_ms):
    flow = _sequence(transports=1)
    flow._started = True
    flow._transport_target_classes = (O,)
    flow._latest_heading_rad = 0
    flow._begin_misgrasp_recovery(100_000_000, "near_cargo_injured_mixed_or_multiple")
    flow._misgrasp_recheck_phase = "move"
    flow._misgrasp_recheck_base_m = 0
    for ms in range(400, 501, poll_ms):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    decision = flow.step(500_000_000, perception=None, heading_rad=0,
        cumulative_distance_m=-flow.config.misgrasp_recheck_distance_m)
    assert flow._latest_near_observation is None
    assert flow._misgrasp_recheck_phase == "close"
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.gripper_angles_deg is None
    assert decision.linear_velocity_m_s == 0
    close_until = 500_000_000 + flow._gripper_full_travel_time_ns
    assert flow._near_gripper_closed_floor_ns == close_until
    deadline = flow._misgrasp_recheck_deadline_ns
    during_closure = near(600, (O,), capture_ms=510)
    for ms in range(500 + poll_ms, 651, poll_ms):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        decision = flow.step(ms * 1_000_000, perception=None,
            near_observation=during_closure if ms >= 600 else None,
            heading_rad=0, cumulative_distance_m=-flow.config.misgrasp_recheck_distance_m)
        assert flow._misgrasp_recheck_deadline_ns == deadline
        assert flow._misgrasp_recheck_phase == ("close" if ms < 600 else "verify")
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert decision.gripper_angles_deg is None
        assert decision.linear_velocity_m_s == 0
    decision = flow.step(660_000_000, perception=None,
        near_observation=near(660, (O,), capture_ms=610),
        heading_rad=0, cumulative_distance_m=-flow.config.misgrasp_recheck_distance_m)
    assert decision.reason == "misgrasp_recheck_legal_continue"


def verifying_flow():
    flow = _sequence(transports=1)
    flow._started = True
    flow._transport_target_classes = (O,)
    flow._safe_zone_phase = "align_d1_line"
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    flow._begin_misgrasp_recovery(100_000_000, "near_cargo_injured_mixed_or_multiple")
    flow._misgrasp_recheck_phase = "verify"
    flow._misgrasp_recheck_phase_ns = 500_000_000
    flow._misgrasp_recheck_deadline_ns = 2_000_000_000
    return flow


@pytest.mark.parametrize("risk", ["old", "moving", "invalid", "missing"])
def test_recheck_rejects_old_or_unstopped_evidence_and_has_fixed_timeout(risk):
    flow = verifying_flow()
    for ms in range(510, 601, 10):
        sample = motion_sample(ms * 1_000_000, gyro=300000 if risk == "moving" else 0)
        if risk == "invalid":
            sample = replace(sample, sensor_flags=SensorFlags(0))
        flow.observe_grasp_motion(sample)
    latest = None if risk == "missing" else near(600, (O,), capture_ms=450 if risk == "old" else 600)
    decision = flow.step(600_000_000, perception=None, near_observation=latest,
        heading_rad=0, cumulative_distance_m=0)
    assert flow._misgrasp_recheck_phase == "verify"
    assert decision.linear_velocity_m_s == 0
    deadline = flow._misgrasp_recheck_deadline_ns
    decision = flow.step(deadline, perception=None, heading_rad=0, cumulative_distance_m=0)
    assert "recheck_failed=timeout" in decision.reason
    assert decision.gripper_posture is GripperPosture.OPEN
    assert decision.gripper_angles_deg is None
    assert flow._misgrasp_recheck_phase == "idle"


def test_still_illegal_goes_directly_to_full_release_without_restarting_recheck():
    flow = verifying_flow()
    for ms in range(510, 601, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    decision = flow.step(600_000_000, perception=None, near_observation=near(600, (O, B)),
        heading_rad=0, cumulative_distance_m=0)
    assert "recheck_failed=near_cargo_blue_danger" in decision.reason
    assert flow._misgrasp_recheck_phase == "idle"
    assert decision.gripper_angles_deg is None
    assert flow._misgrasp_breakup_requested


def test_recheck_counts_three_distinct_empty_frames_before_reselecting():
    flow = verifying_flow()
    for ms in range(510, 701, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        capture = 600 if ms < 650 else 650 if ms < 700 else 700
        latest = near(ms, (), capture_ms=capture) if ms >= 600 else None
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
            heading_rad=0, cumulative_distance_m=0)
        if ms < 700:
            assert flow._misgrasp_recheck_phase == "verify"
    assert flow._misgrasp_recheck_phase == "idle"
    assert flow.carried_target_count == 0
    assert "near_closed_cargo_empty" in decision.reason


def test_retreat_blocked_by_current_boundary_falls_back_without_moving():
    flow = verifying_flow()
    flow._misgrasp_recheck_phase = "stop"
    flow._misgrasp_recheck_phase_ns = 100_000_000
    for ms in range(510, 601, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    flow._near_field_segment_clear = lambda *args, **kwargs: False
    decision = flow.step(600_000_000, perception=None, heading_rad=0, cumulative_distance_m=0)
    assert "recheck_failed=path_blocked" in decision.reason
    assert decision.gripper_angles_deg is None
    assert decision.linear_velocity_m_s == 0


@pytest.mark.parametrize("overshoot", [False, True])
def test_retreat_does_not_move_on_invalid_telemetry_or_reverse_after_overshoot(overshoot):
    flow = verifying_flow()
    flow._misgrasp_recheck_phase = "move"
    flow._misgrasp_recheck_base_m = 0
    flow._misgrasp_heading_rad = 0
    for ms in range(510, 601, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
            gyro=300000 if overshoot else 0,
            flags=None if overshoot else SensorFlags(0)))
    decision = flow.step(600_000_000, perception=None, heading_rad=0,
        cumulative_distance_m=-.08 if overshoot else -.01)
    assert decision.linear_velocity_m_s == 0
    assert flow._misgrasp_recheck_phase == "move"
    assert decision.gripper_angles_deg == (45, 135)


@pytest.mark.parametrize("invalid", ["moving", "invalid", "duplicate"])
def test_initial_brake_micro_opens_but_does_not_retreat_without_real_stop(invalid):
    flow = _sequence(transports=1)
    flow._begin_misgrasp_recovery(100_000_000, "near_cargo_blue_danger")
    for ms in range(110, 301, 10):
        sample = motion_sample(ms * 1_000_000, gyro=300000 if invalid == "moving" else 0)
        if invalid == "invalid":
            sample = replace(sample, sensor_flags=SensorFlags(0))
        if invalid == "duplicate":
            sample = replace(sample, sample_timestamp_us=100000)
        flow.observe_grasp_motion(sample)
        decision = flow._step_misgrasp_recovery(ms * 1_000_000, 0)
        assert decision.linear_velocity_m_s == 0
        assert decision.gripper_angles_deg == (45, 135)
        assert flow._misgrasp_recheck_phase == "stop"


@pytest.mark.parametrize("key", ["misgrasp_recheck_distance_m", "misgrasp_recheck_speed_m_s"])
@pytest.mark.parametrize("value", [None, .12, 0, -1, True, float("nan"), float("inf")])
def test_retaining_retreat_yaml_defaults_overrides_and_validation(tmp_path, key, value):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    if value is None:
        raw["match"].pop(key)
    else:
        raw["match"][key] = value
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    if value is None or value == .12:
        config = load_runtime_config(path)
        expected = (.06 if key.endswith("distance_m") else .10) if value is None else value
        assert getattr(config.match, key) == expected
        assert getattr(config.build_match_sequence().config, key) == expected
        assert config.build_match_sequence()._near_adjust_half_open_angles_deg == (config.motion.gripper.transport_left_angle_deg, config.motion.gripper.transport_right_angle_deg)
    else:
        with pytest.raises(ValueError, match=key):
            load_runtime_config(path)
