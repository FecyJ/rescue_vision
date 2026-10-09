"""Wheel-angle twist with fast polling, delayed vision and measured stop evidence."""
from __future__ import annotations

import math
from pathlib import Path
from collections import deque
from dataclasses import replace

import pytest

from rescue_vision.app.match import MatchSequence, MatchState
from rescue_vision.app.twist import TwistSession, maybe_begin_twist, step_twist
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.mission import SafetySignals
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import TargetClass
from test_gripper_width_sequence import motion_sample
from test_match import observation, runtime_config, snapshot
from test_match_near_field import _sequence


def sequence():
    seq = _sequence(transports=1, config=runtime_config(twist_enabled=True,
        green_max_age_ms=1800, action_settle_time_s=0))
    seq._started = True
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = "stopping_before_calibration"
    seq._fallback_field_position = FieldPoint(-150, 700)
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    seq._twist_wheel_radii_m = (.033, .035)
    seq._twist_speed_m_s = .25
    seq._motion_wheel_track_m = .235
    seq._latest_heading_rad = math.pi/2
    seq._latest_speed_feedback = (0, 0)
    seq._latest_cumulative_distance_m = 0
    seq.observe_wheel_odometry(left_distance_m=0, right_distance_m=0)
    for ms in range(0, 1001, 5):
        now = ms*1_000_000
        seq.observe_grasp_motion(motion_sample(now))
        seq._record_pose_history(now, math.pi/2, 0)
    return seq


def publish(seq, now=1_000_000_000, capture=600_000_000, point=GroundPoint(180, 0),
            target_class=TargetClass.BLACK_CORE):
    snap = snapshot(1, capture, observation(1, capture, point, target_class=target_class))
    snap = replace(snap, result_timestamp_ns=now, timing=None)
    seq._latest_perception = snap
    seq._update_tracker(now, snap)


@pytest.mark.parametrize("name", ["match", "match_nb", "cc", "strategy", "example"])
def test_twist_disabled_in_all_runtime_files(name):
    config = load_runtime_config(f"configs/runtime.{name}.yaml")
    assert not config.match.twist_enabled
    if name == "example":
        return
    seq = MatchSequence.from_app_config(config)
    assert seq._twist_wheel_radii_m == pytest.approx((
        config.motion.odometry.left_wheel_radius_mm/1000,
        config.motion.odometry.right_wheel_radius_mm/1000))
    assert seq._twist_speed_m_s == min(config.motion.max_linear_velocity_m_s,
        config.motion.max_wheel_velocity_m_s,
        config.motion.max_angular_velocity_rad_s*config.motion.wheel_track_m)


def test_twist_default_and_strict_boolean(tmp_path):
    assert not runtime_config().twist_enabled
    with pytest.raises(ValueError, match="twist_enabled.*'true'"):
        runtime_config(twist_enabled="true")
    source = Path("configs/runtime.example.yaml").read_text()
    path = tmp_path / "runtime.yaml"
    path.write_text(source.replace("twist_enabled: false", 'twist_enabled: "true"'))
    with pytest.raises(ValueError, match="twist_enabled"):
        load_runtime_config(path)
    path.write_text(source.replace('  twist_enabled: false  # D1 前方有物块时执行左1/右2/左1 rad；重启生效\n', ''))
    assert not load_runtime_config(path).match.twist_enabled


@pytest.mark.parametrize("phase,state", [
    ("searching_safe_zone_keypoints", MatchState.TRANSPORT_RELEASE),
    ("collecting_safe_zone_keys_closed", MatchState.TRANSPORT_RELEASE),
    ("align_d2_line", MatchState.TRANSPORT_ALIGN_RED_ZONE)])
def test_delayed_front_detection_can_trigger_during_d1_calibration(phase, state):
    seq = sequence()
    seq._safe_zone_phase = phase
    seq.state = state
    seq._safe_zone_calibration_deadline_ns = 7_000_000_000
    publish(seq)
    assert maybe_begin_twist(seq, 1_000_000_000)
    assert seq._safe_zone_calibration_deadline_ns == 7_000_000_000


@pytest.mark.parametrize("variant", ["match_nb", "cc", "strategy"])
def test_variants_dispatch_shared_twist(variant, monkeypatch):
    from rescue_vision.app.match_cc import MatchCCSequence
    from rescue_vision.app.match_nb import MatchNBSequence
    from rescue_vision.app.match_strategy import MatchSequence as StrategySequence
    classes = {"match_nb": MatchNBSequence, "cc": MatchCCSequence, "strategy": StrategySequence}
    if variant in {"cc", "strategy"}:
        from types import SimpleNamespace
        from rescue_vision.config import AppConfig
        from test_near_field_grasp import projector
        monkeypatch.setattr(AppConfig, "build_geometry", lambda _config:
                            SimpleNamespace(ground_projector=projector()))
    seq = classes[variant].from_app_config(load_runtime_config(f"configs/runtime.{variant}.yaml"))
    seq._started = True
    seq.state = MatchState.TWIST
    seq._twist = TwistSession(
        1_000_000_000, 600_000_000, 1_000_000_000)
    if variant == "strategy":
        seq._strategy_formal_phase = True
    seq.observe_wheel_odometry(left_distance_m=0, right_distance_m=0)
    assert seq._wheel_distances_m == (0, 0)
    d = seq.step(1_010_000_000, perception=None, heading_rad=math.pi/2,
                 cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert "twist_wait:critical_control_state_unavailable" in d.reason


@pytest.mark.parametrize("point,expected", [
    (GroundPoint(180, 0), True), (GroundPoint(180, 150), True),
    (GroundPoint(201, 0), False), (GroundPoint(-10, 0), False),
    (GroundPoint(100, 161), False)])
def test_front_trigger_uses_current_robot_geometry(point, expected):
    seq = sequence()
    publish(seq, point=point)
    assert (maybe_begin_twist(seq, 1_000_000_000) is not None) is expected


@pytest.mark.parametrize("phase", ["align_d1_line", "forward_d1_line", "forward_d2_line",
                                  "align_y_at_d2", "forward_final_closed"])
def test_twist_only_at_d1(phase):
    seq = sequence()
    publish(seq)
    seq._safe_zone_phase = phase
    assert maybe_begin_twist(seq, 1_000_000_000) is None


def test_disabled_stale_and_empty_frames_do_not_trigger():
    seq = sequence()
    publish(seq)
    seq.config = replace(seq.config, twist_enabled=False)
    assert maybe_begin_twist(seq, 1_000_000_000) is None
    seq.config = replace(seq.config, twist_enabled=True)
    assert maybe_begin_twist(seq, 3_000_000_000) is None
    seq._latest_perception = snapshot(2, 1_000_000_000)
    seq._update_tracker(1_000_000_000, seq._latest_perception)
    assert maybe_begin_twist(seq, 1_000_000_000) is None


@pytest.mark.parametrize("invalid", ["motion", "flags", "gap", "duplicate", "wheel_odometry"])
def test_initial_action_requires_real_control_and_stationary_evidence(invalid):
    seq = sequence()
    publish(seq)
    assert maybe_begin_twist(seq, 1_000_000_000)
    now = 1_010_000_000
    if invalid == "motion":
        seq.observe_grasp_motion(motion_sample(now, gyro=500_000))
        seq._latest_speed_feedback = (.1, 0)
    elif invalid == "flags":
        seq.observe_grasp_motion(motion_sample(now, flags=SensorFlags(0)))
    elif invalid == "gap":
        now = 2_000_000_000
    elif invalid == "duplicate":
        seq.observe_grasp_motion(replace(motion_sample(1_000_000_000), received_timestamp_ns=now))
    else:
        seq._wheel_distances_m = None
    d = step_twist(seq, now)
    assert d.linear_velocity_m_s == d.angular_velocity_rad_s == 0
    assert d.wheel_speeds_m_s is None
    assert "twist_wait:" in d.reason and "deadline_ns=" in d.reason


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5,300,250),(10,500,350),(5,600,400)])
def test_three_wheel_segments_finish_with_delayed_flickering_or_absent_vision(poll_ms, delay_ms, period_ms):
    seq = sequence()
    now = 1_000_000_000
    publish(seq, capture=now-delay_ms*1_000_000)
    assert maybe_begin_twist(seq, now)
    dt = poll_ms/1000
    distances = [0.0, 0.0]
    speeds = [0.0, 0.0]
    heading = math.pi/2
    cumulative = 0.0
    d = step_twist(seq, now)
    stages = []
    totals = []
    previous_index = 0
    pending = deque()
    frame = 1
    for elapsed in range(poll_ms, 6001, poll_ms):
        now = (1000+elapsed)*1_000_000
        requested = d.wheel_speeds_m_s or (0, 0)
        for wheel in (0, 1):
            speeds[wheel] += max(-dt, min(dt, requested[wheel]-speeds[wheel]))
            distances[wheel] += speeds[wheel]*dt
        angular = (speeds[1]-speeds[0])/.235
        heading += angular*dt
        cumulative += sum(speeds)/2*dt
        seq.observe_grasp_motion(replace(motion_sample(now, gyro=round(angular*1e6)),
            left_encoder_count=round(distances[0]*100000), right_encoder_count=round(distances[1]*100000)))
        seq.observe_wheel_odometry(left_distance_m=distances[0], right_distance_m=distances[1])
        # 外围目标闪烁，三段动作中不需要新的触发块/确认图。
        if elapsed % period_ms == 0:
            frame += 1
            obs = () if frame%2 else (observation(frame, now, GroundPoint(400, 250)),)
            pending.append((now+delay_ms*1_000_000, snapshot(frame, now, *obs)))
        if pending and pending[0][0] <= now:
            _, snap = pending.popleft()
            seq._latest_perception = replace(snap, result_timestamp_ns=now, timing=None)
            seq._update_tracker(now, seq._latest_perception)
        d = seq.step(now, perception=None, heading_rad=heading, cumulative_distance_m=cumulative,
            left_speed_feedback_m_s=speeds[0], right_speed_feedback_m_s=speeds[1])
        if d.wheel_speeds_m_s:
            left, right = d.wheel_speeds_m_s
            assert left == 0 or right == 0
            if left > 0 and (not stages or stages[-1] != "left"):
                stages.append("left")
            if right > 0 and (not stages or stages[-1] != "right"):
                stages.append("right")
        index = 3 if seq._twist is None else seq._twist.index
        if index != previous_index:
            totals.append(tuple(distances))
            previous_index = index
        if seq._twist is None:
            break
    assert "twist_complete" in d.reason, d.reason
    assert elapsed < 6000
    assert stages == ["left", "right", "left"]
    assert totals[0][0]/.033 == pytest.approx(1, abs=.06)
    assert (totals[1][1]-totals[0][1])/.035 == pytest.approx(2, abs=.06)
    assert (totals[2][0]-totals[1][0])/.033 == pytest.approx(1, abs=.06)
    assert seq.state is MatchState.TRANSPORT_RELEASE
    assert seq._safe_zone_phase == "stopping_before_calibration"
    assert seq._transport_target_classes == (TargetClass.GREEN_SUPPLY,)
    assert seq._gate_clearance_attempted
    assert seq._twist_attempted


def test_timeout_same_region_cannot_restart_and_new_trip_can():
    seq = sequence()
    publish(seq)
    maybe_begin_twist(seq, 1_000_000_000)
    deadline = 1_000_000_000 + round(seq._motion_profile.action_timeout_s*1e9)
    d = step_twist(seq, deadline)
    assert "twist_timeout" in d.reason
    publish(seq, now=deadline, capture=deadline)
    assert maybe_begin_twist(seq, deadline) is None
    seq._finish_safe_zone_exit(deadline)
    assert not seq._twist_attempted


def test_danger_intrusion_aborts_without_losing_cargo():
    seq = sequence()
    publish(seq)
    maybe_begin_twist(seq, 1_000_000_000)
    seq._fallback_field_position = FieldPoint(-150, 900)
    seq._record_pose_history(1_010_000_000, math.pi/2, 0)
    seq.observe_grasp_motion(motion_sample(1_010_000_000))
    snap = snapshot(2, 1_010_000_000, observation(2, 1_010_000_000,
        GroundPoint(180, 0), target_class=TargetClass.BLUE_DANGER))
    seq._latest_perception = snap
    seq._update_tracker(1_010_000_000, snap)
    d = step_twist(seq, 1_010_000_000)
    assert "twist_rejected_danger_enters_safe_zone" in d.reason
    assert seq._transport_target_classes == (TargetClass.GREEN_SUPPLY,)
    assert seq._twist is None


def test_emergency_stop_preempts_twist():
    seq = sequence()
    publish(seq)
    maybe_begin_twist(seq, 1_000_000_000)
    d = seq.step(1_010_000_000, perception=None, heading_rad=math.pi/2, cumulative_distance_m=0,
        safety=replace(SafetySignals.nominal(1_010_000_000), external_stop_requested=True))
    assert d.state is MatchState.TERMINAL_STOP
    assert d.wheel_speeds_m_s is None
