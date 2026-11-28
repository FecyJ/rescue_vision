"""D2 闭爪推进，D3 半开推进，两者均以平行夹爪退区。"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import pytest
import yaml

from noncontact_support import MotionPlant
from rescue_vision.app import GripperPosture, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.localization import normalize_angle
from rescue_vision.mission import SafetySignals
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.world import TeamColor
from test_d3_d2_delivery import BLACK, GREEN, ORANGE, aligned_delivery
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot


@pytest.mark.parametrize("enabled", [None, True, False, "false"])
def test_d2_heading_hold_switch_loads_and_builds(tmp_path, enabled):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    key = "safe_zone_d2_final_heading_hold_enabled"
    if enabled is None:
        del raw["pre_match_features"][key]
    else:
        raw["pre_match_features"][key] = enabled
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    if enabled == "false":
        with pytest.raises(ValueError, match=f"pre_match_features[.]{key}"):
            load_runtime_config(path)
        return
    sequence = load_runtime_config(path).build_match_sequence()
    assert sequence.config.safe_zone_d2_final_heading_hold_enabled is (enabled is True)


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize("route,enabled", [
    ("d2", True), ("d2", False), ("d3", True),
])
def test_final_push_heading_hold_corrects_only_enabled_d2_without_new_images(
    dt, delay, period, team, route, enabled,
):
    seq, heading = aligned_delivery(route, team, classes=(GREEN,))
    seq.config = replace(seq.config, safe_zone_d2_final_heading_hold_enabled=enabled)
    seq._motion_profile = load_runtime_config("configs/runtime.match.yaml").motion.action_profile

    def scene(frame, stamp, pose):
        return snapshot(frame, stamp, *(
            (observation(frame, stamp, GroundPoint(1200, 1000)),) if frame % 2 else ()
        ))

    plant = MotionPlant(seq, heading=heading, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=scene)
    push = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=.5)
    assert push.angular_velocity_rad_s == 0.
    deadline_ns = push.timestamp_ns + 800_000_000
    assert seq._safe_zone_final_forward_until_ns == deadline_ns
    sign = 1 if team is TeamColor.RED else -1
    correcting = route == "d2" and enabled
    for offset, expected in [(.01, 0.), (.08, .12), (.20, .25)]:
        plant.heading = normalize_angle(heading + sign * offset)
        decision = plant.tick()
        assert plant.latest is None
        assert decision.linear_velocity_m_s == push.linear_velocity_m_s == .5
        assert decision.angular_velocity_rad_s == pytest.approx(-sign * expected if correcting else 0.)

    brake = plant.until(lambda d: d.linear_velocity_m_s == 0., seconds=1.)
    error_at_brake = abs(normalize_angle(plant.heading - heading))
    if correcting:
        assert error_at_brake < .14
        assert "safe_zone_final_forward_heading_hold" in decision.reason
        assert "heading_error_rad=" in decision.reason
    else:
        assert error_at_brake == pytest.approx(.20)
        assert "safe_zone_final_forward_open_loop" in decision.reason
    assert deadline_ns - 120_000_000 <= brake.timestamp_ns <= deadline_ns
    assert brake.angular_velocity_rad_s == 0.
    assert plant.latest is not None

    pushes = [d for d in plant.records if d.linear_velocity_m_s > 0.]
    posture = GripperPosture.TRANSPORT if route == "d3" else GripperPosture.CLOSED
    assert all(d.gripper_posture is posture for d in pushes)
    reverse = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=2.)
    assert reverse.angular_velocity_rad_s == 0.
    if route == "d3":
        assert reverse.linear_velocity_m_s < 0.
        assert reverse.gripper_posture is GripperPosture.PARALLEL
    else:
        assert reverse.linear_velocity_m_s == 0.
        assert reverse.gripper_posture is GripperPosture.PARALLEL


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
def test_d2_still_opens_before_turning_to_team_heading_then_closes_to_push(dt, delay, period, team):
    seq, heading = aligned_delivery("d2", team, classes=(GREEN,))
    seq._safe_zone_phase = "stopping_before_d2_opening"
    seq.state = MatchState.TRANSPORT_RELEASE

    plant = MotionPlant(seq, heading=normalize_angle(heading + math.pi / 2), dt=dt,
                        latency_s=delay, frame_interval_s=period)
    opened = plant.until(lambda d: d.reason == "safe_zone_d2_reached_start_opening", seconds=.5)
    assert opened.gripper_posture is GripperPosture.OPEN
    closing = plant.until(lambda d: seq._safe_zone_phase == "closing_before_final_forward", seconds=10)
    turning = [d for d in plant.records if d.angular_velocity_rad_s != 0]
    assert turning and all(d.gripper_posture is GripperPosture.OPEN for d in turning)
    assert abs(normalize_angle(plant.heading - heading)) < .06
    assert closing.gripper_posture is GripperPosture.CLOSED
    push = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=1.2)
    assert push.gripper_posture is GripperPosture.CLOSED
    assert push.timestamp_ns == closing.timestamp_ns + seq._gripper_full_travel_time_ns
    assert not any(d.gripper_posture is GripperPosture.TRANSPORT for d in plant.records)


@pytest.mark.parametrize("route", ["d2", "d3"])
@pytest.mark.parametrize("missing", ["heading", "odometry", "emergency_stop"])
def test_closed_final_push_still_rejects_missing_control_state_and_emergency_stop(route, missing):
    seq, heading = aligned_delivery(route)
    seq.config = replace(seq.config, safe_zone_d2_final_heading_hold_enabled=True)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = "forward_final_closed"
    now_ns = 1_000_000_000
    decision = seq.step(now_ns, perception=None,
        heading_rad=None if missing == "heading" else heading,
        cumulative_distance_m=None if missing == "odometry" else 0.,
        safety=replace(SafetySignals.nominal(now_ns),
                       external_stop_requested=missing == "emergency_stop"))
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert seq._safe_zone_final_forward_until_ns is None
    if missing != "emergency_stop":
        assert decision.gripper_posture is (GripperPosture.CLOSED if route == "d2"
                                            else GripperPosture.TRANSPORT)


@pytest.mark.parametrize("invalid", ["moving", "invalid_telemetry", "telemetry_gap", "repeated_sample"])
def test_closed_d2_push_keeps_closed_until_real_stop_then_prepares_exit(invalid):
    seq, heading = aligned_delivery("d2")
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = "forward_final_closed"
    now_ns = 1_000_000_000
    seq.observe_grasp_motion(motion_sample(now_ns))
    push = seq.step(now_ns, perception=None, heading_rad=heading, cumulative_distance_m=0.,
                    left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert push.linear_velocity_m_s == .5
    deadline_ns = seq._safe_zone_final_forward_until_ns
    for stamp in range(deadline_ns, deadline_ns + 400_000_000, 10_000_000):
        if invalid != "telemetry_gap":
            seq.observe_grasp_motion(motion_sample(
                deadline_ns if invalid == "repeated_sample" else stamp, count=1000,
                gyro=300000 if invalid == "moving" else 0,
                flags=SensorFlags(0) if invalid == "invalid_telemetry" else None))
        waiting = seq.step(stamp, perception=None, heading_rad=heading, cumulative_distance_m=1.,
                           left_speed_feedback_m_s=.2, right_speed_feedback_m_s=.2)
        assert waiting.state is MatchState.TRANSPORT_FORWARD
        assert waiting.linear_velocity_m_s == waiting.angular_velocity_rad_s == 0.
        assert waiting.gripper_posture is GripperPosture.CLOSED
        assert seq._safe_zone_final_forward_until_ns == deadline_ns
        assert seq._transport_count == 1
    for stamp in range(deadline_ns + 400_000_000, deadline_ns + 800_000_000, 10_000_000):
        seq.observe_grasp_motion(motion_sample(stamp, count=1000))
        decision = seq.step(stamp, perception=None, heading_rad=heading, cumulative_distance_m=1.,
                            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        if decision.state is MatchState.RETURN_BACKUP:
            break
        assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.state is MatchState.RETURN_BACKUP
    assert decision.linear_velocity_m_s == 0.
    assert decision.gripper_posture is GripperPosture.PARALLEL
    assert seq._transport_count == 2
