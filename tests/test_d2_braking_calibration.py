"""D2 brake calibration preserves one-shot stopping outside the entry ramp."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

from noncontact_support import MotionPlant
from rescue_vision.app import GripperPosture, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.motion import (
    RelativeActionController, RelativeActionKind, RelativeActionPhase,
    RelativeActionProfile,
)
from rescue_vision.perception import TargetClass
from rescue_vision.world import TeamColor
from test_match import make_sequence, observation, runtime_config, snapshot, start_sequence
from test_relative_action import feedback


@pytest.mark.parametrize("reduction_m,expected", [(0.0, 0.0), (0.02, 0.6)])
def test_reduction_moves_only_push_brake_point(reduction_m, expected):
    controller = RelativeActionController(RelativeActionProfile(linear_deceleration_m_s2=4.0))
    controller.set_tolerances(position_tolerance=0.02, heading_tolerance=0.02)
    controller.begin(RelativeActionKind.STRAIGHT, 0.3, start_heading_rad=0,
        timestamp_ns=0, cruise_speed=0.6, constant_speed_until_brake=True,
        braking_distance_reduction_m=reduction_m)
    before = controller.update(feedback(100_000_000, progress=0.22, left=0.6, right=0.6))
    assert before.braking_distance == pytest.approx(0.093 - reduction_m)
    assert before.linear_velocity_m_s == expected
    braking = controller.update(feedback(110_000_000, progress=0.23, left=0.6, right=0.6))
    assert braking.phase is RelativeActionPhase.SETTLE
    assert braking.linear_velocity_m_s == 0.0
    assert not braking.complete
    # Do not restart or creep closer to a one-sided ramp after the brake latch.
    short = controller.update(feedback(150_000_000, progress=0.26, left=0.02, right=0.02))
    assert short.linear_velocity_m_s == 0.0
    assert not short.complete
    stale = controller.update(feedback(160_000_000, progress=0.26, age_s=0.2))
    assert stale.phase is RelativeActionPhase.WAITING_FEEDBACK
    assert not stale.complete
    stopped = controller.update(feedback(200_000_000, progress=0.27,
        stationary_since_ns=160_000_000, stationary_latest_ns=200_000_000))
    assert stopped.complete
    assert stopped.linear_velocity_m_s == stopped.angular_velocity_rad_s == 0.0
    assert f"brake_reduction_m={reduction_m:.4f}" in before.reason
    # An ordinary action does not inherit the preceding delivery calibration.
    controller.begin(RelativeActionKind.STRAIGHT, 0.3, start_heading_rad=0,
        timestamp_ns=210_000_000, cruise_speed=0.6)
    ordinary = controller.update(feedback(220_000_000, progress=0.22, left=0.6, right=0.6))
    assert ordinary.braking_distance == pytest.approx(0.093)
    assert 0 < ordinary.linear_velocity_m_s < 0.6


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_push_reduction_keeps_position_tolerance_and_real_stop(poll_ms):
    controller = RelativeActionController(RelativeActionProfile(linear_deceleration_m_s2=4.0))
    controller.set_tolerances(position_tolerance=0.02, heading_tolerance=0.02)
    controller.begin(RelativeActionKind.STRAIGHT, 0.3, start_heading_rad=0,
        timestamp_ns=0, cruise_speed=0.6, constant_speed_until_brake=True,
        braking_distance_reduction_m=0.02)
    zero = controller.update(feedback(poll_ms*1_000_000, progress=0.281, left=0.1, right=0.1))
    assert zero.braking_distance == 0.0
    assert zero.linear_velocity_m_s == 0.0
    assert not zero.complete
    unconfirmed = controller.update(feedback(100_000_000, progress=0.29))
    assert not unconfirmed.complete


@pytest.mark.parametrize("dt,latency,interval", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("team,sign", [(TeamColor.RED, 1), (TeamColor.BLUE, -1)])
@pytest.mark.parametrize("phase", ["forward_final_closed", "forward_final_open"])
@pytest.mark.parametrize("target_class", [TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE, TargetClass.ORANGE_INJURED])
def test_calibrated_push_stops_once_and_exits_with_delayed_flickering_perception(
    dt, latency, interval, team, sign, phase, target_class,
):
    def run(reduction_mm):
        seq = make_sequence(config=runtime_config(
            safe_zone_d2_to_final_speed_m_s=.6,
            safe_zone_orange_d2_to_final_speed_m_s=.6,
            safe_zone_d2_to_final_braking_distance_reduction_mm=reduction_mm,
            safe_zone_d2_to_final_max_linear_deceleration_m_s2=1.0,
            safe_zone_exit_distance_m=.3,
        ), initial_field_position=FieldPoint(-130*sign, 815*sign), team_color=team)
        start_sequence(seq)
        seq._transport_target_classes = (target_class,)
        seq.state = MatchState.TRANSPORT_FORWARD
        seq._safe_zone_phase = phase
        seq._transport_forward_base_distance_m = 0.0
        seq._transport_forward_distance_m = .3

        def scene(frame, stamp, pose):
            return snapshot(frame, stamp, *(
                (observation(frame, stamp, GroundPoint(800, 600)),) if frame % 2 else ()
            ))

        plant = MotionPlant(seq, heading=sign*math.pi/2, dt=dt,
            latency_s=latency, frame_interval_s=interval, perception=scene)
        released = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=3)
        push = [d for d in plant.records if d.state is MatchState.TRANSPORT_FORWARD]
        assert all(d.linear_velocity_m_s in (0.0, .6) for d in push)
        first_brake = next(i for i, d in enumerate(push) if "constant_speed_push_braking" in d.reason)
        assert all(d.linear_velocity_m_s == 0 for d in push[first_brake:])
        expected_posture = GripperPosture.OPEN if phase == "forward_final_open" else GripperPosture.CLOSED
        assert all(d.gripper_posture is expected_posture for d in push)
        assert "capture_age_s=None" in push[0].reason
        assert abs(plant.linear) <= seq._motion_profile.stop_wheel_speed_m_s
        assert released.gripper_posture is GripperPosture.OPEN
        assert released.linear_velocity_m_s < 0
        assert seq._transport_count == 1
        assert plant.distance < .32
        return plant.distance

    original = run(0.0)
    calibrated = run(20.0)
    assert .015 <= calibrated - original <= .03


def test_runtime_loads_d2_brake_calibration_without_changing_ramp_limits(tmp_path):
    config = load_runtime_config('configs/runtime.match.yaml')
    assert config.match.safe_zone_d2_to_final_braking_distance_reduction_mm == 20.0
    data = yaml.safe_load(Path('configs/runtime.match.yaml').read_text())
    data['match']['safe_zone_d2_to_final_braking_distance_reduction_mm'] = 12.0
    path = tmp_path / 'runtime.yaml'
    path.write_text(yaml.safe_dump(data))
    custom = load_runtime_config(path)
    assert custom.match.safe_zone_d2_to_final_braking_distance_reduction_mm == 12.0
    assert custom.motion == config.motion
    del data['match']['safe_zone_d2_to_final_braking_distance_reduction_mm']
    path.write_text(yaml.safe_dump(data))
    assert load_runtime_config(path).match.safe_zone_d2_to_final_braking_distance_reduction_mm == 0.0


@pytest.mark.parametrize("phase", ["forward_final_closed", "forward_final_open"])
@pytest.mark.parametrize("target_class", [TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE, TargetClass.ORANGE_INJURED])
@pytest.mark.parametrize("orange_mm", [None, 0.0, 10.0, 20.0])
def test_orange_brake_override_changes_only_orange_brake_point(phase, target_class, orange_mm):
    from test_gripper_width_sequence import motion_sample

    seq = make_sequence(config=runtime_config(
        safe_zone_d2_to_final_speed_m_s=.6,
        safe_zone_orange_d2_to_final_speed_m_s=.6,
        safe_zone_d2_to_final_braking_distance_reduction_mm=20.0,
        safe_zone_orange_d2_to_final_braking_distance_reduction_mm=orange_mm,
        safe_zone_d2_to_final_max_linear_deceleration_m_s2=4.0,
    ), initial_field_position=FieldPoint(-130, 815))
    start_sequence(seq)
    seq._transport_target_classes = (target_class,)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = phase
    seq._transport_forward_base_distance_m = 0.0
    seq._transport_forward_distance_m = .3
    endpoint = seq._safe_zone_transport_endpoint()
    for now, distance in [(1, 0.0), (100_000_000, .222)]:
        seq.observe_grasp_motion(motion_sample(now, count=round(distance*10000)))
        decision = seq.step(now, perception=None, heading_rad=math.pi/2,
            cumulative_distance_m=distance,
            left_speed_feedback_m_s=.6, right_speed_feedback_m_s=.6)
    effective_mm = (orange_mm if target_class is TargetClass.ORANGE_INJURED
                    and orange_mm is not None else 20.0)
    # 78 mm remain: 20 mm reduction still cruises; 0/10 mm brake earlier.
    assert decision.linear_velocity_m_s == (0.0 if effective_mm < 20.0 else .6)
    assert f"brake_reduction_m={effective_mm/1000:.4f}" in decision.reason
    assert seq._safe_zone_transport_endpoint() == endpoint
    assert seq._transport_count == 0


@pytest.mark.parametrize("orange_mm", [None, 0.0, 10.0])
def test_runtime_loads_optional_orange_brake_override(tmp_path, orange_mm):
    config = load_runtime_config('configs/runtime.match.yaml')
    assert config.match.safe_zone_orange_d2_to_final_braking_distance_reduction_mm == 10.0
    data = yaml.safe_load(Path('configs/runtime.match.yaml').read_text())
    data['match']['safe_zone_orange_d2_to_final_braking_distance_reduction_mm'] = orange_mm
    path = tmp_path / 'orange.yaml'
    path.write_text(yaml.safe_dump(data))
    loaded = load_runtime_config(path)
    assert loaded.match.safe_zone_orange_d2_to_final_braking_distance_reduction_mm == orange_mm
    assert loaded.match.safe_zone_d2_to_final_braking_distance_reduction_mm == 20.0
    assert loaded.motion == config.motion
    del data['match']['safe_zone_orange_d2_to_final_braking_distance_reduction_mm']
    path.write_text(yaml.safe_dump(data))
    assert load_runtime_config(path).match.safe_zone_orange_d2_to_final_braking_distance_reduction_mm is None
