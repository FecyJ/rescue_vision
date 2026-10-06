"""Distance-scaled return motion shared by relative and field-point actions."""
from __future__ import annotations

from collections import deque
from dataclasses import replace

import pytest

from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.localization import FieldPose2D
from rescue_vision.motion.point_action import PointActionController
from rescue_vision.motion.relative_action import (
    RelativeActionController, RelativeActionKind, RelativeActionPhase, RelativeActionProfile,
)
from test_relative_action import feedback


def correction_action(kind: str, *, direction: int = 1, cruise: float = 0.8,
                      profile: RelativeActionProfile | None = None):
    profile = profile or RelativeActionProfile()
    if kind == "point":
        action = PointActionController(profile, wheel_track_m=0.235,
            max_wheel_speed_m_s=1.5, max_angular_velocity_rad_s=1.2)
        action.begin_point(FieldPoint(1000, 0), pose=FieldPose2D(FieldPoint(0, 0), 0),
                           timestamp_ns=0, cruise_speed_m_s=cruise)
    else:
        action = RelativeActionController(profile)
        action.begin(RelativeActionKind.STRAIGHT, direction, start_heading_rad=0,
                     target_heading_rad=0, timestamp_ns=0, cruise_speed=cruise)
    action.set_tolerances(position_tolerance=0.005, heading_tolerance=0.02)
    return action


def update_return(action, now_ns: int, position_m: float, **kwargs):
    sample = feedback(now_ns, progress=position_m, **kwargs)
    if isinstance(action, PointActionController):
        return action.update_point(sample, FieldPose2D(FieldPoint(position_m*1000, 0), 0))
    return action.update(sample)


@pytest.mark.parametrize("kind,direction", [("relative", 1), ("relative", -1), ("point", 1)])
@pytest.mark.parametrize("distance,speed", [(0.01, 0.03), (0.05, 0.10), (0.15, 0.30), (0.6, 0.8)])
def test_return_speed_scales_with_distance_and_respects_floor_and_cruise(kind, direction, distance, speed):
    action = correction_action(kind, direction=direction)
    command = update_return(action, 100_000_000, 1+distance)
    assert command.linear_velocity_m_s == pytest.approx(-direction*speed)
    assert command.phase is RelativeActionPhase.FINE
    assert not command.complete


@pytest.mark.parametrize("kind", ["relative", "point"])
def test_return_speed_uses_configured_gain_and_braking_limit(kind):
    profile = RelativeActionProfile(correction_linear_kp_s_inv=4,
                                    linear_deceleration_m_s2=0.2)
    action = correction_action(kind, profile=profile)
    command = update_return(action, 100_000_000, 1.15)
    # The proportional request is 0.6 m/s, but the existing braking curve
    # bounds it to sqrt(2*a*distance) while the wheels are initially stationary.
    assert command.linear_velocity_m_s == pytest.approx(-(2*0.2*0.15)**0.5)


@pytest.mark.parametrize("kind", ["relative", "point"])
@pytest.mark.parametrize("invalid", [
    {"telemetry_age_s": None}, {"telemetry_age_s": 0.2},
    {"left_wheel_velocity_m_s": None}, {"angular_velocity_rad_s": None},
])
def test_return_motion_requires_current_control_telemetry(kind, invalid):
    action = correction_action(kind)
    sample = replace(feedback(100_000_000, progress=1.15), **invalid)
    if kind == "point":
        command = action.update_point(sample, FieldPose2D(FieldPoint(1150, 0), 0))
    else:
        command = action.update(sample)
    assert command.phase is RelativeActionPhase.WAITING_FEEDBACK
    assert command.linear_velocity_m_s == 0
    assert not command.complete


def test_point_return_preserves_curvature_when_wheels_limit_speed():
    action = PointActionController(RelativeActionProfile(), wheel_track_m=0.235,
        max_wheel_speed_m_s=0.05, max_angular_velocity_rad_s=1.2)
    action.set_tolerances(position_tolerance=0.005, heading_tolerance=0.02)
    action.begin_point(FieldPoint(1000, 0), pose=FieldPose2D(FieldPoint(0, 0), 0),
                       timestamp_ns=0, cruise_speed_m_s=0.8)
    position = FieldPoint(1150, 20)
    command = action.update_point(feedback(100_000_000, progress=0), FieldPose2D(position, 0))
    assert command.linear_velocity_m_s < 0
    left = command.linear_velocity_m_s-command.angular_velocity_rad_s*0.235/2
    right = command.linear_velocity_m_s+command.angular_velocity_rad_s*0.235/2
    assert max(abs(left), abs(right)) == pytest.approx(0.05)
    import math
    distance = math.hypot(0.15, 0.02)
    alpha = math.atan2(0.02, 0.15)
    curvature = (2*alpha+math.sin(alpha))/distance
    assert command.angular_velocity_rad_s / -command.linear_velocity_m_s == pytest.approx(curvature)


@pytest.mark.parametrize("kind", ["relative", "point"])
@pytest.mark.parametrize("poll_ms", [5, 10])
def test_delayed_actuator_returns_large_overshoot_and_confirms_real_stop(kind, poll_ms):
    action = correction_action(kind)
    position, velocity, applied = 1.15, 0.0, 0.0
    pending = deque()
    sample = None
    stationary_since = 0
    saw_fast_return = False
    for ms in range(poll_ms, 2501, poll_ms):
        dt = poll_ms / 1000
        while pending and pending[0][0] <= ms:
            _, applied = pending.popleft()
        velocity += max(-dt, min(dt, applied-velocity))
        position += velocity*dt
        # Telemetry is sampled at 100 Hz; repeated 5 ms polls reuse the sample.
        if ms % 10 == 0:
            now_ns = ms*1_000_000
            stationary_since = ((stationary_since if stationary_since is not None else now_ns)
                                if abs(velocity) < 0.0001 else None)
            sample = feedback(now_ns, progress=position, left=velocity, right=velocity,
                stationary_since_ns=stationary_since, stationary_latest_ns=now_ns)
            sampled_position = position
        if sample is None:
            continue
        current = replace(sample, timestamp_ns=ms*1_000_000,
                          telemetry_age_s=(ms*1_000_000-sample.timestamp_ns)/1e9)
        if kind == "point":
            command = action.update_point(current,
                FieldPose2D(FieldPoint(sampled_position*1000, 0), 0))
        else:
            command = action.update(current)
        saw_fast_return |= command.linear_velocity_m_s < -0.1
        # Actual command refresh is 40 ms, followed by 80 ms actuator delay.
        if ms % 40 == 0:
            pending.append((ms+80, command.linear_velocity_m_s))
        if command.complete:
            assert abs(position-1) <= 0.005
            assert abs(velocity) <= 0.015
            assert stationary_since is not None
            assert saw_fast_return
            assert ms <= 2200
            break
    else:
        pytest.fail(f"Return failed to complete: {position=}, {velocity=}, {command}")


@pytest.mark.parametrize("name", ["match", "match_nb", "cc", "strategy", "example"])
def test_runtime_profiles_use_30_mm_s_floor_and_accept_proportional_gain(name, tmp_path):
    from pathlib import Path
    import yaml

    profile = load_runtime_config(f"configs/runtime.{name}.yaml").motion.action_profile
    assert profile.fine_linear_speed_m_s == 0.03
    assert profile.correction_linear_kp_s_inv == 2.0
    data = yaml.safe_load(Path(f"configs/runtime.{name}.yaml").read_text())
    data["motion"].setdefault("action_profile", {})["correction_linear_kp_s_inv"] = 3.0
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(data))
    assert load_runtime_config(path).motion.action_profile.correction_linear_kp_s_inv == 3.0


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
def test_match_d2_overrun_advances_with_delayed_flickering_perception(poll_ms, frame_ms, delay_ms):
    import math

    from noncontact_support import MotionPlant
    from rescue_vision.app.match import MatchState
    from rescue_vision.geometry.types import GroundPoint
    from test_match import make_sequence, observation, runtime_config, snapshot, start_sequence

    sequence = make_sequence(config=runtime_config(safe_zone_d1_to_d2_speed_m_s=0.5),
                             initial_field_position=FieldPoint(-165, 700))
    start_sequence(sequence)
    sequence.state = MatchState.TRANSPORT_FORWARD
    sequence._safe_zone_phase = "forward_d2_line"
    sequence._transport_forward_base_distance_m = 0
    sequence._transport_forward_distance_m = 0.1
    sequence._d2_line_heading_rad = math.pi/2

    def flickering_targets(frame, capture_ns, pose):
        del pose
        targets = (observation(frame, capture_ns, GroundPoint(1000, 500)),) if frame % 2 else ()
        return snapshot(frame, capture_ns, *targets)

    plant = MotionPlant(sequence, heading=math.pi/2, dt=poll_ms/1000,
        latency_s=delay_ms/1000, frame_interval_s=frame_ms/1000, perception=flickering_targets)
    plant.tick()  # Freeze the encoder origin before injecting a 150 mm overrun.
    plant.distance = 0.25
    start_ns = plant.time_ns
    plant.until(lambda d: d.state is MatchState.TRANSPORT_RELEASE, seconds=2.5)
    returns = [d for d in plant.records if "overshoot_correction" in d.reason]
    assert returns
    assert min(d.linear_velocity_m_s for d in returns) < -0.2
    assert plant.time_ns-start_ns <= 2_200_000_000
    assert abs(plant.distance-0.1) <= sequence.config.noncontact_distance_tolerance_m
    assert plant.latest is not None
    assert sequence._safe_zone_phase == "stopping_before_d2_opening"
