"""D2 push and feedback braking with fast control and delayed perception."""
from __future__ import annotations

import math

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass
from test_match import make_sequence, observation, runtime_config, snapshot, start_sequence


@pytest.mark.parametrize("dt,latency,interval", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("with_perception", [False, True])
@pytest.mark.parametrize("target_class", [
    TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE, TargetClass.ORANGE_INJURED,
])
@pytest.mark.parametrize("open_delay_s", [0.0, .2, .333, .9, 3.0])
def test_d2_opens_after_configured_delay_without_changing_forward_timing(
    dt, latency, interval, with_perception, target_class, open_delay_s,
):
    seq = make_sequence(config=runtime_config(
        action_settle_time_s=0.0,
        safe_zone_d2_to_final_duration_s=.8,
        safe_zone_d2_to_final_open_delay_s=open_delay_s,
    ), initial_field_position=FieldPoint(-130, 815))
    start_sequence(seq)
    seq._transport_target_classes = (target_class,)
    seq._transport_opened = True
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = "closing_before_final_forward"

    def scene(frame, stamp, pose):
        return snapshot(frame, stamp, *(
            (observation(frame, stamp, GroundPoint(800, 600)),) if frame % 2 else ()
        ))

    plant = MotionPlant(seq, heading=math.pi/2, dt=dt, latency_s=latency,
        frame_interval_s=interval, perception=scene if with_perception else None)
    closed_ns = plant.time_ns + round(dt * 1e9)
    seq._gripper_phase_started_ns = closed_ns
    half_open = plant.until(
        lambda d: d.gripper_posture is GripperPosture.TRANSPORT, seconds=1.2)
    assert half_open.timestamp_ns == closed_ns + seq._gripper_full_travel_time_ns
    assert half_open.linear_velocity_m_s == 0
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records[:-1])

    latest_frame = plant.latest
    forward = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=.05)
    assert forward.timestamp_ns - half_open.timestamp_ns == 10_000_000
    assert plant.latest is latest_frame  # Opening and propulsion do not wait for another image.
    assert forward.gripper_posture is (GripperPosture.OPEN if open_delay_s == 0 else GripperPosture.TRANSPORT)
    assert forward.gripper_angles_deg is None  # Runtime uses configured full-open angles.
    assert seq._safe_zone_phase == ("forward_final_open" if open_delay_s == 0 else "forward_final_closed")
    deadline = seq._safe_zone_final_forward_until_ns
    assert deadline == forward.timestamp_ns + 800_000_000

    released = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=2)
    push = [d for d in plant.records if d.state is MatchState.TRANSPORT_FORWARD]
    open_ns = forward.timestamp_ns + round(open_delay_s * 1e9)
    for d in push:
        assert d.gripper_posture is (GripperPosture.OPEN if d.timestamp_ns >= open_ns else GripperPosture.TRANSPORT)
        assert d.gripper_angles_deg is None
    opened = next((d for d in push if d.gripper_posture is GripperPosture.OPEN), released)
    assert opened.timestamp_ns <= min(open_ns + round(dt * 1e9), released.timestamp_ns)
    if open_delay_s < .8:
        assert opened.timestamp_ns >= open_ns
    braking = next(d for d in push if d.linear_velocity_m_s == 0)
    assert braking.timestamp_ns <= deadline
    assert released.gripper_posture is GripperPosture.PARALLEL
    assert released.linear_velocity_m_s < 0
    assert seq._transport_count == 1


@pytest.mark.parametrize("dt,latency,interval", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("open_delay_s", [.2, .333, .9, 3.0])
def test_open_delay_leaves_entire_chassis_command_trace_unchanged(dt, latency, interval, open_delay_s):
    traces = []
    for delay_s in (0.0, open_delay_s):
        seq = make_sequence(config=runtime_config(
            safe_zone_d2_to_final_duration_s=.8,
            safe_zone_d2_to_final_open_delay_s=delay_s,
        ), initial_field_position=FieldPoint(-130, 815))
        start_sequence(seq)
        seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
        seq._transport_opened = True
        seq.state = MatchState.TRANSPORT_RELEASE
        seq._safe_zone_phase = "opening_before_final_forward"

        def scene(frame, stamp, pose):
            return snapshot(frame, stamp, *(
                (observation(frame, stamp, GroundPoint(800, 600)),) if frame % 2 else ()
            ))

        plant = MotionPlant(seq, heading=math.pi/2, dt=dt, latency_s=latency,
            frame_interval_s=interval, perception=scene)
        seq._gripper_phase_started_ns = plant.time_ns
        plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=3)
        traces.append([(d.timestamp_ns, d.state, d.linear_velocity_m_s, d.angular_velocity_rad_s,
            d.soft_brake, d.min_wheel_velocity_m_s) for d in plant.records])
    assert traces[0] == traces[1]


@pytest.mark.parametrize("dt,latency,interval", [(.005,.3,.25), (.01,.6,.4)])
@pytest.mark.parametrize("duration_s", [0.8, 1.1])
@pytest.mark.parametrize("phase", ["forward_final_closed", "forward_final_open"])
@pytest.mark.parametrize("distance_m", [.01, 2.0, None])
@pytest.mark.parametrize("target_class,speed", [
    (TargetClass.GREEN_SUPPLY, .5), (TargetClass.BLACK_CORE, .8),
    (TargetClass.ORANGE_INJURED, .6),
])
def test_d2_push_cruises_then_brakes_with_feedback_and_exits_without_fine_correction(
    dt, latency, interval, phase, target_class, speed, distance_m, duration_s,
):
    seq = make_sequence(config=runtime_config(
        safe_zone_d2_to_final_speed_m_s=speed,
        safe_zone_d2_to_final_duration_s=duration_s,
        safe_zone_d2_to_final_max_linear_deceleration_m_s2=4.0,
        safe_zone_exit_distance_m=.3,
    ), initial_field_position=FieldPoint(-130, 815))
    start_sequence(seq)
    seq._transport_target_classes = (target_class,)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = phase
    seq._transport_forward_base_distance_m = 0.0
    seq._transport_forward_distance_m = distance_m

    def scene(frame, stamp, pose):
        # Unrelated targets flicker while a committed push runs independently.
        return snapshot(frame, stamp, *(
            (observation(frame, stamp, GroundPoint(800, 600)),) if frame % 2 else ()
        ))

    plant = MotionPlant(seq, heading=math.pi/2, dt=dt, latency_s=latency,
        frame_interval_s=interval, perception=scene)
    released = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=3)
    push = [d for d in plant.records if d.state is MatchState.TRANSPORT_FORWARD]
    assert any(d.linear_velocity_m_s > 0.0 for d in push)
    deceleration = next(d for d in push if 0.0 < d.linear_velocity_m_s < speed)
    assert "push_phase=brake" in deceleration.reason
    assert all("phase=fine" not in d.reason and "overshoot_correction" not in d.reason for d in push)
    expected_posture = GripperPosture.OPEN
    assert all(d.gripper_posture is expected_posture for d in push)
    deadline_ns = seq._safe_zone_exit_open_loop_until_ns
    assert deadline_ns is not None
    started_ns = plant.records[0].timestamp_ns
    forward = [d for d in push if d.linear_velocity_m_s > 0.0]
    stopped = [d for d in push if d.linear_velocity_m_s == 0.0]
    duration_ns = round(duration_s * 1_000_000_000)
    assert started_ns + duration_ns - 200_000_000 <= deceleration.timestamp_ns < started_ns + duration_ns
    targets = [d.linear_velocity_m_s for d in push]
    assert targets == sorted(targets, reverse=True)
    assert forward[-1].timestamp_ns - started_ns < duration_ns
    assert stopped[0].timestamp_ns - started_ns <= duration_ns
    assert f"duration_s={duration_s:g}," in forward[0].reason
    assert f"final_duration_s={duration_s:g}," in seq.safe_zone_diagnostic(None)
    assert all(d.linear_velocity_m_s == 0.0 for d in push if d.timestamp_ns >= stopped[0].timestamp_ns)
    assert seq._safe_zone_final_forward_until_ns is None
    assert plant.records[0].linear_velocity_m_s == pytest.approx(speed)
    assert abs(plant.linear) <= seq._motion_profile.stop_wheel_speed_m_s
    assert released.gripper_posture is GripperPosture.PARALLEL
    assert released.linear_velocity_m_s < 0.0
    assert seq._transport_count == 1
    assert plant.distance > .3  # The former distance target cannot shorten the timed push.

    # A later delivery starts its own bounded push, even with the same old image.
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = phase
    next_start_ns = plant.time_ns + 1_000_000_000
    next_push = seq.step(next_start_ns, perception=plant.latest,
        heading_rad=plant.heading, cumulative_distance_m=plant.distance,
        left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert next_push.linear_velocity_m_s == pytest.approx(speed)
    assert seq._safe_zone_final_forward_until_ns == next_start_ns + duration_ns


@pytest.mark.parametrize("invalid", ["moving", "invalid_telemetry", "telemetry_gap", "repeated_sample"])
def test_timed_push_waits_for_real_stop_without_restarting_deadline(invalid):
    from rescue_vision.motion.protocol import SensorFlags
    from test_gripper_width_sequence import motion_sample

    seq = make_sequence(config=runtime_config(safe_zone_d2_to_final_speed_m_s=.6))
    start_sequence(seq)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = "forward_final_closed"
    seq._transport_forward_distance_m = .01
    start_ns = 1_000_000_000
    seq.observe_grasp_motion(motion_sample(start_ns))
    started = seq.step(start_ns, perception=None, heading_rad=math.pi/2,
                       cumulative_distance_m=0., left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert started.linear_velocity_m_s == pytest.approx(.6)
    deadline_ns = start_ns + 1_100_000_000
    for stamp in range(deadline_ns, deadline_ns + 400_000_000, 10_000_000):
        if invalid != "telemetry_gap":
            sample = motion_sample(stamp, count=1000,
                gyro=300000 if invalid == "moving" else 0,
                flags=SensorFlags(0) if invalid == "invalid_telemetry" else None)
            if invalid == "repeated_sample":
                sample = motion_sample(deadline_ns, count=1000)
            seq.observe_grasp_motion(sample)
        waiting = seq.step(stamp, perception=None, heading_rad=math.pi/2,
            cumulative_distance_m=1., left_speed_feedback_m_s=.2, right_speed_feedback_m_s=.2)
        assert waiting.state is MatchState.TRANSPORT_FORWARD
        assert waiting.linear_velocity_m_s == waiting.angular_velocity_rad_s == 0.
        assert waiting.gripper_posture is GripperPosture.OPEN
        assert "waiting_for_stop" in waiting.reason
        assert seq._safe_zone_final_forward_until_ns == deadline_ns
        assert seq._transport_count == 0
    # Fresh stopped telemetry permits bounded release, without another push.
    for stamp in range(deadline_ns + 400_000_000, deadline_ns + 800_000_000, 10_000_000):
        seq.observe_grasp_motion(motion_sample(stamp, count=1000))
        decision = seq.step(stamp, perception=None, heading_rad=math.pi/2,
            cumulative_distance_m=1., left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        if decision.state is MatchState.RETURN_BACKUP:
            break
        assert decision.linear_velocity_m_s == 0.
    assert decision.state is MatchState.RETURN_BACKUP
    assert decision.linear_velocity_m_s < 0.
    assert seq._safe_zone_final_forward_until_ns is None


@pytest.mark.parametrize("missing", ["heading", "odometry"])
def test_timed_push_refuses_missing_critical_control_state(missing):
    seq = make_sequence()
    start_sequence(seq)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = "forward_final_closed"
    seq._transport_forward_distance_m = .3
    decision = seq.step(1_000_000_000, perception=None,
        heading_rad=None if missing == "heading" else math.pi/2,
        cumulative_distance_m=None if missing == "odometry" else 0.)
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.
    assert seq._safe_zone_final_forward_until_ns is None
