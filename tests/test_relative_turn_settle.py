"""2228 D1: delayed braking must finish rather than alternate fine pulses."""
from __future__ import annotations

from collections import deque
from dataclasses import replace

import pytest

from rescue_vision.motion import RelativeActionController, RelativeActionKind, RelativeActionProfile
from test_relative_action import feedback


@pytest.mark.parametrize('poll_ms', [5, 10])
@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('low_speed_gain', [1.0, 2.0])
def test_delayed_turn_settles_without_repeated_direction_changes(poll_ms, direction, low_speed_gain):
    profile = RelativeActionProfile(angular_deceleration_rad_s2=1.5,
        fine_angular_velocity_rad_s=.12, command_wait_s=.04, execution_response_s=.04)
    controller = RelativeActionController(profile)
    controller.set_tolerances(position_tolerance=.02, heading_tolerance=.02)
    target = direction * 1.0981
    controller.begin(RelativeActionKind.TURN, target, start_heading_rad=0.,
        target_heading_rad=target, timestamp_ns=0, cruise_speed=3.)
    dt = poll_ms / 1000
    commands = deque([0.] * round(.08/dt))
    heading = 0.
    angular = 0.
    since = 0
    last_sign = 0
    reversals = 0
    for ms in range(poll_ms, 5001, poll_ms):
        requested = commands.popleft()
        # The trace shows measured low wheel speeds larger than the ±14 mm/s
        # target. Include that gain, UART latency, acceleration and brake tail.
        desired = requested * low_speed_gain if abs(requested) <= .12 else requested
        accel = 34 if desired*angular >= 0 and abs(desired)>abs(angular) else 1.5
        angular += max(-accel*dt, min(accel*dt, desired-angular))
        heading += angular*dt
        now = ms*1_000_000
        since = (since if since is not None else now) if abs(angular)<1e-6 else None
        command = controller.update(feedback(now, progress=direction*heading, heading_rad=heading,
            angular=angular, left=-angular*.1175, right=angular*.1175,
            stationary_since_ns=since, stationary_latest_ns=now))
        requested = command.angular_velocity_rad_s
        sign = 1 if requested>0 else -1 if requested<0 else 0
        if sign:
            reversals += int(last_sign != 0 and sign != last_sign)
            last_sign = sign
        commands.append(requested)
        if command.complete:
            break
    assert command.complete, command.reason
    assert abs(heading-target) <= .02
    assert ms < 3500
    assert reversals <= 2


def test_turn_keeps_braking_through_band_crossing_and_corrects_after_real_stop():
    controller = RelativeActionController(RelativeActionProfile())
    controller.set_tolerances(position_tolerance=.02, heading_tolerance=.02)
    controller.begin(RelativeActionKind.TURN, .2, start_heading_rad=0.,
        target_heading_rad=.2, timestamp_ns=0, cruise_speed=3.)
    crossing = controller.update(feedback(100_000_000, progress=.19, heading_rad=.19,
        angular=.3, left=-.04, right=.04))
    assert crossing.angular_velocity_rad_s == 0.
    tail = controller.update(feedback(110_000_000, progress=.23, heading_rad=.23,
        angular=.1, left=-.015, right=.015))
    assert tail.angular_velocity_rad_s == 0.
    assert not tail.complete
    stopped = controller.update(feedback(200_000_000, progress=.23, heading_rad=.23,
        stationary_since_ns=150_000_000, stationary_latest_ns=200_000_000))
    assert stopped.angular_velocity_rad_s < 0.
    assert not stopped.complete
    stale = controller.update(feedback(210_000_000, progress=.2, heading_rad=.2, age_s=.3))
    assert not stale.complete
    assert stale.angular_velocity_rad_s == 0.


def test_match_feedback_uses_configured_yaw_sign():
    from rescue_vision.app.match import MatchSequence
    from rescue_vision.config import load_runtime_config
    from test_gripper_width_sequence import motion_sample
    cfg = load_runtime_config('configs/runtime.match.yaml')
    seq = MatchSequence.from_app_config(cfg)
    seq._latest_heading_rad = 0.
    seq.observe_grasp_motion(motion_sample(10_000_000, gyro=-200_000))
    assert seq._noncontact_feedback(10_000_000, 0.).angular_velocity_rad_s == pytest.approx(.2)


@pytest.mark.parametrize('poll_ms,delay_ms,interval_ms', [(5, 300, 250), (10, 600, 400)])
def test_d1_route_starts_forward_with_delayed_flickering_perception(poll_ms, delay_ms, interval_ms):
    import math
    from rescue_vision.app.match import MatchSequence, MatchState, GripperPosture
    from rescue_vision.config import load_runtime_config
    from rescue_vision.geometry.types import FieldPoint, GroundPoint
    from rescue_vision.perception import TargetClass
    from test_gripper_width_sequence import motion_sample
    from test_match import observation, snapshot

    cfg = load_runtime_config('configs/runtime.match.yaml')
    seq = MatchSequence.from_app_config(cfg)
    seq.config = replace(seq.config, action_settle_time_s=0.)
    seq._started = True
    seq._fallback_field_position = FieldPoint(-165.9, 363.)
    seq._transport_target_classes = (TargetClass.ORANGE_INJURED,)
    seq._start_safe_zone_transport(0, transport_opened=False,
        posture=GripperPosture.CLOSED, reason='test_carry_to_d1')
    target = seq._safe_zone_d1_target()
    target_heading = math.atan2(target.y-363., target.x+165.9)
    heading = target_heading-1.0981
    angular = 0.
    dt = poll_ms/1000
    commands = deque([0.] * round(.08/dt))
    counts = 0
    latest = None
    first_controller = None
    for ms in range(poll_ms, 5001, poll_ms):
        requested = commands.popleft()
        desired = requested * 2.0 if abs(requested) <= .12 else requested
        accel = 34 if desired*angular >= 0 and abs(desired)>abs(angular) else 1.5
        angular += max(-accel*dt, min(accel*dt, desired-angular))
        heading += angular*dt
        now = ms*1_000_000
        if ms % 10 == 0:
            counts += int(abs(angular)>1e-6)
            seq.observe_grasp_motion(motion_sample(now, count=counts, gyro=round(-angular*1e6)))
        if ms >= delay_ms and (ms-delay_ms) % interval_ms == 0:
            capture = (ms-delay_ms)*1_000_000
            frame = (ms-delay_ms)//interval_ms+1
            # Irrelevant supplies alternate between present and absent while
            # D1 owns the same fixed motion goal.
            targets = () if frame % 2 else (observation(frame, capture, GroundPoint(600, 500)),)
            latest = replace(snapshot(frame, capture, *targets), result_timestamp_ns=now, timing=None)
        result = seq.step(now, perception=latest, heading_rad=heading, cumulative_distance_m=0.,
                          left_speed_feedback_m_s=-angular*.1175,
                          right_speed_feedback_m_s=angular*.1175)
        commands.append(result.angular_velocity_rad_s)
        if seq._noncontact_key == 'safe_zone_d1_line_align':
            if first_controller is None:
                first_controller = seq._noncontact_controller
            assert seq._noncontact_controller is first_controller
        if result.linear_velocity_m_s > 0:
            break
    assert result.linear_velocity_m_s > 0, result.reason
    assert seq.state is MatchState.TRANSPORT_FORWARD
    assert seq.safe_zone_route_phase == 'forward_d1_line'
    assert ms < 3500


@pytest.mark.parametrize('poll_ms', [5, 10])
@pytest.mark.parametrize('delay_ms', [80, 120, 160])
@pytest.mark.parametrize('direction', [-1, 1])
def test_logged_small_error_brake_tail_does_not_restart_pending_fine_pulses(poll_ms, delay_ms, direction):
    profile = RelativeActionProfile(angular_deceleration_rad_s2=1.5,
        fine_angular_velocity_rad_s=.10, command_wait_s=.04, execution_response_s=.04)
    controller = RelativeActionController(profile)
    controller.set_tolerances(position_tolerance=.02, heading_tolerance=.02)
    target = direction * .2
    controller.begin(RelativeActionKind.TURN, target, start_heading_rad=0.,
        target_heading_rad=target, timestamp_ns=0, cruise_speed=3.)
    # 2228 at 232.90 s: 0.0265 rad residual with a still-moving brake tail.
    # Low-speed measured response is roughly 2.5 times the ±14 mm/s target.
    heading = target + direction * .0265
    angular = direction * .27
    dt = poll_ms / 1000
    commands = deque([angular] * round(delay_ms/poll_ms))
    since = None
    last_sign = 0
    reversals = 0
    for ms in range(poll_ms, 2001, poll_ms):
        requested = commands.popleft()
        desired = requested * 2.5 if abs(requested) <= .12 else requested
        accel = 34 if desired*angular >= 0 and abs(desired)>abs(angular) else 1.5
        angular += max(-accel*dt, min(accel*dt, desired-angular))
        heading += angular*dt
        now = ms*1_000_000
        since = (since if since is not None else now) if abs(angular)<1e-6 else None
        command = controller.update(feedback(now, progress=direction*heading, heading_rad=heading,
            angular=angular, left=-angular*.1175, right=angular*.1175,
            stationary_since_ns=since, stationary_latest_ns=now))
        requested = command.angular_velocity_rad_s
        sign = 1 if requested>0 else -1 if requested<0 else 0
        if sign:
            reversals += int(last_sign != 0 and sign != last_sign)
            last_sign = sign
        commands.append(requested)
        if command.complete:
            break
    assert command.complete, command.reason
    assert abs(heading-target) <= .02
    assert ms < 1500
    assert reversals <= 1


def test_pending_fine_pulse_cannot_rearm_or_complete_before_brake_arrives():
    controller = RelativeActionController(RelativeActionProfile())
    controller.set_tolerances(position_tolerance=.02, heading_tolerance=.02)
    controller.begin(RelativeActionKind.TURN, .2, start_heading_rad=0.,
        target_heading_rad=.2, timestamp_ns=0, cruise_speed=3.)
    first = controller.update(feedback(0, progress=.2265, heading_rad=.2265,
        stationary_since_ns=0, stationary_latest_ns=0))
    assert first.angular_velocity_rad_s < 0.
    controller.update(feedback(5_000_000, progress=.2265, heading_rad=.2265,
        stationary_since_ns=0, stationary_latest_ns=5_000_000))
    braking = controller.update(feedback(45_000_000, progress=.2265, heading_rad=.2265,
        stationary_since_ns=0, stationary_latest_ns=45_000_000))
    assert braking.angular_velocity_rad_s == 0.
    pending = controller.update(feedback(50_000_000, progress=.2265, heading_rad=.2265,
        stationary_since_ns=0, stationary_latest_ns=50_000_000))
    assert pending.angular_velocity_rad_s == 0.
    crossing = controller.update(feedback(60_000_000, progress=.2, heading_rad=.2,
        stationary_since_ns=0, stationary_latest_ns=60_000_000))
    assert not crossing.complete
    assert 'brake_until_ns=' in crossing.reason


@pytest.mark.parametrize('failure', ['invalid', 'duplicate'])
def test_d1_turn_completion_requires_valid_continuous_motion_evidence(failure):
    from rescue_vision.app.match import MatchSequence
    from rescue_vision.config import load_runtime_config
    from rescue_vision.motion.protocol import SensorFlags
    from test_gripper_width_sequence import motion_sample
    seq = MatchSequence.from_app_config(load_runtime_config('configs/runtime.match.yaml'))
    seq._latest_heading_rad = 0.
    seq._latest_speed_feedback = (0., 0.)
    for ms in range(0, 101, 10):
        seq.observe_grasp_motion(motion_sample(ms*1_000_000))
    seq._noncontact_motion(100_000_000, 'd1_test', target=.2, speed=3., turn=True, tolerance=.02)
    sample = motion_sample(200_000_000, flags=SensorFlags(0)) if failure == 'invalid' else replace(
        motion_sample(100_000_000), received_timestamp_ns=200_000_000)
    seq.observe_grasp_motion(sample)
    seq._latest_heading_rad = .2
    command = seq._noncontact_motion(200_000_000, 'd1_test', target=.2, speed=3., turn=True, tolerance=.02)
    assert not command.complete
    assert command.angular_velocity_rad_s == 0.
