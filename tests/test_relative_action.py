"""Regression tests for NB's profiled relative-action controller."""

from __future__ import annotations

import pytest

from rescue_vision.motion import (
    RelativeActionController,
    RelativeActionFeedback,
    RelativeActionKind,
    RelativeActionPhase,
    RelativeActionProfile,
)


def feedback(
    timestamp_ns: int,
    *,
    progress: float,
    heading_rad: float = 0.0,
    left: float = 0.0,
    right: float = 0.0,
    angular: float = 0.0,
    age_s: float = 0.0,
    stationary_since_ns: int | None = None,
    stationary_latest_ns: int | None = None,
) -> RelativeActionFeedback:
    return RelativeActionFeedback(
        timestamp_ns=timestamp_ns,
        progress=progress,
        heading_rad=heading_rad,
        left_wheel_velocity_m_s=left,
        right_wheel_velocity_m_s=right,
        angular_velocity_rad_s=angular,
        telemetry_age_s=age_s,
        stationary_since_ns=stationary_since_ns,
        stationary_latest_ns=stationary_latest_ns,
    )


def test_braking_distance_uses_measured_speed_and_all_delay_terms() -> None:
    controller = RelativeActionController(
        RelativeActionProfile(
            linear_deceleration_m_s2=5.0,
            command_wait_s=0.04,
            execution_response_s=0.05,
        )
    )
    controller.set_tolerances(position_tolerance=0.01, heading_tolerance=0.03)
    controller.begin(
        RelativeActionKind.STRAIGHT,
        1.0,
        start_heading_rad=0.0,
        target_heading_rad=0.0,
        timestamp_ns=0,
        cruise_speed=1.5,
    )

    command = controller.update(
        feedback(
            100_000_000,
            progress=0.70,
            left=1.5,
            right=1.5,
            age_s=0.10,
        )
    )

    assert command.phase is RelativeActionPhase.BRAKE
    assert command.braking_distance == pytest.approx(
        1.5 * (0.10 + 0.04 + 0.05) + 1.5**2 / (2.0 * 5.0)
    )
    assert 0.0 < command.linear_velocity_m_s < 1.5


def test_braking_uses_command_speed_when_fresh_feedback_lags() -> None:
    controller = RelativeActionController(
        RelativeActionProfile(linear_deceleration_m_s2=2.0)
    )
    controller.set_tolerances(position_tolerance=0.03, heading_tolerance=0.03)
    controller.begin(
        RelativeActionKind.STRAIGHT,
        1.0,
        start_heading_rad=0.0,
        target_heading_rad=0.0,
        timestamp_ns=0,
        cruise_speed=1.5,
    )

    cruise = controller.update(
        feedback(
            100_000_000,
            progress=0.10,
            left=1.5,
            right=1.5,
        )
    )
    assert cruise.linear_velocity_m_s == pytest.approx(1.5)

    command = controller.update(
        feedback(
            200_000_000,
            progress=0.6915,
            left=1.0,
            right=1.0,
            age_s=0.01,
        )
    )

    # The fresh encoder sample is below the previous 1.5 m/s command.  Using
    # only that sample would leave this point in cruise; the conservative
    # command-speed floor moves it into braking before the target.
    assert command.phase is RelativeActionPhase.BRAKE
    assert command.braking_distance == pytest.approx(
        1.5 * (0.01 + 0.04 + 0.04) + 1.5**2 / (2.0 * 2.0)
    )
    assert command.linear_velocity_m_s < 1.5


def test_geometry_alone_never_finishes_and_duplicate_stationary_sample_does_not_count() -> None:
    controller = RelativeActionController(
        RelativeActionProfile(stationary_confirm_time_s=0.10)
    )
    controller.set_tolerances(position_tolerance=0.02, heading_tolerance=0.03)
    controller.begin(
        RelativeActionKind.TURN,
        0.20,
        start_heading_rad=0.0,
        timestamp_ns=1_000_000_000,
        cruise_speed=0.8,
    )

    inside = controller.update(
        feedback(
            1_100_000_000,
            progress=0.19,
            heading_rad=0.19,
            left=0.0,
            right=0.0,
            angular=0.0,
            stationary_since_ns=1_000_000_000,
            stationary_latest_ns=1_050_000_000,
        )
    )
    assert inside.phase is RelativeActionPhase.SETTLE
    assert not inside.complete

    duplicate = controller.update(
        feedback(
            1_300_000_000,
            progress=0.19,
            heading_rad=0.19,
            stationary_since_ns=1_000_000_000,
            stationary_latest_ns=1_050_000_000,
        )
    )
    assert duplicate.phase is RelativeActionPhase.SETTLE
    assert not duplicate.complete

    complete = controller.update(
        feedback(
            1_300_000_000,
            progress=0.19,
            heading_rad=0.19,
            stationary_since_ns=1_000_000_000,
            stationary_latest_ns=1_200_000_000,
        )
    )
    assert complete.complete
    assert complete.phase is RelativeActionPhase.COMPLETE


def test_turn_inside_angle_tolerance_still_trims_heading_error() -> None:
    controller = RelativeActionController(
        RelativeActionProfile(
            fine_angular_velocity_rad_s=0.12,
            heading_kp_rad_s=2.0,
        )
    )
    controller.set_tolerances(position_tolerance=0.08, heading_tolerance=0.03)
    controller.begin(
        RelativeActionKind.TURN,
        -0.80,
        start_heading_rad=-1.5707963267948966,
        target_heading_rad=-2.3707963267948966,
        timestamp_ns=0,
        cruise_speed=2.0,
    )

    command = controller.update(
        feedback(
            1_000_000_000,
            progress=0.8563,
            heading_rad=-2.4270820367948973,
            left=0.0,
            right=0.0,
            angular=0.0,
        )
    )

    assert command.phase is RelativeActionPhase.FINE
    assert command.reason.startswith("angle_ok_heading_trim")
    assert command.angular_velocity_rad_s == pytest.approx(0.12)
    assert not command.complete


def test_turn_heading_trim_does_not_wait_for_stop_or_expire_locally() -> None:
    controller = RelativeActionController(
        RelativeActionProfile(
            correction_timeout_s=0.10,
            fine_angular_velocity_rad_s=0.12,
        )
    )
    controller.set_tolerances(position_tolerance=0.08, heading_tolerance=0.03)
    controller.begin(
        RelativeActionKind.TURN,
        0.80,
        start_heading_rad=0.0,
        target_heading_rad=0.80,
        timestamp_ns=0,
        cruise_speed=2.0,
    )

    command = controller.update(
        feedback(
            200_000_000,
            progress=0.75,
            heading_rad=0.74,
            left=-0.04,
            right=0.04,
            angular=0.08,
        )
    )

    assert command.phase is RelativeActionPhase.FINE
    assert command.reason.startswith("angle_ok_heading_trim")
    assert command.angular_velocity_rad_s > 0.0
    assert not command.timed_out


def test_straight_heading_trim_does_not_wait_for_stop_or_expire_locally() -> None:
    controller = RelativeActionController(
        RelativeActionProfile(correction_timeout_s=0.10)
    )
    controller.set_tolerances(position_tolerance=0.02, heading_tolerance=0.03)
    controller.begin(
        RelativeActionKind.STRAIGHT,
        1.0,
        start_heading_rad=0.0,
        target_heading_rad=0.0,
        timestamp_ns=0,
        cruise_speed=1.0,
    )

    command = controller.update(
        feedback(
            200_000_000,
            progress=0.99,
            heading_rad=0.08,
            left=0.04,
            right=0.04,
        )
    )

    assert command.phase is RelativeActionPhase.FINE
    assert command.reason.startswith("distance_ok_heading_trim")
    assert command.angular_velocity_rad_s < 0.0
    assert not command.timed_out


def test_negative_turn_overshoot_correction_reverses_direction() -> None:
    controller = RelativeActionController(
        RelativeActionProfile(fine_angular_velocity_rad_s=0.12)
    )
    controller.set_tolerances(position_tolerance=0.08, heading_tolerance=0.03)
    controller.begin(
        RelativeActionKind.TURN,
        -0.80,
        start_heading_rad=0.0,
        target_heading_rad=-0.80,
        timestamp_ns=0,
        cruise_speed=2.0,
    )

    command = controller.update(
        feedback(
            100_000_000,
            progress=0.90,
            heading_rad=-0.90,
            left=0.0,
            right=0.0,
            angular=0.0,
        )
    )

    assert command.phase is RelativeActionPhase.FINE
    assert command.reason.startswith("overshoot_correction")
    assert 0.12 < command.angular_velocity_rad_s < 0.25


def test_negative_straight_overshoot_correction_reverses_direction() -> None:
    controller = RelativeActionController(
        RelativeActionProfile(fine_linear_speed_m_s=0.05)
    )
    controller.set_tolerances(position_tolerance=0.02, heading_tolerance=0.03)
    controller.begin(
        RelativeActionKind.STRAIGHT,
        -0.50,
        start_heading_rad=0.0,
        target_heading_rad=0.0,
        timestamp_ns=0,
        cruise_speed=1.0,
    )

    command = controller.update(
        feedback(
            100_000_000,
            progress=0.55,
            heading_rad=0.0,
            left=0.0,
            right=0.0,
            angular=0.0,
        )
    )

    assert command.phase is RelativeActionPhase.FINE
    assert command.reason.startswith("overshoot_correction")
    assert command.linear_velocity_m_s == pytest.approx(0.10)


def test_overshoot_corrects_while_moving_without_intermediate_stop() -> None:
    controller = RelativeActionController(
        RelativeActionProfile(correction_max_distance_m=0.12)
    )
    controller.set_tolerances(position_tolerance=0.02, heading_tolerance=0.03)
    controller.begin(
        RelativeActionKind.STRAIGHT,
        1.0,
        start_heading_rad=0.0,
        target_heading_rad=0.0,
        timestamp_ns=0,
        cruise_speed=1.0,
    )

    moving = controller.update(
        feedback(
            100_000_000,
            progress=1.05,
            left=0.04,
            right=0.04,
        )
    )
    assert moving.phase is RelativeActionPhase.FINE
    assert moving.reason.startswith("overshoot_correction")
    assert moving.linear_velocity_m_s == pytest.approx(-0.10)

    stopped = controller.update(
        feedback(
            200_000_000,
            progress=1.05,
            left=0.0,
            right=0.0,
            angular=0.0,
        )
    )
    assert stopped.phase is RelativeActionPhase.FINE
    assert stopped.reason.startswith("overshoot_correction")
    assert stopped.linear_velocity_m_s == pytest.approx(-0.10)


def test_large_overshoot_remains_a_live_fine_correction() -> None:
    controller = RelativeActionController()
    controller.set_tolerances(position_tolerance=0.02, heading_tolerance=0.03)
    controller.begin(
        RelativeActionKind.STRAIGHT,
        1.0,
        start_heading_rad=0.0,
        target_heading_rad=0.0,
        timestamp_ns=0,
        cruise_speed=1.0,
    )

    command = controller.update(
        feedback(
            100_000_000,
            progress=1.09,
            left=0.0,
            right=0.0,
            angular=0.0,
        )
    )

    assert command.phase is RelativeActionPhase.FINE
    assert command.reason.startswith("overshoot_correction")
    assert command.linear_velocity_m_s < 0.0
    assert not command.timed_out


def test_moving_overshoot_correction_does_not_expire_its_local_window() -> None:
    controller = RelativeActionController(
        RelativeActionProfile(correction_max_distance_m=0.12)
    )
    controller.set_tolerances(position_tolerance=0.02, heading_tolerance=0.03)
    controller.begin(
        RelativeActionKind.STRAIGHT,
        1.0,
        start_heading_rad=0.0,
        target_heading_rad=0.0,
        timestamp_ns=0,
        cruise_speed=1.0,
    )

    waiting = controller.update(
        feedback(
            100_000_000,
            progress=1.05,
            left=0.04,
            right=0.04,
        )
    )
    assert waiting.phase is RelativeActionPhase.FINE
    assert waiting.linear_velocity_m_s < 0.0

    command = controller.update(
        feedback(
            700_000_000,
            progress=1.05,
            left=0.04,
            right=0.04,
        )
    )

    assert command.phase is RelativeActionPhase.FINE
    assert command.reason.startswith("overshoot_correction")
    assert command.linear_velocity_m_s < 0.0
    assert not command.timed_out


def test_straight_action_holds_route_heading_and_allows_fine_speed_without_wheel_lift() -> None:
    controller = RelativeActionController(
        RelativeActionProfile(
            fine_linear_speed_m_s=0.04,
            heading_kp_rad_s=2.0,
            heading_max_angular_velocity_rad_s=0.20,
        )
    )
    controller.set_tolerances(position_tolerance=0.0001, heading_tolerance=0.03)
    controller.begin(
        RelativeActionKind.STRAIGHT,
        0.10,
        start_heading_rad=0.0,
        target_heading_rad=0.0,
        timestamp_ns=0,
        cruise_speed=1.0,
    )

    command = controller.update(
        feedback(100_000_000, progress=0.0995, heading_rad=0.10)
    )

    assert command.phase is RelativeActionPhase.FINE
    assert command.linear_velocity_m_s == pytest.approx(0.04)
    assert command.angular_velocity_rad_s == pytest.approx(-0.20)
    assert command.use_zero_min_wheel_velocity


@pytest.mark.parametrize('poll_ms', [5,10])
@pytest.mark.parametrize('direction', [-1,1])
def test_d2_measured_overshoot_uses_profile_instead_of_long_fixed_speed_trim(poll_ms,direction):
    from collections import deque
    # 2010 log: final heading overshoot 0.0784 rad; fixed 0.08 rad/s trim
    # spent most of a second reversing it. Plant includes 80 ms command delay,
    # acceleration and braking rather than instantly following each command.
    profile=RelativeActionProfile(angular_deceleration_rad_s2=1.5,
        command_wait_s=.04,execution_response_s=.04,
        fine_angular_velocity_rad_s=.08,stationary_confirm_time_s=.15)
    controller=RelativeActionController(profile)
    controller.set_tolerances(position_tolerance=.02,heading_tolerance=.02)
    target=direction*.2
    controller.begin(RelativeActionKind.TURN,target,start_heading_rad=0,
                     target_heading_rad=target,timestamp_ns=0,cruise_speed=3)
    dt=poll_ms/1000
    commands=deque([0.]*round(.08/dt))
    angle=target+direction*.0784
    angular=0.
    since=0
    for ms in range(poll_ms,1501,poll_ms):
        requested=commands.popleft()
        accel=34 if abs(requested)>abs(angular) and requested*angular>=0 else 1.5
        angular+=max(-accel*dt,min(accel*dt,requested-angular))
        angle+=angular*dt
        now=ms*1_000_000
        since=(since if since is not None else now) if abs(angular)<.0001 else None
        result=controller.update(feedback(now,progress=direction*angle,heading_rad=angle,
            angular=angular,left=-angular*.1175,right=angular*.1175,
            stationary_since_ns=since,stationary_latest_ns=now))
        assert result.linear_velocity_m_s==0
        commands.append(result.angular_velocity_rad_s)
        if result.complete:
            assert abs(angle-target)<=.02
            assert since is not None
            assert ms<=800
            break
    else:
        pytest.fail(f'Correction did not finish: {result}')


@pytest.mark.parametrize("cruise_speed", [0.5, 0.8])
@pytest.mark.parametrize("stopped_progress", [0.27, 0.35])
def test_constant_speed_push_brakes_once_without_fine_or_reverse(cruise_speed, stopped_progress):
    controller = RelativeActionController(RelativeActionProfile(
        linear_deceleration_m_s2=4.0, stationary_confirm_time_s=0.15,
    ))
    controller.set_tolerances(position_tolerance=0.02, heading_tolerance=0.02)
    controller.begin(RelativeActionKind.STRAIGHT, 0.3, start_heading_rad=0.0,
        target_heading_rad=0.0, timestamp_ns=0, cruise_speed=cruise_speed,
        constant_speed_until_brake=True)
    for ms, progress in ((10, 0.0), (100, 0.1)):
        command = controller.update(feedback(ms*1_000_000, progress=progress,
            left=cruise_speed, right=cruise_speed))
        assert command.linear_velocity_m_s == pytest.approx(cruise_speed)
        assert command.phase is RelativeActionPhase.CRUISE

    command = controller.update(feedback(200_000_000, progress=0.27,
        left=cruise_speed, right=cruise_speed))
    assert command.linear_velocity_m_s == 0.0
    assert command.phase is RelativeActionPhase.SETTLE
    assert not command.complete
    # A smaller braking distance or an overshoot cannot restart the push.
    moving = controller.update(feedback(300_000_000, progress=stopped_progress,
        left=0.02, right=0.02, stationary_since_ns=0,
        stationary_latest_ns=300_000_000))
    assert moving.linear_velocity_m_s == moving.angular_velocity_rad_s == 0.0
    assert not moving.complete
    stale = controller.update(feedback(400_000_000, progress=stopped_progress,
        age_s=0.2, stationary_since_ns=200_000_000,
        stationary_latest_ns=400_000_000))
    assert stale.phase is RelativeActionPhase.WAITING_FEEDBACK
    assert not stale.complete
    unconfirmed = controller.update(feedback(400_000_000, progress=stopped_progress))
    assert not unconfirmed.complete
    stopped = controller.update(feedback(500_000_000, progress=stopped_progress,
        heading_rad=0.1, stationary_since_ns=300_000_000,
        stationary_latest_ns=500_000_000))
    assert stopped.phase is RelativeActionPhase.COMPLETE
    assert stopped.complete
    assert stopped.linear_velocity_m_s == stopped.angular_velocity_rad_s == 0.0

    # A new push clears the brake latch; ordinary straight actions still profile.
    controller.begin(RelativeActionKind.STRAIGHT, 1.0, start_heading_rad=0.0,
        target_heading_rad=0.0, timestamp_ns=600_000_000, cruise_speed=cruise_speed,
        constant_speed_until_brake=True)
    assert controller.update(feedback(610_000_000, progress=0)).linear_velocity_m_s == cruise_speed
    controller.begin(RelativeActionKind.STRAIGHT, 0.3, start_heading_rad=0.0,
        target_heading_rad=0.0, timestamp_ns=700_000_000, cruise_speed=cruise_speed)
    profiled = controller.update(feedback(710_000_000, progress=0.35))
    assert profiled.phase is RelativeActionPhase.FINE
    assert profiled.linear_velocity_m_s < 0.0
