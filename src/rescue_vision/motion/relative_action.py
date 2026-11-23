"""Feedback-controlled relative distance and angle actions.

The controller in this module is deliberately independent of UART, cameras and
the match state machine.  It produces a body-twist target from a relative goal
and measured motion.  ``MotionController`` remains responsible for the final
wheel conversion and acceleration limiting.

The profile is intentionally conservative about the time between a measurement
and a new command.  A stale measurement therefore moves the brake point earlier
instead of making the action look more precise than it is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from rescue_vision.localization.types import normalize_angle
from rescue_vision.motion.approach_speed import (
    alignment_angular_velocity_rad_s,
    angular_speed_limit_rad_s,
)


class RelativeActionKind(str, Enum):
    """The two relative actions used by ``match_nb``."""

    TURN = "turn"
    STRAIGHT = "straight"


class RelativeActionPhase(str, Enum):
    """Progress phase reported to the caller for diagnostics and tests."""

    WAITING_FEEDBACK = "waiting_feedback"
    CRUISE = "cruise"
    BRAKE = "brake"
    FINE = "fine"
    SETTLE = "settle"
    COMPLETE = "complete"
    TIMEOUT = "timeout"


def _finite(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return float(value)


def _positive(value: object, name: str) -> float:
    converted = _finite(value, name)
    if converted <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}.")
    return converted


def _nonnegative(value: object, name: str) -> float:
    converted = _finite(value, name)
    if converted < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}.")
    return converted


@dataclass(frozen=True, slots=True)
class RelativeActionProfile:
    """Limits and timing assumptions for a profiled relative action.

    ``command_wait_s`` is the lower-layer wheel-command refresh period.  The
    separate ``execution_response_s`` accounts for motor/firmware response and
    is expected to be calibrated on the vehicle.  Neither value claims to make
    the final field error zero; they only move the first braking decision to a
    safer side of the goal.
    """

    linear_deceleration_m_s2: float = 1.0
    angular_deceleration_rad_s2: float = 2.0
    command_wait_s: float = 0.04
    execution_response_s: float = 0.04
    max_telemetry_age_s: float = 0.16
    fine_linear_speed_m_s: float = 0.03
    correction_linear_kp_s_inv: float = 2.0
    fine_angular_velocity_rad_s: float = 0.12
    stop_wheel_speed_m_s: float = 0.015
    stop_angular_velocity_rad_s: float = 0.06
    heading_kp_rad_s: float = 2.0
    heading_max_angular_velocity_rad_s: float = 0.25
    correction_max_distance_m: float = 0.08
    correction_max_angle_rad: float = 0.12
    correction_timeout_s: float = 0.50
    action_timeout_s: float = 8.0
    stationary_confirm_time_s: float = 0.03

    def __post_init__(self) -> None:
        for name in (
            "linear_deceleration_m_s2",
            "angular_deceleration_rad_s2",
            "command_wait_s",
            "execution_response_s",
            "max_telemetry_age_s",
            "fine_linear_speed_m_s",
            "correction_linear_kp_s_inv",
            "fine_angular_velocity_rad_s",
            "stop_wheel_speed_m_s",
            "stop_angular_velocity_rad_s",
            "heading_kp_rad_s",
            "heading_max_angular_velocity_rad_s",
            "correction_max_distance_m",
            "correction_max_angle_rad",
            "correction_timeout_s",
            "action_timeout_s",
        ):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        object.__setattr__(
            self,
            "stationary_confirm_time_s",
            _nonnegative(self.stationary_confirm_time_s, "stationary_confirm_time_s"),
        )


@dataclass(frozen=True, slots=True)
class RelativeActionFeedback:
    """One control-cycle observation for :class:`RelativeActionController`.

    ``progress`` is signed in the action's forward direction: positive means
    progress toward the configured target, regardless of whether the physical
    action is forward/behind or left/right.  The wheel speeds and gyro speed
    are measured values, not commands. Angular velocity uses calibrated body
    yaw (counterclockwise positive), matching ``heading_rad``.
    """

    timestamp_ns: int
    progress: float
    heading_rad: float | None
    left_wheel_velocity_m_s: float | None
    right_wheel_velocity_m_s: float | None
    angular_velocity_rad_s: float | None
    telemetry_age_s: float | None
    stationary_since_ns: int | None
    stationary_latest_ns: int | None

    def __post_init__(self) -> None:
        if (
            isinstance(self.timestamp_ns, bool)
            or not isinstance(self.timestamp_ns, int)
            or self.timestamp_ns < 0
        ):
            raise ValueError("timestamp_ns must be a non-negative integer.")
        object.__setattr__(self, "progress", _finite(self.progress, "progress"))
        if self.heading_rad is not None:
            object.__setattr__(
                self, "heading_rad", _finite(self.heading_rad, "heading_rad")
            )
        for name in (
            "left_wheel_velocity_m_s",
            "right_wheel_velocity_m_s",
            "angular_velocity_rad_s",
            "telemetry_age_s",
        ):
            value = getattr(self, name)
            if value is not None:
                converted = _finite(value, name)
                if name == "telemetry_age_s" and converted < 0.0:
                    raise ValueError(f"{name} must be non-negative, got {value!r}.")
                object.__setattr__(self, name, converted)
        for name in ("stationary_since_ns", "stationary_latest_ns"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer or None.")


@dataclass(frozen=True, slots=True)
class RelativeActionCommand:
    """Controller output and diagnostics for one action step."""

    linear_velocity_m_s: float
    angular_velocity_rad_s: float
    phase: RelativeActionPhase
    complete: bool
    timed_out: bool
    reason: str
    position_error: float
    heading_error_rad: float | None
    braking_distance: float
    telemetry_delay_s: float
    use_zero_min_wheel_velocity: bool

    def __post_init__(self) -> None:
        for name in (
            "linear_velocity_m_s",
            "angular_velocity_rad_s",
            "position_error",
            "braking_distance",
            "telemetry_delay_s",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.heading_error_rad is not None:
            object.__setattr__(
                self,
                "heading_error_rad",
                _finite(self.heading_error_rad, "heading_error_rad"),
            )
        if not isinstance(self.phase, RelativeActionPhase):
            raise ValueError("phase must be a RelativeActionPhase.")
        if not isinstance(self.complete, bool) or not isinstance(self.timed_out, bool):
            raise ValueError("complete and timed_out must be booleans.")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("reason must be a non-empty string.")


class RelativeActionController:
    """Generate a trapezoid-like relative action target with feedback closure.

    The profile is velocity-command based rather than a motor-position PID:
    the encoder/IMU measurements close the position loop, while
    ``MotionController`` supplies the final body-to-wheel acceleration ramp.
    """

    def __init__(self, profile: RelativeActionProfile | None = None) -> None:
        self.profile = profile or RelativeActionProfile()
        self._kind: RelativeActionKind | None = None
        self._target_signed = 0.0
        self._target_abs = 0.0
        self._cruise_speed = 0.0
        self._start_heading_rad: float | None = None
        self._target_heading_rad: float | None = None
        self._started_ns: int | None = None
        self._last_linear_command_m_s = 0.0
        self._last_angular_command_rad_s = 0.0
        self._pivot_track_m: float | None = None
        self._exit_speed_m_s = 0.0
        self._constant_speed_until_brake = False
        self._stop_on_arrival = False
        self._straight_linear_acceleration_m_s2 = 0.0
        self._braking_distance_reduction_m = 0.0
        self._braking_latched = False
        self._turn_settling = False
        self._turn_brake_until_ns = 0
        self._turn_fine_since_ns: int | None = None

    @property
    def active(self) -> bool:
        return self._kind is not None

    @property
    def kind(self) -> RelativeActionKind | None:
        return self._kind

    @property
    def target_heading_rad(self) -> float | None:
        return self._target_heading_rad

    def begin(
        self,
        kind: RelativeActionKind,
        target_signed: float,
        *,
        start_heading_rad: float,
        timestamp_ns: int,
        cruise_speed: float,
        target_heading_rad: float | None = None,
        pivot_track_m: float | None = None,
        exit_speed_m_s: float = 0.0,
        constant_speed_until_brake: bool = False,
        stop_on_arrival: bool = False,
        straight_linear_acceleration_m_s2: float = 0.0,
        braking_distance_reduction_m: float = 0.0,
    ) -> None:
        """Start an action; ``stop_on_arrival`` accepts a straight's stopped landing.

        With that option, first entering the distance tolerance or passing the
        endpoint latches zero twist. Completion still requires valid motion
        feedback and continuous stationarity, without endpoint/heading trims.
        Combined with ``constant_speed_until_brake``, cruise switches to the
        distance profile at the predicted brake point and stops on encoder arrival.
        """
        if not isinstance(kind, RelativeActionKind):
            raise TypeError("kind must be a RelativeActionKind.")
        if constant_speed_until_brake and kind is not RelativeActionKind.STRAIGHT:
            raise ValueError(f"Constant-speed push requires STRAIGHT, got {kind.value}.")
        if stop_on_arrival and kind is not RelativeActionKind.STRAIGHT:
            raise ValueError(f"Stop-on-arrival requires STRAIGHT, got {kind.value}.")
        target = _finite(target_signed, "target_signed")
        if abs(target) <= 0.0:
            raise ValueError("target_signed must be non-zero.")
        heading = _finite(start_heading_rad, "start_heading_rad")
        cruise = _positive(cruise_speed, "cruise_speed")
        brake_reduction = _nonnegative(braking_distance_reduction_m, "braking_distance_reduction_m")
        straight_acceleration = _nonnegative(straight_linear_acceleration_m_s2, "straight_linear_acceleration_m_s2")
        exit_speed = _nonnegative(exit_speed_m_s, "exit_speed_m_s")
        if pivot_track_m is not None:
            pivot_track_m = _positive(pivot_track_m, "pivot_track_m")
            if kind is not RelativeActionKind.TURN or target <= 0.0:
                raise ValueError("Left pivot requires a positive TURN target.")
            if exit_speed > cruise * pivot_track_m:
                raise ValueError("exit_speed_m_s exceeds pivot wheel cruise speed.")
        elif exit_speed:
            raise ValueError("exit_speed_m_s requires pivot_track_m.")
        if (
            isinstance(timestamp_ns, bool)
            or not isinstance(timestamp_ns, int)
            or timestamp_ns < 0
        ):
            raise ValueError("timestamp_ns must be a non-negative integer.")
        if target_heading_rad is None:
            target_heading = normalize_angle(heading + target)
        else:
            target_heading = normalize_angle(
                _finite(target_heading_rad, "target_heading_rad")
            )
        self._kind = kind
        self._pivot_track_m = pivot_track_m
        self._exit_speed_m_s = exit_speed
        self._constant_speed_until_brake = constant_speed_until_brake
        self._stop_on_arrival = stop_on_arrival
        self._straight_linear_acceleration_m_s2 = straight_acceleration
        self._braking_distance_reduction_m = brake_reduction
        self._braking_latched = False
        self._turn_settling = False
        self._turn_brake_until_ns = 0
        self._turn_fine_since_ns = None
        self._target_signed = target
        self._target_abs = abs(target)
        self._cruise_speed = cruise
        self._start_heading_rad = heading
        self._target_heading_rad = target_heading
        self._started_ns = timestamp_ns
        self._last_linear_command_m_s = 0.0
        self._last_angular_command_rad_s = 0.0

    def reset(self) -> None:
        self._kind = None
        self._pivot_track_m = None
        self._exit_speed_m_s = 0.0
        self._constant_speed_until_brake = False
        self._stop_on_arrival = False
        self._straight_linear_acceleration_m_s2 = 0.0
        self._braking_distance_reduction_m = 0.0
        self._braking_latched = False
        self._turn_settling = False
        self._turn_brake_until_ns = 0
        self._turn_fine_since_ns = None
        self._target_signed = 0.0
        self._target_abs = 0.0
        self._cruise_speed = 0.0
        self._start_heading_rad = None
        self._target_heading_rad = None
        self._started_ns = None
        self._last_linear_command_m_s = 0.0
        self._last_angular_command_rad_s = 0.0

    def resume_after_external_motion(self) -> None:
        """Recheck arrival after recovery, preserving the goal and original deadline."""
        self._braking_latched = False
        self._turn_settling = False
        self._turn_brake_until_ns = 0
        self._turn_fine_since_ns = None
        self._last_linear_command_m_s = 0.0
        self._last_angular_command_rad_s = 0.0

    def update(
        self, feedback: RelativeActionFeedback, *, straight_steering_offset_rad: float = 0.0,
        alignment_heading_rad: float | None = None,
    ) -> RelativeActionCommand:
        """Update the action, optionally tracking the live absolute heading of a turn."""
        if not self.active:
            raise RuntimeError("begin() must be called before update().")
        assert self._kind is not None
        assert self._started_ns is not None
        elapsed_s = max(0.0, (feedback.timestamp_ns - self._started_ns) / 1e9)
        heading_error = self._heading_error(feedback.heading_rad)
        if alignment_heading_rad is not None and feedback.heading_rad is not None:
            heading_error = normalize_angle(alignment_heading_rad - feedback.heading_rad)
        position_error = self._target_abs - feedback.progress
        measured_speed = self._measured_speed(feedback)
        telemetry_delay_s = self._telemetry_delay(feedback)
        braking_distance = self._braking_distance(measured_speed, telemetry_delay_s)
        position_tolerance = self._position_tolerance()
        heading_tolerance = self._heading_tolerance()
        stopped = self._stopped(feedback)

        if elapsed_s >= self.profile.action_timeout_s:
            return self._command(
                0.0,
                0.0,
                RelativeActionPhase.TIMEOUT,
                reason="action_timeout",
                position_error=position_error,
                heading_error=heading_error,
                braking_distance=braking_distance,
                telemetry_delay_s=telemetry_delay_s,
                timed_out=True,
            )

        if (feedback.telemetry_age_s is None
                or feedback.telemetry_age_s > self.profile.max_telemetry_age_s
                or feedback.heading_rad is None
                or feedback.angular_velocity_rad_s is None
                or feedback.left_wheel_velocity_m_s is None
                or feedback.right_wheel_velocity_m_s is None):
            return self._command(
                0.0, 0.0, RelativeActionPhase.WAITING_FEEDBACK,
                reason="critical_motion_feedback_unavailable",
                position_error=position_error, heading_error=heading_error,
                braking_distance=braking_distance, telemetry_delay_s=telemetry_delay_s,
            )

        if alignment_heading_rad is not None:
            assert heading_error is not None and feedback.angular_velocity_rad_s is not None
            return self._continuous_alignment(
                heading_error, feedback.angular_velocity_rad_s, telemetry_delay_s, stopped,
            )

        stationary = self._stationary_confirmed(feedback)
        if self._stop_on_arrival:
            # D1 hands the actual stopped pose to visual calibration. Keep
            # the approach profile, but never restart or trim after arrival.
            self._braking_latched |= position_error <= position_tolerance
            if self._braking_latched:
                complete = stopped and stationary
                return self._command(
                    0.0, 0.0,
                    RelativeActionPhase.COMPLETE if complete else RelativeActionPhase.SETTLE,
                    reason=("arrival_stopped_accept_actual_pose" if complete else
                            "arrival_braking:" + self._settle_reason(feedback, stopped, stationary)),
                    position_error=position_error, heading_error=heading_error,
                    braking_distance=braking_distance, telemetry_delay_s=telemetry_delay_s,
                    complete=complete,
                )

        if self._constant_speed_until_brake:
            # Push at the configured speed, then brake once using the actual
            # speed/delay estimate. No fine crawl, restart or reverse correction.
            # The requested cruise speed can exceed actual speed while the
            # lower controller accelerates. Using it as a speed floor would
            # brake a short push almost at its start, before cargo moves.
            assert feedback.left_wheel_velocity_m_s is not None
            assert feedback.right_wheel_velocity_m_s is not None
            push_speed = abs(0.5 * (feedback.left_wheel_velocity_m_s
                                    + feedback.right_wheel_velocity_m_s))
            if self._stop_on_arrival:
                # A short straight can still be accelerating while the next
                # wheel command is in flight. Reserve that travel and brake tail.
                future_speed = max(push_speed, min(self._cruise_speed,
                    push_speed + self._straight_linear_acceleration_m_s2 * telemetry_delay_s))
                braking_distance = (0.5 * (push_speed + future_speed) * telemetry_delay_s
                    + future_speed**2 / (2.0 * self.profile.linear_deceleration_m_s2))
                if position_error > braking_distance:
                    return self._command(
                        math.copysign(self._cruise_speed, self._target_signed),
                        self._heading_command(heading_error), RelativeActionPhase.CRUISE,
                        reason="constant_speed_straight", position_error=position_error,
                        heading_error=heading_error, braking_distance=braking_distance,
                        telemetry_delay_s=telemetry_delay_s,
                    )
                self._constant_speed_until_brake = False
                measured_speed = push_speed
            else:
                # Delivery pushes use predicted stopping distance directly.
                braking_distance = max(0.0, self._braking_distance(push_speed, telemetry_delay_s)
                                       - self._braking_distance_reduction_m)
                self._braking_latched |= position_error <= braking_distance
                complete = self._braking_latched and stopped and stationary
                if self._braking_latched:
                    linear, angular = 0.0, 0.0
                    phase = RelativeActionPhase.COMPLETE if complete else RelativeActionPhase.SETTLE
                    reason = ("constant_speed_push_stopped" if complete else
                              "constant_speed_push_braking:" + self._settle_reason(feedback, stopped, stationary))
                else:
                    linear = math.copysign(self._cruise_speed, self._target_signed)
                    angular = self._heading_command(heading_error)
                    phase = RelativeActionPhase.CRUISE
                    reason = "constant_speed_push"
                reason += f":brake_reduction_m={self._braking_distance_reduction_m:.4f}"
                return self._command(
                    linear, angular, phase, reason=reason, complete=complete,
                    position_error=position_error, heading_error=heading_error,
                    braking_distance=braking_distance, telemetry_delay_s=telemetry_delay_s,
                )

        if self._pivot_track_m is not None and self._exit_speed_m_s > 0.0:
            return self._rolling_pivot_command(
                feedback, position_error, heading_error, measured_speed,
                braking_distance, telemetry_delay_s,
            )

        if self._kind is RelativeActionKind.TURN:
            assert heading_error is not None
            assert feedback.angular_velocity_rad_s is not None
            angular = feedback.angular_velocity_rad_s
            residual = (angular * telemetry_delay_s
                        + angular * abs(angular) / (2.0 * self.profile.angular_deceleration_rad_s2))
            direction = math.copysign(1.0, self._target_signed)
            predicted_position_error = position_error - direction * residual
            predicted_heading_error = normalize_angle(heading_error - residual)
            inside = abs(position_error) <= position_tolerance and abs(heading_error) <= heading_tolerance
            # Aim at the inner half of the band; a prediction on its edge
            # otherwise leaves a tiny stopped residual and another whole
            # command/brake/confirmation cycle.
            landing_inside = (abs(predicted_position_error) <= position_tolerance * 0.5
                              and abs(predicted_heading_error) <= heading_tolerance * 0.5)
            braking_reaches_band = (
                direction * residual * position_error > 0.0
                and residual * heading_error > 0.0
                and abs(residual) >= abs(position_error) - position_tolerance * 0.5
                and abs(residual) >= abs(heading_error) - heading_tolerance * 0.5
            )
            pending = self._last_angular_command_rad_s
            if 0.0 < abs(pending) <= self.profile.fine_angular_velocity_rad_s:
                if self._turn_fine_since_ns is None:
                    self._turn_fine_since_ns = feedback.timestamp_ns
            else:
                self._turn_fine_since_ns = None
            pending_residual = (pending * telemetry_delay_s
                                + pending * abs(pending) / (2.0 * self.profile.angular_deceleration_rad_s2))
            fine_pulse_reaches_band = (
                0.0 < abs(pending) <= self.profile.fine_angular_velocity_rad_s
                # Give the pulse one actual command-refresh period. A single
                # 5 ms poll can otherwise be cancelled before UART sends it.
                and self._turn_fine_since_ns is not None
                and feedback.timestamp_ns - self._turn_fine_since_ns >= self.profile.command_wait_s * 1e9
                and direction * pending_residual * position_error > 0.0
                and pending_residual * heading_error > 0.0
                and abs(pending_residual) >= abs(position_error) - position_tolerance
                and abs(pending_residual) >= abs(heading_error) - heading_tolerance
            )
            if not self._turn_settling and (inside or landing_inside or braking_reaches_band or fine_pulse_reaches_band):
                self._turn_settling = True
                self._turn_brake_until_ns = feedback.timestamp_ns + round(telemetry_delay_s * 1e9)
            if self._turn_settling:
                # A delayed motor can cross the narrow band while braking.
                # Hold the brake through that tail rather than launch another
                # opposite fine-speed pulse on every crossing. Only an actual
                # stationary sample decides whether another correction is due.
                brake_arrived = feedback.timestamp_ns >= self._turn_brake_until_ns
                if brake_arrived and stopped and feedback.stationary_since_ns is not None and not inside:
                    self._turn_settling = False
                else:
                    complete = brake_arrived and inside and stopped and stationary
                    return self._command(
                        0.0, 0.0,
                        RelativeActionPhase.COMPLETE if complete else RelativeActionPhase.SETTLE,
                        reason=("position_heading_and_stationary_ok" if complete else
                                f"turn_braking_to_heading:brake_until_ns={self._turn_brake_until_ns}:"
                                + self._settle_reason(feedback, stopped, stationary)),
                        position_error=position_error, heading_error=heading_error,
                        braking_distance=braking_distance, telemetry_delay_s=telemetry_delay_s,
                        complete=complete,
                    )

        if position_error < -position_tolerance:
            # Correct through zero without an intermediate stop gate. The
            # lower motion controller still applies its deceleration and
            # direction-change ramp, so this requests progress immediately
            # without commanding an abrupt wheel reversal.
            return self._fine_command(
                feedback,
                position_error=position_error,
                heading_error=heading_error,
                braking_distance=braking_distance,
                telemetry_delay_s=telemetry_delay_s,
                correction=True,
            )

        position_ok = abs(position_error) <= position_tolerance
        heading_ok = (
            heading_error is not None and abs(heading_error) <= heading_tolerance
        )
        if position_ok and heading_ok:
            if stopped and stationary:
                return self._command(
                    0.0,
                    0.0,
                    RelativeActionPhase.COMPLETE,
                    reason="position_heading_and_stationary_ok",
                    position_error=position_error,
                    heading_error=heading_error,
                    braking_distance=braking_distance,
                    telemetry_delay_s=telemetry_delay_s,
                    complete=True,
                )
            return self._command(
                0.0,
                0.0,
                RelativeActionPhase.SETTLE,
                reason=self._settle_reason(feedback, stopped, stationary),
                position_error=position_error,
                heading_error=heading_error,
                braking_distance=braking_distance,
                telemetry_delay_s=telemetry_delay_s,
            )

        if position_ok and self._kind is RelativeActionKind.TURN:
            # A turn has two independent completion gates: accumulated angle
            # and final heading.  The angle can be inside its wider tolerance
            # while the heading is still outside the route tolerance (this is
            # exactly the small overshoot case).  Request the bounded trim
            # immediately; MotionController decelerates the existing motion
            # and ramps through the direction change without a zero-command
            # stop gate.
            assert heading_error is not None
            return self._command(
                0.0,
                self._heading_trim_command(heading_error, feedback, telemetry_delay_s),
                RelativeActionPhase.FINE,
                reason="angle_ok_heading_trim",
                position_error=position_error,
                heading_error=heading_error,
                braking_distance=braking_distance,
                telemetry_delay_s=telemetry_delay_s,
            )

        if position_ok and self._kind is RelativeActionKind.STRAIGHT:
            # Keep progressing toward the requested heading instead of
            # waiting at zero for a separate stopped state.  The lower layer
            # remains the sole authority for the physical acceleration ramp.
            assert heading_error is not None
            return self._command(
                0.0,
                self._heading_trim_command(heading_error, feedback, telemetry_delay_s),
                RelativeActionPhase.FINE,
                reason="distance_ok_heading_trim",
                position_error=position_error,
                heading_error=heading_error,
                braking_distance=braking_distance,
                telemetry_delay_s=telemetry_delay_s,
            )

        if self._kind is RelativeActionKind.STRAIGHT:
            linear = self._profiled_linear_command(
                position_error, measured_speed, telemetry_delay_s
            )
            if self._stop_on_arrival and self._straight_linear_acceleration_m_s2:
                deceleration = self.profile.linear_deceleration_m_s2
                cap = deceleration * (
                    math.sqrt(telemetry_delay_s**2 + 2.0 * position_error / deceleration)
                    - telemetry_delay_s
                )
                linear = min(linear, max(self.profile.fine_linear_speed_m_s, cap))
            assert heading_error is not None
            steering_error = normalize_angle(heading_error + straight_steering_offset_rad)
            angular = self._heading_command(steering_error)
            phase = (
                RelativeActionPhase.FINE
                if linear <= self.profile.fine_linear_speed_m_s + 1e-12
                else (
                    RelativeActionPhase.BRAKE
                    if position_error <= braking_distance
                    else RelativeActionPhase.CRUISE
                )
            )
            return self._command(
                math.copysign(linear, self._target_signed),
                angular,
                phase,
                reason=(
                    "fine_distance_feedback"
                    if phase is RelativeActionPhase.FINE
                    else (
                        "braking_distance_feedback"
                        if phase is RelativeActionPhase.BRAKE
                        else "cruise"
                    )
                ),
                position_error=position_error,
                heading_error=heading_error,
                braking_distance=braking_distance,
                telemetry_delay_s=telemetry_delay_s,
            )

        angular = self._profiled_angular_command(
            position_error, measured_speed, telemetry_delay_s
        )
        phase = (
            RelativeActionPhase.FINE
            if angular <= self.profile.fine_angular_velocity_rad_s + 1e-12
            else (
                RelativeActionPhase.BRAKE
                if position_error <= braking_distance
                else RelativeActionPhase.CRUISE
            )
        )
        return self._command(
            0.0,
            math.copysign(angular, self._target_signed),
            phase,
            reason=(
                "fine_angle_feedback"
                if phase is RelativeActionPhase.FINE
                else (
                    "braking_distance_feedback"
                    if phase is RelativeActionPhase.BRAKE
                    else "cruise"
                )
            ),
            position_error=position_error,
            heading_error=heading_error,
            braking_distance=braking_distance,
            telemetry_delay_s=telemetry_delay_s,
        )

    def _continuous_alignment(
        self, error: float, measured: float, delay_s: float, stopped: bool,
    ) -> RelativeActionCommand:
        tolerance = self._heading_tolerance()
        deceleration = self.profile.angular_deceleration_rad_s2
        braking_arc = measured * (delay_s + abs(measured) / (2.0 * deceleration))
        landing_error = normalize_angle(error - braking_arc)
        angular = alignment_angular_velocity_rad_s(
            error, measured, tolerance_rad=tolerance, max_rad_s=self._cruise_speed,
            min_rad_s=self.profile.fine_angular_velocity_rad_s,
            # Allow time for the speed change to reach the wheels before
            # commanding the next part of the approach to the heading.
            gain_s_inv=0.5 / delay_s,
            deceleration_rad_s2=deceleration, response_delay_s=delay_s,
        )
        complete = stopped and abs(error) <= tolerance and abs(landing_error) <= tolerance
        if complete:
            phase = RelativeActionPhase.COMPLETE
        elif angular == 0.0:
            phase = RelativeActionPhase.SETTLE
        elif abs(angular) == self._cruise_speed:
            phase = RelativeActionPhase.CRUISE
        else:
            phase = RelativeActionPhase.BRAKE
        return self._command(
            0.0, angular, phase, complete=complete,
            reason=f"heading_alignment:gyro={measured:.4f},landing_error={landing_error:.4f}",
            position_error=error, heading_error=error,
            braking_distance=abs(braking_arc), telemetry_delay_s=delay_s,
        )

    def _position_tolerance(self) -> float:
        # The caller encodes the action tolerance in the profile's target
        # domain by setting it immediately before begin().  The two defaults
        # below are deliberately small and are replaced by the NB adapter.
        return self._configured_position_tolerance

    def _heading_tolerance(self) -> float:
        return self._configured_heading_tolerance

    @property
    def _configured_position_tolerance(self) -> float:
        return getattr(self, "_position_tolerance_value", 0.01)

    @property
    def _configured_heading_tolerance(self) -> float:
        return getattr(self, "_heading_tolerance_value", 0.03)

    def set_tolerances(
        self,
        *,
        position_tolerance: float,
        heading_tolerance: float,
    ) -> None:
        """Set tolerances for the next/current action in its native units."""

        self._position_tolerance_value = _positive(
            position_tolerance, "position_tolerance"
        )
        self._heading_tolerance_value = _positive(
            heading_tolerance, "heading_tolerance"
        )

    def _heading_error(self, heading_rad: float | None) -> float | None:
        if heading_rad is None or self._target_heading_rad is None:
            return None
        return normalize_angle(self._target_heading_rad - heading_rad)

    def _measured_speed(self, feedback: RelativeActionFeedback) -> float:
        if self._kind is RelativeActionKind.TURN:
            measured = feedback.angular_velocity_rad_s
            fallback = self._last_angular_command_rad_s
        else:
            if (
                feedback.left_wheel_velocity_m_s is None
                or feedback.right_wheel_velocity_m_s is None
            ):
                measured = None
            else:
                measured = 0.5 * (
                    feedback.left_wheel_velocity_m_s
                    + feedback.right_wheel_velocity_m_s
                )
            fallback = self._last_linear_command_m_s
        if measured is None:
            return abs(fallback)
        # A fresh encoder/gyro value can still lag the wheel command by the
        # UART/firmware response time.  Use the larger of measured and the
        # last command for braking, so a low instantaneous sample cannot move
        # the brake point dangerously close to the goal.  The telemetry age is
        # still included separately in ``_telemetry_delay``.
        return max(abs(measured), abs(fallback))

    def _telemetry_delay(self, feedback: RelativeActionFeedback) -> float:
        age = feedback.telemetry_age_s
        measured_age = (
            self.profile.max_telemetry_age_s
            if age is None
            else max(age, 0.0)
        )
        return measured_age + self.profile.command_wait_s + self.profile.execution_response_s

    def _braking_distance(self, speed: float, telemetry_delay_s: float) -> float:
        deceleration = (
            self.profile.angular_deceleration_rad_s2
            if self._kind is RelativeActionKind.TURN
            else self.profile.linear_deceleration_m_s2
        )
        return speed * telemetry_delay_s + speed * speed / (2.0 * deceleration)

    def _profiled_linear_command(
        self, position_error: float, speed: float, telemetry_delay_s: float
    ) -> float:
        if position_error <= self._position_tolerance():
            return 0.0
        safe_distance = max(0.0, position_error - speed * telemetry_delay_s)
        safe_speed = math.sqrt(2.0 * self.profile.linear_deceleration_m_s2 * safe_distance)
        if safe_speed <= self.profile.fine_linear_speed_m_s:
            return self.profile.fine_linear_speed_m_s
        return min(self._cruise_speed, safe_speed)

    def _linear_correction_command(
        self, distance_m: float, speed: float, telemetry_delay_s: float
    ) -> float:
        """Scale the return speed with distance, within the action/braking limits."""
        proportional_speed = max(
            self.profile.fine_linear_speed_m_s,
            self.profile.correction_linear_kp_s_inv * distance_m,
        )
        return min(
            self._cruise_speed,
            proportional_speed,
            self._profiled_linear_command(distance_m, speed, telemetry_delay_s),
        )

    def _profiled_angular_command(
        self, position_error: float, speed: float, telemetry_delay_s: float
    ) -> float:
        if position_error <= self._position_tolerance():
            return 0.0
        deceleration = self.profile.angular_deceleration_rad_s2
        safe_distance = max(0.0, position_error - self._position_tolerance())
        # Bound the requested velocity's own travel during command latency as
        # well as its braking arc. Using only measured speed here launches a
        # short turn too fast from rest and pays for a slow reverse correction.
        safe_speed = deceleration * (
            math.sqrt(telemetry_delay_s**2 + 2.0*safe_distance/deceleration)
            - telemetry_delay_s
        )
        measured_bound = math.sqrt(2.0*deceleration*max(
            0.0, safe_distance - speed*telemetry_delay_s))
        safe_speed = min(safe_speed, measured_bound)
        if safe_speed <= self.profile.fine_angular_velocity_rad_s:
            return self.profile.fine_angular_velocity_rad_s
        return min(self._cruise_speed, safe_speed)

    def _rolling_pivot_command(
        self,
        feedback: RelativeActionFeedback,
        position_error: float,
        heading_error: float | None,
        speed: float,
        braking_distance: float,
        delay_s: float,
    ) -> RelativeActionCommand:
        """Keep the left wheel zero until a bounded moving handoff is possible.

        The right wheel slows to exit speed. Completion predicts the residual
        yaw while the left catches up; the next straight closes heading error.
        This is a moving handoff, never a claim of stationary completion.
        """
        assert self._pivot_track_m is not None
        assert heading_error is not None
        assert feedback.angular_velocity_rad_s is not None
        assert feedback.left_wheel_velocity_m_s is not None
        assert feedback.right_wheel_velocity_m_s is not None
        tolerance = min(self._position_tolerance(), self._heading_tolerance())
        angular = feedback.angular_velocity_rad_s
        residual = (max(0.0, angular) * delay_s
                    + max(0.0, angular) ** 2 / (2.0 * self.profile.angular_deceleration_rad_s2))
        exit_angular = self._exit_speed_m_s / self._pivot_track_m
        wheel_tolerance = self.profile.stop_wheel_speed_m_s
        complete = (
            abs(position_error) <= self._position_tolerance()
            and abs(heading_error) <= self._heading_tolerance()
            and abs(position_error - residual) <= self._position_tolerance()
            and abs(heading_error - residual) <= self._heading_tolerance()
            and 0.0 <= angular <= exit_angular * 1.2
            and abs(feedback.left_wheel_velocity_m_s) <= wheel_tolerance
            and abs(feedback.right_wheel_velocity_m_s - self._exit_speed_m_s) <= wheel_tolerance
        )
        if complete:
            return self._command(
                self._exit_speed_m_s, 0.0, RelativeActionPhase.COMPLETE,
                reason="pivot_moving_handoff", complete=True,
                position_error=position_error, heading_error=heading_error,
                braking_distance=braking_distance, telemetry_delay_s=delay_s,
            )
        if min(position_error, heading_error) < -tolerance:
            return self._command(
                0.0, 0.0, RelativeActionPhase.TIMEOUT,
                reason="pivot_handoff_missed", timed_out=True,
                position_error=position_error, heading_error=heading_error,
                braking_distance=braking_distance, telemetry_delay_s=delay_s,
            )
        remaining = max(0.0, min(position_error, heading_error))
        # Use the terminal wheel speed as a floor; do not stop and restart
        # the right wheel between the pivot and the following straight.
        safe = math.sqrt(2.0 * self.profile.angular_deceleration_rad_s2
                         * max(0.0, remaining - speed * delay_s))
        target_angular = min(self._cruise_speed, max(exit_angular, safe))
        phase = (RelativeActionPhase.FINE if target_angular <= exit_angular
                 else RelativeActionPhase.BRAKE if target_angular < self._cruise_speed
                 else RelativeActionPhase.CRUISE)
        return self._command(
            0.0, target_angular, phase, reason="left_wheel_pivot",
            position_error=position_error, heading_error=heading_error,
            braking_distance=braking_distance, telemetry_delay_s=delay_s,
        )

    def _heading_command(self, heading_error: float | None) -> float:
        if heading_error is None:
            return 0.0
        if abs(heading_error) < 1e-12:
            return 0.0
        return max(
            -self.profile.heading_max_angular_velocity_rad_s,
            min(
                self.profile.heading_max_angular_velocity_rad_s,
                self.profile.heading_kp_rad_s * heading_error,
            ),
        )

    def _heading_trim_command(self, heading_error: float, feedback: RelativeActionFeedback,
                              telemetry_delay_s: float) -> float:
        """Correct large errors promptly, taper against angular braking distance."""
        remaining = max(0.0, abs(heading_error) - self._heading_tolerance())
        measured_speed = max(abs(feedback.angular_velocity_rad_s or 0.0),
                             abs(self._last_angular_command_rad_s))
        safe_speed = angular_speed_limit_rad_s(
            remaining, measured_speed, self.profile.angular_deceleration_rad_s2,
            telemetry_delay_s,
        )
        # The configured fine speed remains the small-error motion floor.
        # Large heading errors use the existing heading limit, not the fine
        # speed cap that made the 2148 opening wait until its timeout.
        magnitude = min(self.profile.heading_max_angular_velocity_rad_s,
            max(self.profile.fine_angular_velocity_rad_s,
                min(abs(self.profile.heading_kp_rad_s*heading_error), safe_speed)))
        if magnitude <= 0.0:
            return 0.0
        return math.copysign(magnitude, heading_error)

    def _stopped(self, feedback: RelativeActionFeedback) -> bool:
        left = feedback.left_wheel_velocity_m_s
        right = feedback.right_wheel_velocity_m_s
        if left is None or right is None:
            return False
        if max(abs(left), abs(right)) > self.profile.stop_wheel_speed_m_s:
            return False
        angular = feedback.angular_velocity_rad_s
        return angular is not None and abs(angular) <= self.profile.stop_angular_velocity_rad_s

    def _stationary_confirmed(self, feedback: RelativeActionFeedback) -> bool:
        since = feedback.stationary_since_ns
        latest = feedback.stationary_latest_ns
        if since is None or latest is None or self._started_ns is None:
            return False
        # A continuously stationary vehicle remains stationary across actions.
        # Require a fresh sample, but never move the physical stop origin.
        if latest < self._started_ns or latest > feedback.timestamp_ns or since > latest:
            return False
        if feedback.telemetry_age_s is None or feedback.telemetry_age_s > self.profile.max_telemetry_age_s:
            return False
        observed_duration_s = max(0.0, (latest - since) / 1e9)
        return observed_duration_s >= self.profile.stationary_confirm_time_s

    def _settle_reason(
        self,
        feedback: RelativeActionFeedback,
        stopped: bool,
        stationary: bool,
    ) -> str:
        return (
            "settle_waiting_"
            f"{'speed_ok' if stopped else 'speed'}_"
            f"{'stationary_ok' if stationary else 'new_telemetry'}"
        )

    def _fine_command(
        self,
        feedback: RelativeActionFeedback,
        *,
        position_error: float,
        heading_error: float | None,
        braking_distance: float,
        telemetry_delay_s: float,
        correction: bool,
    ) -> RelativeActionCommand:
        if self._kind is RelativeActionKind.TURN:
            correction_direction = 1.0 if position_error >= 0.0 else -1.0
            angular = math.copysign(
                self._profiled_angular_command(
                    abs(position_error), abs(feedback.angular_velocity_rad_s or 0.0),
                    telemetry_delay_s),
                self._target_signed * correction_direction,
            )
            return self._command(
                0.0,
                angular,
                RelativeActionPhase.FINE,
                reason="overshoot_correction" if correction else "fine_turn",
                position_error=position_error,
                heading_error=heading_error,
                braking_distance=braking_distance,
                telemetry_delay_s=telemetry_delay_s,
            )
        linear = self._linear_correction_command(
            abs(position_error), self._measured_speed(feedback), telemetry_delay_s
        )
        correction_direction = 1.0 if position_error >= 0.0 else -1.0
        linear = math.copysign(
            linear,
            self._target_signed * correction_direction,
        )
        return self._command(
            linear,
            self._heading_command(heading_error),
            RelativeActionPhase.FINE,
            reason="overshoot_correction" if correction else "fine_straight",
            position_error=position_error,
            heading_error=heading_error,
            braking_distance=braking_distance,
            telemetry_delay_s=telemetry_delay_s,
        )

    def _command(
        self,
        linear: float,
        angular: float,
        phase: RelativeActionPhase,
        *,
        reason: str,
        position_error: float,
        heading_error: float | None,
        braking_distance: float,
        telemetry_delay_s: float,
        complete: bool = False,
        timed_out: bool = False,
    ) -> RelativeActionCommand:
        if self._pivot_track_m is not None and angular != 0.0:
            linear = angular * self._pivot_track_m / 2.0
        self._last_linear_command_m_s = linear
        self._last_angular_command_rad_s = angular
        heading_text = (
            "none" if heading_error is None else f"{heading_error:.4f}"
        )
        return RelativeActionCommand(
            linear_velocity_m_s=linear,
            angular_velocity_rad_s=angular,
            phase=phase,
            complete=complete,
            timed_out=timed_out,
            reason=(
                f"{reason}:error={position_error:.4f},"
                f"heading_error={heading_text},"
                f"brake={braking_distance:.4f},delay={telemetry_delay_s:.4f}"
            ),
            position_error=position_error,
            heading_error_rad=heading_error,
            braking_distance=braking_distance,
            telemetry_delay_s=telemetry_delay_s,
            use_zero_min_wheel_velocity=phase
            in {
                RelativeActionPhase.FINE,
                RelativeActionPhase.SETTLE,
                RelativeActionPhase.COMPLETE,
                RelativeActionPhase.TIMEOUT,
            },
        )


__all__ = [
    "RelativeActionCommand",
    "RelativeActionController",
    "RelativeActionFeedback",
    "RelativeActionKind",
    "RelativeActionPhase",
    "RelativeActionProfile",
]
