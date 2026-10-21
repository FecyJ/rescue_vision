"""2148 large heading trim must converge rather than idle at wheel dead zone."""
from __future__ import annotations

import pytest

from rescue_vision.motion import RelativeActionController, RelativeActionKind, RelativeActionProfile
from test_relative_action import feedback


@pytest.mark.parametrize('poll_ms,initial_error', [(5,.9756),(10,-.9756)])
def test_distance_complete_heading_trim_converges_with_realistic_low_speed_dead_zone(poll_ms,initial_error):
    profile = RelativeActionProfile(fine_angular_velocity_rad_s=.12,
        heading_kp_rad_s=1.5,heading_max_angular_velocity_rad_s=.25,
        angular_deceleration_rad_s2=1.5)
    controller = RelativeActionController(profile)
    controller.set_tolerances(position_tolerance=.02,heading_tolerance=.03)
    controller.begin(RelativeActionKind.STRAIGHT,.5,start_heading_rad=0.,
        target_heading_rad=0.,timestamp_ns=0,cruise_speed=.5)
    heading = initial_error
    angular = 0.
    stopped_since = None
    speeds = []
    for ms in range(0,6000,poll_ms):
        now = ms*1_000_000
        command = controller.update(feedback(now,progress=.5,heading_rad=heading,
            left=-angular*.1175,right=angular*.1175,angular=angular,age_s=.02,
            stationary_since_ns=stopped_since,stationary_latest_ns=now if stopped_since is not None else None))
        speeds.append(abs(command.angular_velocity_rad_s))
        if command.complete:
            break
        desired = command.angular_velocity_rad_s
        # 2148 ±0.0094 m/s showed negligible heading progression. At low
        # commands model the wheel dead zone, retain measured braking rate.
        if abs(desired)<.09:
            desired=0.
        delta = profile.angular_deceleration_rad_s2*poll_ms/1000
        angular += max(-delta,min(delta,desired-angular))
        heading += angular*poll_ms/1000
        if abs(angular)<.005:
            if stopped_since is None:stopped_since=now
        else:stopped_since=None
    assert max(speeds)==pytest.approx(.25)
    assert abs(heading)<=.03
    assert command.complete, command.reason
    assert ms<5000


def test_heading_trim_waits_for_valid_telemetry_and_keeps_real_stop_confirmation():
    controller = RelativeActionController(RelativeActionProfile())
    controller.begin(RelativeActionKind.STRAIGHT,.5,start_heading_rad=0.,
        target_heading_rad=0.,timestamp_ns=0,cruise_speed=.5)
    stale=controller.update(feedback(500_000_000,progress=.5,heading_rad=.97,age_s=.3))
    assert stale.angular_velocity_rad_s==0.
    moving=controller.update(feedback(510_000_000,progress=.5,heading_rad=0.,angular=.4,left=-.05,right=.05))
    assert not moving.complete
