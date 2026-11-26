from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.match_runtime import _observe_match_heading
from rescue_vision.motion.contact import ContactHeadingTracker, VehicleContactMonitor
from rescue_vision.motion.gyro_calibration import GyroZCalibration
from rescue_vision.motion.heading import HeadingTracker
from rescue_vision.motion.protocol import SensorFlags
from test_contact import VALID_FLAGS, sample
from test_match_missing_zone_search import carrying_sequence
from test_match_safe_zone_latency import delayed_pair


@pytest.mark.parametrize(("poll_ms", "delay_ms", "period_ms", "leg"), [
    (5, 300, 250, "d1"), (10, 600, 400, "d2"),
])
@pytest.mark.parametrize("case", ["severe", "ordinary", "broken_imu"])
def test_match_contact_yaw_uses_continuous_gyro_and_replaces_invalid_route(
    poll_ms, delay_ms, period_ms, leg, case,
):
    seq = carrying_sequence()
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = f"forward_{leg}_line"
    seq._transport_forward_distance_m = 2.
    base = math.pi / 2
    if leg == "d1":
        seq._d1_line_heading_rad = base
    else:
        seq._d2_line_heading_rad = base
    normal = HeadingTracker(.000025, .000025, .25, -1, .16)
    contact = VehicleContactMonitor(left_m_per_count=.000025, right_m_per_count=.000025,
        wheel_track_m=.25, gyro_z_sign=-1, gyro_calibration=GyroZCalibration())
    tracker = ContactHeadingTracker(-1, GyroZCalibration())
    heading = base
    latest = None
    last_frame = 0
    recovery_ms = None
    moving_before_contact = False
    for ms in range(0, 481, poll_ms):
        stamp = 1_000_000_000 + ms * 1_000_000
        if ms % 10 == 0:
            rate = (4. if case == "ordinary" else 6.) if 20 <= ms <= 150 else 0.
            msg = sample(ms // 10, gyro_rad_s=rate, wheel_rad_s=0)
            if ms == 200 or (case == "broken_imu" and ms == 210):
                msg = replace(msg, sensor_flags=VALID_FLAGS & ~SensorFlags.IMU_VALID, gyro_z_urad_s=90_000_000)
            seq.observe_grasp_motion(msg)
            yaw = contact.observe(msg)
            inc = _observe_match_heading(seq, normal, tracker, msg, yaw, contact_enabled=True)
            heading += inc.delta_rad
            seq.observe_contact_heading(msg, heading, inc)
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            last_frame += 1
            latest = delayed_pair(last_frame, stamp - delay_ms * 1_000_000, delay_ms)
        decision = seq.step(stamp, perception=latest, heading_rad=heading, cumulative_distance_m=ms * .0001,
                            left_speed_feedback_m_s=.1, right_speed_feedback_m_s=.1)
        if ms < 100:
            moving_before_contact |= decision.linear_velocity_m_s > 0
        if (seq.safe_zone_route_phase == "aligning_to_safe_zone_nominal"
                and decision.angular_velocity_rad_s != 0.0):
            assert decision.linear_velocity_m_s == 0.
            assert decision.gripper_posture is GripperPosture.CLOSED
            recovery_ms = ms
            break
    assert moving_before_contact
    assert seq.carried_target_count == 1
    if case == "ordinary":
        assert seq._last_severe_yaw is None
        assert not seq._heading_requires_visual_correction
        assert recovery_ms is None
        assert seq.safe_zone_route_phase == f"forward_{leg}_line"
        return
    assert recovery_ms is not None and recovery_ms < 300
    assert latest is None  # motion progresses before any new visual result arrives
    assert decision.angular_velocity_rad_s < 0.
    if case == "broken_imu":
        assert seq._last_severe_yaw is None
        assert seq._heading_requires_visual_correction
        assert recovery_ms == 210
    else:
        assert seq._last_severe_yaw == (1_000_000_000 + recovery_ms * 1_000_000,
                                      f"forward_{leg}_line", pytest.approx(math.degrees(.84)))
        assert not seq._heading_requires_visual_correction
        assert seq.estimated_field_heading_rad == pytest.approx(base + .84)
