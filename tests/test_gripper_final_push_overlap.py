from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample
from test_match import runtime_config
from test_match_near_field import _sequence
from test_near_gripper_control import G, K, O, near


def final_push_flow(cls=G):
    flow = _sequence(transports=1, config=runtime_config(action_settle_time_s=2.0))
    flow._started = True
    flow.near_camera_control = True
    flow._transport_target_classes = (cls,)
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    flow._safe_zone_phase = "stopping_after_d2_heading"
    flow._fallback_field_position = FieldPoint(
        flow._safe_zone_transport_endpoint().x,
        flow._safe_zone_final_target_y_mm() - flow._safe_zone_forward_y_sign * 250,
    )
    for ms in range(900, 1001, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    return flow


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("cls", [G, K, O])
def test_final_push_closes_then_half_opens_with_only_10ms_command_interval(
    poll_ms, delay_ms, period_ms, cls,
):
    flow = final_push_flow(cls)
    full_travel_ms = flow._gripper_full_travel_time_ns // 1_000_000
    half_ms = 1010 + full_travel_ms
    push_ms = half_ms + 10
    latest = None
    for ms in range(1010, push_ms + 2 * poll_ms, poll_ms):
        # Slow delayed near frames may flicker or remain absent. Neither
        # camera cadence nor the 2 s action-settle setting times these commands.
        if ms % period_ms < poll_ms:
            latest = near(ms, (cls,) if ms % (2 * period_ms) else (),
                          capture_ms=ms - delay_ms)
        now = ms * 1_000_000
        flow.observe_grasp_motion(motion_sample(now))
        decision = flow.step(now, perception=None, near_observation=latest,
            heading_rad=flow._safe_zone_forward_heading_rad(), cumulative_distance_m=0.,
            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.gripper_angles_deg is None  # Runtime resolves configured posture angles.
        assert flow.safe_zone_motion_acceleration_limits is not None
        if ms < half_ms:
            assert decision.gripper_posture is GripperPosture.CLOSED
            assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
            assert flow._safe_zone_phase == "closing_before_final_forward"
            assert flow._safe_zone_final_forward_until_ns is None
        elif ms < push_ms:
            assert decision.gripper_posture is GripperPosture.TRANSPORT
            assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
            assert flow._safe_zone_phase == "opening_before_final_forward"
            assert flow._safe_zone_final_forward_until_ns is None
        else:
            assert decision.state is MatchState.TRANSPORT_FORWARD
            assert decision.gripper_posture is GripperPosture.TRANSPORT
            assert decision.linear_velocity_m_s == flow.config.safe_zone_d2_to_final_speed_m_s
            assert flow._safe_zone_phase == "forward_final_closed"
            assert flow._safe_zone_final_forward_until_ns > push_ms * 1_000_000
            assert flow._action_settle_phase is None and flow._gripper_phase_started_ns is None


@pytest.mark.parametrize("mode", ["motion", "invalid", "duplicate", "stale"])
def test_final_overlap_still_rejects_unconfirmed_chassis_control(mode):
    flow = final_push_flow()
    now = 1_010_000_000
    sample = motion_sample(now)
    if mode == "motion":
        sample = motion_sample(now, count=100)
    elif mode == "invalid":
        sample = motion_sample(now, flags=SensorFlags(0))
    elif mode == "duplicate":
        sample = replace(sample, sample_timestamp_us=1_000_000)
    if mode != "stale":
        flow.observe_grasp_motion(sample)
    else:
        now = 2_000_000_000
    decision = flow.step(
        now, perception=None, heading_rad=flow._safe_zone_forward_heading_rad(),
        cumulative_distance_m=0., left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.,
    )
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert decision.gripper_posture is GripperPosture.OPEN
    assert flow._safe_zone_phase == "stopping_after_d2_heading"
