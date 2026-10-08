"""21:10 breakup: do not mix an unfinished turn into a delayed short push."""
from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.app.match_runtime import _apply_match_motion
from rescue_vision.config import load_runtime_config
from rescue_vision.motion import SensorFlags
from test_gripper_width_sequence import motion_sample
from test_match_breakup import frozen_plan, sequence
from test_match_breakup_latency import delayed_snapshot
from test_motion import FakeCarChannel


def production_sequence():
    flow = sequence()
    runtime = load_runtime_config("configs/runtime.match.yaml")
    flow._motion_profile = runtime.motion.action_profile
    flow._motion_wheel_track_m = runtime.motion.wheel_track_m
    flow._motion_gyro_z_sign = runtime.motion.odometry.gyro_z_sign
    return flow


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_frozen_plan_waits_for_real_rotation_stop_without_new_image(poll_ms, delay_ms, period_ms):
    flow = production_sequence()
    plan = frozen_plan(flow)
    flow._start_breakup_attempt(0, plan)
    flow._breakup_frozen_plan = plan
    latest = None
    for ms in range(0, 1201, poll_ms):
        now = ms * 1_000_000
        yaw = 0.25 if ms < 700 else 0.0
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now, gyro=round(-yaw * 1e6)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            frame = (ms - delay_ms) // period_ms + 1
            latest = delayed_snapshot(frame, now - delay_ms * 1_000_000, peripheral=frame % 2 == 0)
        decision = flow.step(now, perception=latest, heading_rad=0.01,
            cumulative_distance_m=0.0, left_speed_feedback_m_s=-yaw * 0.235 / 2,
            right_speed_feedback_m_s=yaw * 0.235 / 2)
        if ms < 700:
            assert flow.state is MatchState.BREAKUP_SETTLE
            assert decision.linear_velocity_m_s == 0
            assert "frozen_contact_waiting_rotation_stop" in decision.reason
            assert "stationary_since" in decision.reason
        if flow.state is MatchState.BREAKUP_FORWARD:
            break
    assert 700 <= ms < 1000
    assert flow._breakup_plan is plan
    moving = flow.step(now + poll_ms * 1_000_000, perception=latest, heading_rad=0.01,
        cumulative_distance_m=0.0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert moving.linear_velocity_m_s > 0


@pytest.mark.parametrize("failure", ["stale", "invalid", "duplicate", "missing_heading"])
def test_frozen_plan_rejects_lost_stationary_telemetry(failure):
    flow = production_sequence()
    plan = frozen_plan(flow)
    flow._start_breakup_attempt(0, plan)
    flow._breakup_frozen_plan = plan
    for ms in range(0, 101, 10):
        sample = motion_sample(ms * 1_000_000)
        flow.observe_grasp_motion(sample)
    now = 400_000_000 if failure == "stale" else 110_000_000
    if failure == "invalid":
        flow.observe_grasp_motion(motion_sample(now, flags=SensorFlags.LEFT_ENCODER_VALID))
    elif failure == "duplicate":
        flow.observe_grasp_motion(replace(sample, received_timestamp_ns=now))
    decision = flow.step(now, perception=None,
        heading_rad=None if failure == "missing_heading" else 0.0, cumulative_distance_m=0,
        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert flow.state is MatchState.BREAKUP_SETTLE
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert decision.soft_brake


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("forward", [True, False])
def test_contact_segments_keep_equal_wheel_commands_despite_heading_swing(
    poll_ms, delay_ms, period_ms, forward,
):
    flow = production_sequence()
    frozen_plan(flow, forward=400, backward=100, heading=-1.4036)
    state = MatchState.BREAKUP_FORWARD if forward else MatchState.BREAKUP_BACKWARD
    flow.state = state
    runtime = load_runtime_config("configs/runtime.match.yaml")
    controller = runtime.motion.build_controller(FakeCarChannel())
    assert controller is not None
    sign, length = (1, 0.4) if forward else (-1, 0.1)
    latest = None
    for ms in range(0, 1501, poll_ms):
        now = ms * 1_000_000
        distance = sign * min(length + 0.002, length * ms / 800)
        # Reproduce the first log's error reversal (+0.33 to -0.35 rad),
        # including actual rotation while contacting material.
        heading = -1.4036 + 0.35 * math.sin(ms / 100)
        yaw = 3.5 * math.cos(ms / 100) if ms < 800 else 0.0
        speed = sign * length / 0.8 if ms < 800 else 0.0
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now, count=20000 + round(distance * 100000),
                                                  gyro=round(-yaw * 1e6)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            frame = (ms - delay_ms) // period_ms + 1
            latest = delayed_snapshot(frame, now - delay_ms * 1_000_000, peripheral=frame % 2 == 0)
        decision = flow.step(now, perception=latest, heading_rad=heading,
            cumulative_distance_m=distance, left_speed_feedback_m_s=speed,
            right_speed_feedback_m_s=speed)
        if flow.state is not state:
            break
        assert decision.angular_velocity_rad_s == 0
        if length - sign * distance > 0.001 + 1e-8:
            assert sign * decision.linear_velocity_m_s > 0
            _apply_match_motion(controller, decision, braking=False)
            left, right = controller.target_wheel_speeds_m_s
            assert left == right
        else:
            assert decision.linear_velocity_m_s == 0
    assert ms < 1300
    assert flow.state is (MatchState.BREAKUP_BACKWARD if forward else MatchState.SEARCH_CLUSTER)


def test_contact_alignment_residual_is_corrected_before_straight_push():
    flow = production_sequence()
    plan = frozen_plan(flow)
    flow._start_breakup_attempt(0, plan)
    flow._breakup_frozen_plan = plan
    # The heading entered tolerance while rotating, then drifted outside it.
    flow.observe_grasp_motion(motion_sample(0, gyro=-250000))
    decision = flow.step(0, perception=None, heading_rad=0.01, cumulative_distance_m=0,
        left_speed_feedback_m_s=-0.03, right_speed_feedback_m_s=0.03)
    assert decision.soft_brake
    for ms in range(10, 101, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    decision = flow.step(100_000_000, perception=None, heading_rad=0.12,
        cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert decision.reason.startswith("breakup_contact_heading_residual:")
    assert flow.state is MatchState.BREAKUP_SETTLE
    decision = flow.step(110_000_000, perception=None, heading_rad=0.12,
        cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert decision.linear_velocity_m_s == 0
    assert decision.angular_velocity_rad_s < 0
    for ms in range(120, 251, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        decision = flow.step(ms * 1_000_000, perception=None, heading_rad=0,
            cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
        if flow.state is MatchState.BREAKUP_FORWARD:
            break
    assert flow.state is MatchState.BREAKUP_FORWARD
