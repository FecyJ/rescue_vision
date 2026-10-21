"""Return-to-center keeps translating through small heading errors and delayed frames."""
from __future__ import annotations

import math

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.breakup_planner import relocation_segment_clear
from rescue_vision.app.match import MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint
from test_gripper_width_sequence import motion_sample
from test_match import snapshot
from test_match_near_field import _sequence


def center_sequence():
    config = load_runtime_config("configs/runtime.match.yaml")
    seq = _sequence(transports=1, config=config.match)
    # Match the production assembly, including braking and wheel/IMU limits.
    seq._motion_profile = config.motion.action_profile
    seq._motion_wheel_track_m = config.motion.wheel_track_m
    seq._motion_max_wheel_speed_m_s = config.motion.max_wheel_velocity_m_s
    seq._motion_max_angular_rad_s = config.motion.max_angular_velocity_rad_s
    seq._motion_wheel_weights = (config.motion.left_wheel_speed_weight,
                                 config.motion.right_wheel_speed_weight)
    return seq


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_center_translation_does_not_stop_for_small_imu_heading_variation(poll_ms):
    seq = center_sequence()
    seq._started = True
    seq.state = MatchState.RELOCATE_FORWARD
    seq._fallback_field_position = FieldPoint(-800, 0)
    seq._relocate_for_failed_grasp = True
    controller = None
    start = None
    for ms in range(0,401,poll_ms):
        heading = .08 if (ms//40)%2 else -.08
        seq.observe_grasp_motion(motion_sample(ms*1_000_000,count=round(ms*0.5*10)))
        decision = seq.step(ms*1_000_000, perception=snapshot(1,0), heading_rad=heading,
            cumulative_distance_m=ms*.0005,
            left_speed_feedback_m_s=.5, right_speed_feedback_m_s=.5)
        assert decision.state is MatchState.RELOCATE_FORWARD
        assert decision.linear_velocity_m_s > .3, decision.reason
        assert not decision.soft_brake
        if controller is None:
            controller = seq._noncontact_controller
            start = seq._noncontact_started_ns
        assert seq._noncontact_controller is controller
        assert seq._noncontact_started_ns == start


@pytest.mark.parametrize("dt,delay,period", [(.005,.3,.25),(.01,.6,.4)])
def test_center_driving_has_no_interior_zero_speed_and_finishes(dt,delay,period):
    seq = center_sequence()
    seq._started = True
    seq._fallback_field_position = FieldPoint(-800, 0)
    seq.state = MatchState.RELOCATE_FORWARD
    seq._relocate_for_failed_grasp = True
    plant = MotionPlant(seq,heading=.15,dt=dt,latency_s=delay,frame_interval_s=period,
        perception=lambda frame,stamp,pose:snapshot(frame,stamp))
    plant.until(lambda d:d.state is MatchState.SEARCH_CLUSTER,seconds=5)
    cruising=[d for d in plant.records if d.state is MatchState.RELOCATE_FORWARD
        and 'phase=cruise,' in d.reason]
    assert len(cruising)>30
    assert all(d.linear_velocity_m_s>.1 and not d.soft_brake for d in cruising)
    assert math.hypot(seq.estimated_field_position.x,seq.estimated_field_position.y)<50


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
def test_curve_near_corner_keeps_checked_straight_alignment(dt, delay, period):
    seq = center_sequence()
    seq._started = True
    seq._fallback_field_position = FieldPoint(1100, 1100)
    seq.state = MatchState.RELOCATE_FORWARD
    seq._relocate_for_failed_grasp = True
    plant = MotionPlant(seq, heading=math.pi/3, dt=dt, latency_s=delay,
                        frame_interval_s=period,
                        perception=lambda frame, stamp, pose: snapshot(frame, stamp))
    first = plant.tick()
    assert "curve_static_path_blocked_align" in first.reason
    assert seq._noncontact_controller.straight_approach
    assert first.linear_velocity_m_s == 0
    previous = seq.estimated_field_position
    for _ in range(round(8 / dt)):
        decision = plant.tick()
        current = seq.estimated_field_position
        assert relocation_segment_clear(seq._breakup_static_map,previous,current,
            seq._physical_field_bounds(),seq._robot_path_clearance_mm())
        previous = current
        if decision.state is MatchState.SEARCH_CLUSTER:
            break
    else:
        pytest.fail(f"Corner recovery did not finish: {decision.reason}")
