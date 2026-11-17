"""2148 recording: blocked relocation must still produce actual progress."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.app.breakup_planner import relocation_segment_clear
from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass
from rescue_vision.motion.gyro_calibration import GyroZCalibration
from test_match import observation, snapshot
from test_match_breakup import sequence
from test_match_near_field import _sequence


@pytest.mark.parametrize('poll_ms,delay_ms,interval_ms', [(5, 300, 250), (10, 600, 400)])
def test_failed_relocation_keeps_scanning_and_accepts_new_target(poll_ms, delay_ms, interval_ms):
    seq = _sequence(transports=1, max_observation_age_ms=1200)
    seq._started = True
    seq.state = MatchState.SEARCH_CLUSTER
    seq.config = replace(seq.config, green_max_age_ms=1200)
    seq._rotation_budget_blocked_frame = (1, 0)
    seq._latest_perception = snapshot(1, 0)
    seq._latest_heading_rad = 0.0
    # Surround the robot with obstacles so all relocation directions fail.
    latest = seq._latest_perception
    heading = 0.0
    turned = 0.0
    for ms in range(0, 2400, poll_ms):
        now = ms * 1_000_000
        if ms >= delay_ms and (ms-delay_ms) % interval_ms == 0:
            frame = (ms-delay_ms)//interval_ms + 2
            capture = now-delay_ms*1_000_000
            obstacles = tuple(observation(frame, capture, GroundPoint(80*math.cos(a),80*math.sin(a)),
                target_class=TargetClass.BLUE_DANGER, box_x=i*30) for i,a in enumerate((0,math.pi/2,math.pi,3*math.pi/2)))
            if ms >= 1200:
                latest = snapshot(frame, capture, observation(frame,capture,GroundPoint(350,0)))
            else:
                latest = snapshot(frame, capture, *obstacles)
        decision = seq.step(now, perception=latest, heading_rad=heading, cumulative_distance_m=0.,
            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        heading += decision.angular_velocity_rad_s*poll_ms/1000
        turned += abs(decision.angular_velocity_rad_s)*poll_ms/1000
        if seq.state is not MatchState.SEARCH_CLUSTER:
            assert seq.state in {MatchState.TRANSPORT_ALIGN_GREEN, MatchState.TRANSPORT_NEAR_FIELD_GRASP}
            break
    assert turned > 0.1
    assert seq.state is not MatchState.SEARCH_CLUSTER, decision.reason
    assert ms < 2000


@pytest.mark.parametrize('start,end,allowed', [
    (FieldPoint(1400,0),FieldPoint(1100,0),True),
    (FieldPoint(1400,0),FieldPoint(1450,0),False),
    (FieldPoint(0,1000),FieldPoint(0,700),True),
    (FieldPoint(0,1000),FieldPoint(0,1200),False),
    (FieldPoint(0,700),FieldPoint(0,1300),False),
    (FieldPoint(0,0),FieldPoint(1400,0),False),
])
def test_relocation_escapes_existing_overlap_but_rejects_new_intrusion(start,end,allowed):
    seq = sequence()
    assert relocation_segment_clear(seq._breakup_static_map,start,end,
        seq._physical_field_bounds(),seq._robot_path_clearance_mm()) is allowed


def test_center_escape_does_not_require_block_capture_pose():
    seq = sequence(initial_field_position=FieldPoint(1400,0))
    seq._latest_heading_rad = math.pi
    seq._record_pose_history(0,math.pi,0.)
    seq._latest_perception = snapshot(1,0,observation(1,0,GroundPoint(300,0),target_class=TargetClass.BLUE_DANGER))
    assert seq._relocation_path_clear(0,math.pi,0.3) is True
    seq._latest_perception = snapshot(2,0)
    assert seq._relocation_path_clear(0,math.pi,0.3) is True
    seq._latest_perception = snapshot(3,0,observation(3,0,GroundPoint(800,0)))
    seq._pose_history.clear()
    assert seq._relocation_path_clear(0,math.pi,0.3) is True


@pytest.mark.parametrize('poll_ms,delay_ms,interval_ms', [(5,300,250),(10,600,400)])
def test_braking_does_not_consume_stopped_frame_window_and_async_result_opens(poll_ms,delay_ms,interval_ms):
    from test_gripper_width_sequence import motion_sample
    from test_match_near_field import _preparation
    from test_near_field_grasp import selector, target
    from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState

    seq = _sequence(max_observation_age_ms=1200)
    seq._begin_near_field_grasp(0)
    seq._latest_heading_rad = 0.
    seq._perception_interval_ns = interval_ms*1_000_000
    latest = None
    capture = 1_000_000_000
    plan = selector().select((target(timestamp=capture, frame=20),), policy=seq.near_field_policy).plan
    assert plan is not None
    prepared = replace(_preparation(plan,session_id=seq.near_field_session_id,timestamp_ns=capture),
        result_timestamp_ns=capture+delay_ms*1_000_000,
        prepared_timestamp_ns=capture+delay_ms*1_000_000)
    first_started = None
    for ms in range(0,2200,poll_ms):
        now = ms*1_000_000
        if ms % 10 == 0:
            # A short quiet interval before the brake has really completed.
            moving = 60 <= ms < 800
            seq.observe_grasp_motion(motion_sample(now,count=min(ms,800) if moving or ms>=800 else 0,
                gyro=400_000 if moving else 0))
        if ms >= delay_ms and (ms-delay_ms)%interval_ms == 0 and now<capture+delay_ms*1_000_000:
            stamp = now-delay_ms*1_000_000
            latest = replace(snapshot(ms//interval_ms+1,stamp),result_timestamp_ns=now,timing=None)
        seq._latest_perception = latest
        if now >= capture+delay_ms*1_000_000:
            # Planner completes between camera publications; same snapshot
            # remains in place while the result becomes available.
            prep = prepared
        else:
            prep = None
        decision = seq._step_near_field_grasp(now,0.,prep,True)
        if first_started is None and seq._near_field_confirmation_started_ns is not None:
            first_started = seq._near_field_confirmation_started_ns
        assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, decision.reason
        if seq._near_field_pickup.state is GripperWidthPickupState.OPENING:
            break
    assert first_started is not None and first_started < 60_000_000
    assert seq._near_field_confirmation_started_ns >= 800_000_000
    assert seq._near_field_pickup.state is GripperWidthPickupState.OPENING,decision.reason
    assert ms <= 1000+delay_ms


@pytest.mark.parametrize('failure', ['motion','invalid','old_capture'])
@pytest.mark.parametrize('gyro_calibration', [GyroZCalibration(), GyroZCalibration(.2, .001)])
def test_stopped_scene_still_refuses_motion_invalid_telemetry_and_old_capture(failure, gyro_calibration):
    from test_gripper_width_sequence import motion_sample
    from rescue_vision.motion.protocol import SensorFlags
    seq = _sequence()
    seq._stationary_motion.gyro_calibration = gyro_calibration
    seq._begin_near_field_grasp(0)
    for ms in range(0,101,10):
        seq.observe_grasp_motion(motion_sample(ms*1_000_000, gyro=round(gyro_calibration.bias_rad_s * 1e6)))
    assert seq.near_field_observation_window_open(100_000_000)
    if failure == 'motion':
        seq.observe_grasp_motion(motion_sample(110_000_000,count=100,gyro=round((.5 + gyro_calibration.bias_rad_s) * 1e6)))
    elif failure == 'invalid':
        seq.observe_grasp_motion(motion_sample(110_000_000,flags=SensorFlags.LEFT_ENCODER_VALID))
    capture = 0 if failure == 'old_capture' else 100_000_000
    assert not seq.grasp_scene_capture_valid(snapshot(1,capture),110_000_000)


@pytest.mark.parametrize('gyro_calibration', [GyroZCalibration(), GyroZCalibration(.2, .001)])
def test_never_stationary_exits_fixed_stop_budget_without_restarting_same_wait(gyro_calibration):
    from test_gripper_width_sequence import motion_sample
    seq = _sequence()
    seq._stationary_motion.gyro_calibration = gyro_calibration
    seq._begin_near_field_grasp(0)
    deadline = seq._near_field_stop_deadline_ns
    for ms in range(0,3000,5):
        now = ms*1_000_000
        if ms%10 == 0:
            seq.observe_grasp_motion(motion_sample(now,count=ms,gyro=500_000))
        decision = seq._step_near_field_grasp(now,0.,None,None)
        if seq.state is not MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            break
        assert seq._near_field_stop_deadline_ns == deadline
        assert 'confirmation=' in decision.reason
        assert 'stationary_since_ns=' in decision.reason
    assert seq.state is MatchState.SEARCH_CLUSTER,decision.reason
    assert ms <= deadline/1_000_000+5
