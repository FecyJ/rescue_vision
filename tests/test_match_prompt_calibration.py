"""One validated corner pair must progress before another IMU dropout resets it."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.app import MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.motion.relative_action import RelativeActionProfile
from test_gripper_width_sequence import motion_sample
from test_match_safe_zone_latency import setup_sequence, delayed_pair


def prompt_sequence():
    seq = setup_sequence()
    seq.config = replace(seq.config, safe_zone_calibration_confirmation_frames=1,
                         safe_zone_calibration_stop_confirm_time_s=.03)
    seq._safe_zone_phase = 'collecting_safe_zone_keys_closed'
    seq._safe_zone_observation_deadline_ns = 2_000_000_000
    return seq


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,500,350),(5,600,400)])
def test_first_stationary_pair_advances_before_intermittent_invalid_imu(poll_ms, delay_ms, period_ms):
    seq = prompt_sequence()
    arrival = delay_ms + period_ms
    latest = None
    committed = None
    transport_started = False
    for ms in range(0, arrival + 2*period_ms + 101, poll_ms):
        now = ms * 1_000_000
        flags = SensorFlags(12) if ms == arrival + 100 else SensorFlags(13)
        seq.observe_grasp_motion(motion_sample(now, flags=flags))
        if ms >= arrival and (ms-delay_ms) % period_ms == 0:
            frame = (ms-delay_ms)//period_ms
            latest = delayed_pair(frame, (ms-delay_ms)*1_000_000, delay_ms)
        if latest is None:
            continue
        if committed is None:
            decision = seq.step(now, perception=latest, heading_rad=math.pi/2,
                cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
            assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
            if seq.safe_zone_calibration_pose is not None:
                committed = ms
                assert seq.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
                assert seq._safe_zone_phase == 'align_d2_line'
                assert len(seq._safe_zone_key_samples) == 1
                assert committed == arrival
        elif ms == committed + poll_ms:
            decision = seq.step(now, perception=latest, heading_rad=math.pi/2,
                cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
            transport_started = bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
        elif ms == arrival + 100:
            assert seq._stationary_motion.stationary_since(now) is None
            # This brief invalid sample still invalidates stationary evidence;
            # it does not undo the already fitted static field landmarks.
            assert seq.safe_zone_calibration_pose is not None
    assert committed is not None and transport_started


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
def test_d1_wrong_heading_prior_is_corrected_and_d2_advances_without_new_frame(poll_ms,delay_ms,period_ms):
    from test_match import safe_zone_snapshot_for_pose
    from rescue_vision.geometry.types import FieldPoint
    from rescue_vision.localization import FieldPose2D
    seq=prompt_sequence()
    raw_heading=-math.pi/2
    latest=None
    committed=None
    for ms in range(0,2201,poll_ms):
        seq.observe_grasp_motion(motion_sample(ms*1_000_000))
        if ms>=delay_ms+period_ms and (ms-delay_ms)%period_ms==0:
            capture=(ms-delay_ms)*1_000_000
            latest=safe_zone_snapshot_for_pose(ms//period_ms,capture,FieldPose2D(FieldPoint(0,700),math.pi/2))
            latest=replace(latest,result_timestamp_ns=ms*1_000_000,timing=None,
                field_features=replace(latest.field_features,result_timestamp_ns=ms*1_000_000))
            # The peripheral corner flickers; actual two-point core stays.
            if ms//period_ms%2:
                z=latest.field_features.safe_zones[0]
                z=replace(z,image_left_landmark=replace(z.image_left_landmark,ground=None,undistorted=None,confidence=0.))
                latest=replace(latest,field_features=replace(latest.field_features,safe_zones=(z,)))
        if latest is None:continue
        d=seq.step(ms*1_000_000,perception=latest,heading_rad=raw_heading,
            cumulative_distance_m=0.,left_speed_feedback_m_s=0.,right_speed_feedback_m_s=0.)
        if seq.safe_zone_calibration_pose is not None:
            assert seq.safe_zone_calibration_pose.position.y==pytest.approx(700)
            assert seq.safe_zone_calibration_pose.heading_rad==pytest.approx(math.pi/2)
            committed=ms
            break
    assert committed is not None
    # Asynchronous action progress must not wait for another camera frame.
    d=seq.step((committed+poll_ms)*1_000_000,perception=latest,heading_rad=raw_heading,
        cumulative_distance_m=0.,left_speed_feedback_m_s=0.,right_speed_feedback_m_s=0.)
    assert d.linear_velocity_m_s or d.angular_velocity_rad_s


@pytest.mark.parametrize('invalid', ['motion','gyro','flags','duplicate','gap','old_capture'])
def test_single_frame_mode_still_rejects_invalid_evidence(invalid):
    seq = prompt_sequence()
    for ms in range(0,701,10):
        seq.observe_grasp_motion(motion_sample(ms*1_000_000))
    now = 710_000_000
    if invalid == 'motion':
        seq.observe_grasp_motion(motion_sample(now, count=100))
    elif invalid == 'gyro':
        seq.observe_grasp_motion(motion_sample(now, gyro=500000))
    elif invalid == 'flags':
        seq.observe_grasp_motion(motion_sample(now, flags=SensorFlags(12)))
    elif invalid == 'duplicate':
        seq.observe_grasp_motion(replace(motion_sample(now), sample_timestamp_us=700000))
    elif invalid == 'gap':
        now = 2_000_000_000
    capture = 0 if invalid == 'old_capture' else 400_000_000
    snap = delayed_pair(1, capture, 300)
    seq.step(now, perception=snap, heading_rad=math.pi/2, cumulative_distance_m=0,
             left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert seq.safe_zone_calibration_pose is None
    assert seq.state is MatchState.TRANSPORT_RELEASE


def test_expired_calibration_after_reverse_changes_angle_instead_of_backing_again():
    seq = prompt_sequence()
    seq._safe_zone_keypoint_reverse_attempted = True
    seq._safe_zone_calibration_deadline_ns = 700_000_000
    for ms in range(0,701,10):
        seq.observe_grasp_motion(motion_sample(ms*1_000_000))
    # No valid current pair; finish a measured viewpoint turn, then retry the
    # same area using new evidence rather than repeatedly moving backwards.
    snap = delayed_pair(1,400_000_000,300)
    snap = replace(snap,field_features=replace(snap.field_features,safe_zones=()))
    distance = heading = 0.
    seq._safe_zone_bbox_turn_direction = 1.
    decision = seq.step(700_000_000,perception=snap,heading_rad=math.pi/2,
                        cumulative_distance_m=0,left_speed_feedback_m_s=0,right_speed_feedback_m_s=0)
    assert seq._safe_zone_phase == 'turning_for_safe_zone_calibration'
    deadline = seq._safe_zone_calibration_deadline_ns
    moved = False
    angular = decision.angular_velocity_rad_s
    heading = math.pi/2
    for ms in range(710,4001,10):
        now = ms*1_000_000
        heading += angular*.01
        seq.observe_grasp_motion(motion_sample(now,count=round((heading-math.pi/2)*10000),gyro=round(angular*1e6)))
        decision = seq.step(now,perception=snap,heading_rad=heading,cumulative_distance_m=distance,
            left_speed_feedback_m_s=-angular*.1175,right_speed_feedback_m_s=angular*.1175)
        assert decision.linear_velocity_m_s == 0
        moved |= decision.angular_velocity_rad_s != 0
        angular = decision.angular_velocity_rad_s
        if seq._safe_zone_phase == 'stopping_after_bbox_keypoints':
            assert seq._safe_zone_calibration_deadline_ns is None
            break
        assert seq._safe_zone_calibration_deadline_ns == deadline
    assert moved and seq._safe_zone_phase == 'stopping_after_bbox_keypoints'
    for step in range(1,51):
        now = (ms+step*10)*1_000_000
        seq.observe_grasp_motion(motion_sample(now,count=round((heading-math.pi/2)*10000)))
        capture = now - 300_000_000
        since = seq._stationary_motion.stationary_since(now)
        if since is None or capture < since:
            continue
        fresh = delayed_pair(2,capture,300)
        # Fixture geometry is expressed at its known capture heading.
        seq._latest_heading_rad = seq._raw_heading_rad = math.pi/2
        seq.step(now,perception=fresh,heading_rad=math.pi/2,cumulative_distance_m=0,
            left_speed_feedback_m_s=0,right_speed_feedback_m_s=0)
        if seq.safe_zone_calibration_pose is not None:
            break
    assert seq.safe_zone_calibration_pose is not None


def test_production_uses_prompt_visual_and_stationary_confirmation():
    config = load_runtime_config('configs/runtime.match.yaml')
    assert config.match.safe_zone_calibration_confirmation_frames == 1
    assert config.match.safe_zone_calibration_stop_confirm_time_s == .03
    assert config.near_field_grasp.stationary_confirm_ms == 30
    assert config.motion.action_profile.stationary_confirm_time_s == .03
    assert RelativeActionProfile().stationary_confirm_time_s == .03


@pytest.mark.parametrize('value', [0, -1, True, 1.5])
def test_confirmation_frame_count_requires_a_positive_integer(value):
    with pytest.raises(ValueError, match='safe_zone_calibration_confirmation_frames'):
        replace(prompt_sequence().config,safe_zone_calibration_confirmation_frames=value)


@pytest.mark.parametrize('poll_ms', [5,10])
def test_relative_action_finishes_on_thirty_ms_of_real_stationary_samples(poll_ms):
    from rescue_vision.motion import RelativeActionController, RelativeActionKind
    from test_relative_action import feedback
    controller = RelativeActionController(RelativeActionProfile())
    controller.set_tolerances(position_tolerance=.01,heading_tolerance=.03)
    controller.begin(RelativeActionKind.STRAIGHT,.1,start_heading_rad=0.,
                     target_heading_rad=0.,timestamp_ns=0,cruise_speed=.2)
    command = None
    for ms in range(0,31,poll_ms):
        # Telemetry advances at 10 ms; fast duplicate control reads contribute
        # no additional physical duration.
        latest = ms//10*10*1_000_000
        command = controller.update(feedback(ms*1_000_000,progress=.1,
            stationary_since_ns=0,stationary_latest_ns=latest))
        if ms < 30:
            assert not command.complete
    assert command.complete


def test_new_danger_cargo_preempts_a_valid_single_frame_calibration():
    from test_near_gripper_control import G,B,near
    seq = prompt_sequence()
    seq._transport_count = 1
    seq._transport_target_classes = (G,G)
    seq._cargo_capture_floor_ns = 0
    for ms in range(0,701,10):
        seq.observe_grasp_motion(motion_sample(ms*1_000_000))
    decision = seq.step(700_000_000,perception=delayed_pair(1,400_000_000,300),
        near_observation=near(700,(G,B),capture_ms=400),heading_rad=math.pi/2,
        cumulative_distance_m=0,left_speed_feedback_m_s=0,right_speed_feedback_m_s=0)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert seq.safe_zone_calibration_pose is None
