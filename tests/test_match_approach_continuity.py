from __future__ import annotations

import math
from collections import deque
from dataclasses import replace

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D
from rescue_vision.motion.relative_action import RelativeActionProfile
from rescue_vision.motion import MotionController, MessageType, SensorFlags
from rescue_vision.motion.wheel_feedback import WheelFeedbackWindow
from rescue_vision.perception import TargetClass
from test_match import field_to_ground, observation, snapshot, runtime_config
from test_match_near_field import _sequence
from test_gripper_width_sequence import motion_sample
from test_motion import FakeClock, FakeCarChannel, limits, command_reply_frame


def approach_sequence():
    seq = _sequence(transports=1, config=runtime_config(green_max_age_ms=1000))
    seq.state = MatchState.TRANSPORT_APPROACH_GREEN
    seq._latest_heading_rad = 0.0
    seq._latest_cumulative_distance_m = 0.0
    seq._record_pose_history(0, 0.0, 0.0)
    obs = observation(1, 0, GroundPoint(900, 0))
    seq._update_tracker(0, snapshot(1, 0, obs))
    seq._selected_track_id = 1
    seq._adopt_grasp_task(0, track_id=1, target_class=obs.target_class,
                          point=obs.ground_point, field=FieldPoint(900, 0))
    seq._green_target_field_point = FieldPoint(900, 0)
    return seq


@pytest.mark.parametrize('poll_ms,frame_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
def test_live_entry_survives_peripheral_blink_and_delayed_frames(poll_ms, frame_ms, delay_ms):
    seq = approach_sequence()
    task_id = seq.grasp_task.task_id
    seq.grasp_task.entry_field = FieldPoint(900, 45)
    for ms in range(poll_ms, 951, poll_ms):
        now = ms * 1_000_000
        seq._record_pose_history(now, 0.0, 0.0)
        capture_ms = ((ms - delay_ms) // frame_ms) * frame_ms
        if capture_ms > 0:
            capture = capture_ms * 1_000_000
            items = [observation(capture_ms, capture, GroundPoint(900, 0))]
            if capture_ms // frame_ms % 2:
                items.append(observation(capture_ms, capture, GroundPoint(900, 45), box_x=40))
            seq._update_tracker(now, snapshot(capture_ms, capture, *items))
        seq._refresh_grasp_association(now)
        assert seq._selected_track_id == 1
        decision = seq._step_formal_green_approach(now, 0.0)
        assert decision.linear_velocity_m_s > 0
        assert seq.grasp_task.task_id == task_id


def test_missing_k0_does_not_immediately_adopt_neighbor():
    seq = approach_sequence()
    # Keep the original ID present, but make its newest K0 unavailable.
    original = seq._tracker._tracks[1]
    seq._tracker._tracks[1] = replace(original, ground_point=None)
    other = observation(2, 10_000_000, GroundPoint(800, 150), box_x=40)
    seq._tracker.update(10_000_000, (other,))
    decision = seq._step_formal_green_approach(10_000_000, 0.0)
    assert seq._selected_track_id == 1
    assert decision.reason.startswith('green_align_waiting_for_current_ground_point:cause=ground_point_missing')
    # Persistent absence has a finite exit, rather than extending the wait.
    seq._tracker.reset()
    decision = seq._step_formal_green_approach(2_000_000_000, 0.0)
    assert decision.state is MatchState.SEARCH_CLUSTER


def test_turn_inertia_cannot_handoff_to_forward_at_tolerance_crossing():
    seq = approach_sequence()
    seq.state = MatchState.TRANSPORT_ALIGN_GREEN
    seq.observe_grasp_motion(motion_sample(0, gyro=1_890_000))
    decision = seq._step_formal_green_align(0)
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert decision.reason.startswith('green_alignment_shedding_rotation:')
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    seq.observe_grasp_motion(motion_sample(10_000_000, gyro=30_000))
    seq._record_pose_history(10_000_000, 0.0, 0.0)
    decision = seq._step_formal_green_align(10_000_000)
    assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN
    seq._record_pose_history(20_000_000, 0.0, 0.0)
    assert seq._step_formal_green_approach(20_000_000, 0.0).linear_velocity_m_s > 0


@pytest.mark.parametrize('poll_ms,frame_ms,delay_ms,direction', [(5, 250, 300, 1), (10, 400, 600, -1)])
def test_far_alignment_turns_continuously_on_delayed_target_geometry(
    poll_ms, frame_ms, delay_ms, direction,
):
    seq = _sequence(transports=1, config=runtime_config(
        green_max_age_ms=1200, green_alignment_kp_rad_s=5.0,
        green_alignment_max_angular_velocity_rad_s=2.0,
    ))
    seq._motion_profile = RelativeActionProfile(angular_deceleration_rad_s2=4.0)
    seq.state = MatchState.TRANSPORT_ALIGN_GREEN
    seq._selected_track_id = 1
    target = FieldPoint(600, direction * 700)
    captures = deque()
    commands = deque()
    heading = measured = applied = 0.0
    speeds = []
    dt = poll_ms / 1000
    for ms in range(0, delay_ms + 1800, poll_ms):
        while commands and commands[0][0] <= ms:
            _, applied = commands.popleft()
        measured += max(-4.0 * dt, min(4.0 * dt, applied - measured))
        heading += dt * measured
        now = ms * 1_000_000
        seq._latest_heading_rad = heading
        seq._latest_cumulative_distance_m = 0.0
        seq._record_pose_history(now, heading, 0.0)
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now, count=round(abs(heading) * 7000),
                gyro=round(measured * 1e6 / seq._motion_gyro_z_sign)))
        if ms % frame_ms == 0:
            frame = ms // frame_ms + 1
            pose = FieldPose2D(seq.estimated_field_position, heading)
            items = [observation(frame, now, field_to_ground(pose, target))]
            if frame % 2:
                items.append(observation(frame, now, GroundPoint(900, -400), box_x=40))
            captures.append((ms + delay_ms, snapshot(frame, now, *items)))
        if captures and captures[0][0] <= ms:
            _, scene = captures.popleft()
            seq._update_tracker(now, replace(scene, result_timestamp_ns=now, timing=None))
        if ms < delay_ms:
            continue
        decision = (seq._step_formal_green_align(now) if seq.state is MatchState.TRANSPORT_ALIGN_GREEN
                    else seq._step_formal_green_approach(now, 0.0))
        if decision.linear_velocity_m_s > 0:
            break
        assert decision.state in {MatchState.TRANSPORT_ALIGN_GREEN, MatchState.TRANSPORT_APPROACH_GREEN}
        speeds.append(direction * decision.angular_velocity_rad_s)
        commands.append((ms + 80, decision.angular_velocity_rad_s))
    else:
        pytest.fail(f"No forward approach after alignment: {decision.reason}")

    assert max(speeds) == pytest.approx(2.0)
    first_zero = speeds.index(0.0)
    assert any(0 < speed < 0.65 for speed in speeds[:first_zero])
    assert all(speed > 0.0 for speed in speeds[:first_zero])
    assert all(speed == 0.0 for speed in speeds[first_zero:]), speeds[first_zero:]


@pytest.mark.parametrize('heading', [-0.9, 0.9])
def test_near_handoff_approach_keeps_inner_wheel_forward(heading):
    seq = approach_sequence()
    seq._green_target_field_point = FieldPoint(451, 0)
    seq._tracker._tracks[1] = replace(seq._tracker._tracks[1], ground_point=GroundPoint(451, 0))
    seq._latest_heading_rad = heading
    decision = seq._step_formal_green_approach(0, 0.0)
    v, w = decision.linear_velocity_m_s, decision.angular_velocity_rad_s
    assert v > 0
    assert v - abs(w) * seq._motion_wheel_track_m / 2 >= v * .19


def test_far_alignment_timeout_leaves_the_region_when_target_reappears():
    seq = _sequence(transports=1, config=runtime_config(green_alignment_timeout_ms=500))
    seq._started = True
    seq._fallback_field_position = FieldPoint(500, 0)
    seq.state = MatchState.TRANSPORT_ALIGN_GREEN
    seq._selected_track_id = 1
    point = GroundPoint(600, 500)

    for ms in range(0, 551, 10):
        now = ms * 1_000_000
        obs = snapshot(ms, now, observation(ms, now, point)) if ms in {0, 250, 530} else None
        seq.observe_grasp_motion(motion_sample(now))
        decision = seq.step(now, perception=obs, heading_rad=0.0, cumulative_distance_m=0.0,
                            left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
        if ms < 500:
            assert decision.angular_velocity_rad_s > 0
            assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
        else:
            assert decision.state is MatchState.RELOCATE_FORWARD
    assert seq._selected_track_id is None
    assert decision.angular_velocity_rad_s != 0 or decision.linear_velocity_m_s != 0


def test_encoder_flag_flicker_uses_recent_measurement_but_not_invalid_counts():
    window = WheelFeedbackWindow(.001, .001, 160_000_000)
    window.observe(motion_sample(0, count=0))
    window.observe(motion_sample(10_000_000, count=2))
    speeds = window.speeds_m_s
    window.observe(motion_sample(20_000_000, count=60000,
                                flags=SensorFlags.RIGHT_ENCODER_VALID | SensorFlags.IMU_VALID))
    assert window.usable(20_000_000)
    assert window.speeds_m_s == speeds
    window.observe(motion_sample(30_000_000, count=6))
    assert window.speeds_m_s == pytest.approx(speeds)
    assert not window.usable(200_000_000)
    window.observe(motion_sample(210_000_000, count=10, flags=SensorFlags.IMU_VALID))
    assert not window.usable(210_000_000)


@pytest.mark.parametrize('fault', ['imu', 'duplicate', 'gap'])
def test_feedback_window_rejects_control_state_loss(fault):
    window = WheelFeedbackWindow(.001, .001, 160_000_000)
    window.observe(motion_sample(0))
    window.observe(motion_sample(10_000_000, count=2))
    if fault == 'imu':
        window.observe(motion_sample(180_000_000, count=4,
                      flags=SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID))
    elif fault == 'duplicate':
        window.observe(motion_sample(10_000_000, count=4))
    assert not window.usable(200_000_000 if fault == 'gap' else
                             180_000_000 if fault == 'imu' else 20_000_000)


def test_queued_wheel_reply_consumed_before_timeout_avoids_resynchronization():
    clock = FakeClock()
    channel = FakeCarChannel([command_reply_frame(0, 0, command_sequence=0,
                                                  command_type=MessageType.SOFT_BRAKE)])
    controller = MotionController(channel, limits(), monotonic_ns=clock)
    controller.synchronize()
    controller.forward(.1)
    clock.advance(.04)
    controller.update()
    clock.advance(.12)
    channel.received.append(command_reply_frame(1, clock(), command_sequence=1,
                                                command_type=MessageType.SET_WHEEL_SPEED))
    list(controller.drain_messages())
    controller.update()
    assert controller.motion_synchronized
    assert controller.target_wheel_speeds_m_s == (.1, .1)
    clock.advance(.12)
    controller.update()
    assert controller.needs_synchronization
    assert 'wheel_ack_timeout' in controller.synchronization_diagnostic


@pytest.mark.parametrize('poll_ms', [5, 10])
def test_rotation_sheds_in_bounded_time_without_waiting_for_a_new_image(poll_ms):
    seq = approach_sequence()
    seq.state = MatchState.TRANSPORT_ALIGN_GREEN
    for ms in range(0, 201, poll_ms):
        now = ms * 1_000_000
        gyro = round(max(0, 1.89 - ms * .02) * 1e6)
        seq.observe_grasp_motion(motion_sample(now, gyro=gyro))
        seq._record_pose_history(now, 0.0, 0.0)
        if seq.state is MatchState.TRANSPORT_ALIGN_GREEN:
            decision = seq._step_formal_green_align(now)
        else:
            decision = seq._step_formal_green_approach(now, 0.0)
        if decision.linear_velocity_m_s > 0:
            break
    else:
        pytest.fail('rotation did not hand off to a real forward action')
    assert ms < 200


def test_new_danger_in_navigation_path_does_not_interrupt_approach():
    seq = approach_sequence()
    now = 100_000_000
    seq._record_pose_history(now, 0.0, 0.0)
    seq._update_tracker(now, snapshot(2, now,
        observation(2, now, GroundPoint(900, 0)),
        observation(2, now, GroundPoint(300, 0), target_class=TargetClass.BLUE_DANGER, box_x=40)))
    seq._refresh_grasp_association(now)
    decision = seq._step_formal_green_approach(now, 0.0)
    assert decision.linear_velocity_m_s > 0
    assert decision.reason == 'approach_green_with_capture_pose_alignment'


def test_old_snapshot_cannot_refresh_target_age():
    seq = approach_sequence()
    old = snapshot(1, 0, observation(1, 0, GroundPoint(900, 0)))
    for now in range(0, 1_100_000_000, 5_000_000):
        seq._update_tracker(now, old)
    assert seq._selected_target().last_seen_timestamp_ns == 0
    assert not seq._target_is_fresh(seq._selected_target(), 1_100_000_000)


def test_recent_wheel_fallback_does_not_claim_physical_stationary_evidence():
    seq = approach_sequence()
    window = WheelFeedbackWindow(.001, .001, 160_000_000)
    for now, count in [(0, 0), (10_000_000, 200), (20_000_000, 400)]:
        sample = motion_sample(now, count=count)
        seq.observe_grasp_motion(sample)
        window.observe(sample)
    invalid = motion_sample(30_000_000, count=600,
                            flags=SensorFlags.RIGHT_ENCODER_VALID | SensorFlags.IMU_VALID)
    seq.observe_grasp_motion(invalid)
    window.observe(invalid)
    assert window.usable(30_000_000)
    assert seq.grasp_stationary_since_ns(30_000_000) is None


@pytest.mark.parametrize('poll_ms,frame_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
def test_imu_flag_flicker_keeps_real_forward_motion_without_claiming_stop(
    poll_ms, frame_ms, delay_ms,
):
    seq = approach_sequence()
    window = WheelFeedbackWindow(.001, .001, 160_000_000)
    clock = FakeClock()
    channel = FakeCarChannel()
    controller = MotionController(channel, limits(), monotonic_ns=clock)
    latest = None
    for ms in range(0, 1001, poll_ms):
        clock.timestamp_ns = now = ms * 1_000_000
        if ms % 10 == 0:
            # The latest log has advancing encoders but flags=12 for one sample.
            sample = motion_sample(now, count=ms // 5,
                flags=SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID
                | (SensorFlags.IMU_VALID if ms % 30 == 0 else SensorFlags(0)))
            seq.observe_grasp_motion(sample)
            window.observe(sample)
        capture_ms = ((ms - delay_ms) // frame_ms) * frame_ms
        if capture_ms >= 0:
            capture = capture_ms * 1_000_000
            items = [observation(capture_ms, capture, GroundPoint(900, 0))]
            if capture_ms // frame_ms % 2:
                items.append(observation(capture_ms, capture, GroundPoint(900, 45), box_x=40))
            latest = snapshot(capture_ms, capture, *items)
        if latest is not None:
            seq._update_tracker(now, latest)
        seq._record_pose_history(now, 0.0, 0.0)
        if ms >= 10:
            assert window.usable(now)
            decision = seq._step_formal_green_approach(now, 0.0)
            assert decision.linear_velocity_m_s > 0
            controller.drive_wheel_limited(decision.linear_velocity_m_s,
                                           decision.angular_velocity_rad_s)
            controller.update()
            assert seq.grasp_stationary_since_ns(now) is None
    assert min(controller.commanded_wheel_speeds_m_s) > 0
    assert all(frame[0] == MessageType.SET_WHEEL_SPEED for frame in channel.sent)


def test_imu_fallback_uses_encoder_yaw_and_expires_without_retiming_imu():
    window = WheelFeedbackWindow(.001, .001, 160_000_000)
    window.observe(motion_sample(0))
    window.observe(motion_sample(10_000_000, count=2, gyro=500_000))
    assert window.angular_velocity_rad_s(10_000_000, wheel_track_m=.2,
                                         gyro_z_sign=-1) == -.5
    for ms in range(20, 171, 10):
        # An invalid gyro value must never change the heading.
        sample = replace(motion_sample(ms * 1_000_000, count=ms // 5, gyro=99_000_000,
            flags=SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID),
            right_encoder_count=ms // 5 + (ms - 10) // 10)
        window.observe(sample)
        assert window.angular_velocity_rad_s(ms * 1_000_000, wheel_track_m=.2,
                                             gyro_z_sign=-1) == pytest.approx(.5)
    assert window.imu_timestamp_ns == 10_000_000
    assert not window.usable(170_000_001)
    assert window.angular_velocity_rad_s(170_000_001, wheel_track_m=.2,
                                         gyro_z_sign=-1) is None


def test_saturated_gyro_remains_unusable_during_feedback_fallback():
    window = WheelFeedbackWindow(.001, .001, 160_000_000)
    window.observe(motion_sample(0))
    window.observe(motion_sample(10_000_000, count=2))
    window.observe(motion_sample(20_000_000, count=4,
        flags=SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID
        | SensorFlags.GYRO_SATURATED))
    assert not window.usable(20_000_000)
