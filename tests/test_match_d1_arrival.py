"""D1 accepts the stopped landing; D2 retains precise endpoint correction."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.motion.relative_action import RelativeActionController, RelativeActionKind
from test_gripper_width_sequence import motion_sample
from test_match import make_sequence, observation, runtime_config, snapshot, start_sequence
from test_relative_action import feedback


def arrival_controller() -> RelativeActionController:
    controller = RelativeActionController()
    controller.set_tolerances(position_tolerance=0.02, heading_tolerance=0.02)
    controller.begin(RelativeActionKind.STRAIGHT, 1.0, start_heading_rad=0,
                     target_heading_rad=0, timestamp_ns=0, cruise_speed=0.5,
                     stop_on_arrival=True)
    return controller


@pytest.mark.parametrize("arrival", [0.99, 1.15])
def test_d1_arrival_latches_brake_through_overrun_rebound_and_heading_error(arrival):
    controller = arrival_controller()
    approach = controller.update(feedback(10_000_000, progress=0.5, heading_rad=0.1))
    assert approach.linear_velocity_m_s > 0
    assert approach.angular_velocity_rad_s < 0  # Still correct heading en route.
    braking = controller.update(feedback(20_000_000, progress=arrival,
        heading_rad=0.1, left=0.2, right=0.2, angular=0.1))
    assert not braking.complete
    assert braking.linear_velocity_m_s == braking.angular_velocity_rad_s == 0
    # A braking rebound outside tolerance must not restart forward motion.
    waiting = controller.update(feedback(30_000_000, progress=0.95, heading_rad=0.1,
        stationary_since_ns=30_000_000, stationary_latest_ns=30_000_000))
    assert not waiting.complete
    assert waiting.linear_velocity_m_s == waiting.angular_velocity_rad_s == 0
    # Re-reading the device sample cannot complete stationary confirmation.
    repeated = controller.update(feedback(80_000_000, progress=0.95, heading_rad=0.1,
        age_s=0.05, stationary_since_ns=30_000_000, stationary_latest_ns=30_000_000))
    assert not repeated.complete
    stopped = controller.update(feedback(90_000_000, progress=0.95, heading_rad=0.1,
        stationary_since_ns=30_000_000, stationary_latest_ns=90_000_000))
    assert stopped.complete
    assert stopped.reason.startswith("arrival_stopped_accept_actual_pose:")


@pytest.mark.parametrize("invalid", [
    {"telemetry_age_s": 0.3}, {"telemetry_age_s": None},
    {"left_wheel_velocity_m_s": None}, {"heading_rad": None},
    {"angular_velocity_rad_s": None}, {"stationary_since_ns": None},
    {"left_wheel_velocity_m_s": 0.2}, {"angular_velocity_rad_s": 0.1},
])
def test_d1_arrival_does_not_replace_required_motion_feedback(invalid):
    controller = arrival_controller()
    controller.update(feedback(20_000_000, progress=1.15, left=0.2, right=0.2))
    sample = feedback(100_000_000, progress=1.15, stationary_since_ns=30_000_000,
                      stationary_latest_ns=100_000_000)
    command = controller.update(replace(sample, **invalid))
    assert not command.complete
    assert command.linear_velocity_m_s == command.angular_velocity_rad_s == 0


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
def test_match_d1_overrun_stops_and_advances_without_reverse_or_new_frame(
    poll_ms, frame_ms, delay_ms,
):
    seq = make_sequence(config=runtime_config(safe_zone_grab_to_d1_speed_m_s=0.5),
                        initial_field_position=FieldPoint(-165, 200))
    start_sequence(seq)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = "forward_d1_line"
    seq._transport_forward_distance_m = 0.1
    seq._d1_line_heading_rad = math.pi / 2

    def flickering(frame, capture_ns, pose):
        del pose
        targets = (observation(frame, capture_ns, GroundPoint(1000, 500)),) if frame % 2 else ()
        return snapshot(frame, capture_ns, *targets)

    plant = MotionPlant(seq, heading=math.pi / 2, dt=poll_ms / 1000,
        latency_s=delay_ms / 1000, frame_interval_s=frame_ms / 1000, perception=flickering)
    plant.until(lambda d: plant.latest is not None, seconds=1)
    # Overrun while still translating and rotating; retain a delayed old frame.
    plant.distance = 0.25
    plant.linear, plant.angular = 0.2, 0.1
    plant.heading += 0.1
    previous_frame = plant.latest
    plant.perception = None
    plant.pending.clear()
    begin = len(plant.records)
    start_ns = plant.time_ns
    complete = plant.until(lambda d: d.state is MatchState.TRANSPORT_RELEASE, seconds=1)
    assert plant.time_ns - start_ns <= 800_000_000
    assert plant.latest is previous_frame
    assert all(d.linear_velocity_m_s == d.angular_velocity_rad_s == 0
               for d in plant.records[begin:])
    assert plant.distance > 0.25  # Accept actual landing, not the 0.1 m endpoint.
    assert complete.reason == "safe_zone_d1_closed_loop_complete_stop_before_calibration"
    assert seq._safe_zone_phase == "stopping_before_calibration"


def test_d2_still_corrects_overrun_and_final_heading():
    seq = make_sequence(initial_field_position=FieldPoint(-165, 700))
    start_sequence(seq)
    seq._latest_heading_rad = 0
    seq._latest_cumulative_distance_m = 0
    seq._latest_speed_feedback = (0, 0)

    def command(now_ns, progress, heading=0):
        seq._latest_heading_rad = heading
        seq._latest_cumulative_distance_m = progress
        # Use real stationary telemetry, independently of perception.
        seq.observe_grasp_motion(motion_sample(now_ns))
        return seq._safe_zone_forward_command(now_ns, key="safe_zone_d2_forward",
            target_distance_m=0.1, speed_m_s=0.5, target_heading_rad=0,
            position_tolerance_mm=20)

    assert command(10_000_000, 0).linear_velocity_m_s > 0
    assert command(20_000_000, 0.25).linear_velocity_m_s < 0
    trim = command(30_000_000, 0.1, heading=0.3)
    assert trim.angular_velocity_rad_s < 0
    assert not trim.complete
