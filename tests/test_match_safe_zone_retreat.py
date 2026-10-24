"""1955 log: existing safe-zone clearance overlap must permit retreat."""
from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot


LOG_POSITION = FieldPoint(489.61528475743296, -990.3795333019634)
LOG_HEADING = -2.9382


def recovering(position=LOG_POSITION, heading=LOG_HEADING, *, retaining=False):
    seq = load_runtime_config("configs/runtime.match.yaml").build_match_sequence()
    seq._started = True
    seq._fallback_field_position = position
    seq._latest_heading_rad = heading
    seq.config = replace(seq.config, misgrasp_backup_distance_m=.15)
    seq._begin_misgrasp_recovery(0, "near_cargo_blue_danger" if retaining else "confirmed_wrong_cargo")
    assert (seq._misgrasp_recheck_phase != "idle") is retaining
    return seq


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("side", [-1, 1])
def test_logged_overlap_backs_out_and_finishes_with_slow_flickering_frames(
    poll_ms, delay_ms, period_ms, side,
):
    start = FieldPoint(LOG_POSITION.x, side * abs(LOG_POSITION.y))
    heading = side * abs(LOG_HEADING)
    seq = recovering(start, heading)
    distance = speed = 0.0
    latest = None
    first_move_ms = None
    for ms in range(0, 3000, poll_ms):
        now = ms * 1_000_000
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            seq.observe_grasp_motion(replace(motion_sample(now), telemetry_sequence=ms // 10,
                left_encoder_count=round(distance * 200_000), right_encoder_count=round(distance * 200_000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            frame = (ms - delay_ms) // period_ms + 1
            capture = now - delay_ms * 1_000_000
            targets = (observation(frame, capture, GroundPoint(700, 700)),) if frame % 2 else ()
            latest = replace(snapshot(frame, capture, *targets), result_timestamp_ns=now, timing=None)
        decision = seq.step(now, perception=latest, heading_rad=heading,
            cumulative_distance_m=distance, left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        speed = decision.linear_velocity_m_s
        assert speed <= 0, decision.reason
        if speed < 0 and first_move_ms is None:
            first_move_ms = ms
            assert latest is None  # No new image is needed to escape.
        if decision.state is MatchState.MISGRASP_SETTLE:
            break
    else:
        pytest.fail(decision.reason)
    assert first_move_ms is not None and first_move_ms < delay_ms
    assert ms < 2500
    assert seq.estimated_field_position.x > 500
    assert seq._misgrasp_forward_distance_m is None
    assert distance == pytest.approx(-.15, abs=.01)
    assert seq._misgrasp_release_pose.position == start


def test_retaining_recheck_can_start_inside_safe_zone_clearance_without_releasing():
    seq = recovering(retaining=True)
    for ms in range(0, 210, 10):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
    decision = seq.step(200_000_000, perception=None, heading_rad=LOG_HEADING,
        cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert decision.linear_velocity_m_s < 0
    assert seq._misgrasp_recheck_phase == "move"
    assert decision.gripper_angles_deg == seq._near_adjust_half_open_angles_deg


@pytest.mark.parametrize("start,heading,distance,allowed", [
    (LOG_POSITION, LOG_HEADING + math.pi, .15, True),
    (LOG_POSITION, LOG_HEADING, .15, False),  # Deeper into existing overlap.
    (LOG_POSITION, math.pi / 2, .15, False),  # Traverse to the far edge instead of exiting nearby.
    (FieldPoint(600, -990), math.pi, .15, False),  # A new intrusion.
    (LOG_POSITION, LOG_HEADING + math.pi, 1.0, False),  # Field boundary.
    (FieldPoint(0, 0), 0, .15, True),
])
def test_escape_checks_complete_segment_and_keeps_normal_grasp_exclusion(start, heading, distance, allowed):
    seq = recovering(start, heading)
    assert seq._near_field_segment_clear(heading, distance, allow_safe_zone_exit=True) is allowed
    if start == LOG_POSITION:
        assert seq._near_field_segment_clear(heading, distance) is False


@pytest.mark.parametrize("invalid", ["flags", "gap", "reversed"])
def test_overlap_escape_requires_usable_control_feedback(invalid):
    seq = recovering()
    for ms in range(0, 210, 10):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
    first = seq.step(200_000_000, perception=None, heading_rad=LOG_HEADING,
        cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert first.linear_velocity_m_s < 0
    now = 220_000_000
    if invalid == "flags":
        for ms in (210, 220):
            seq.observe_grasp_motion(motion_sample(ms * 1_000_000, flags=SensorFlags(0)))
    elif invalid == "gap":
        now = 600_000_000
    else:
        seq.observe_grasp_motion(replace(motion_sample(now), sample_timestamp_us=199_000))
    decision = seq.step(now, perception=None, heading_rad=LOG_HEADING,
        cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert decision.linear_velocity_m_s == 0
    assert "control_state_invalid" in decision.reason


@pytest.mark.parametrize("motion", ["duplicate", "rotating"])
def test_escape_does_not_start_without_real_stationary_evidence(motion):
    seq = recovering()
    for ms in range(0, 210, 10):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
    sample = motion_sample(220_000_000, gyro=400_000 if motion == "rotating" else 0)
    if motion == "duplicate":
        sample = replace(sample, sample_timestamp_us=200_000)
    seq.observe_grasp_motion(sample)
    decision = seq.step(220_000_000, perception=None, heading_rad=LOG_HEADING, cumulative_distance_m=0)
    assert decision.linear_velocity_m_s == 0
    assert decision.state is MatchState.MISGRASP_OPEN
    assert "misgrasp_wait_open_stop" in decision.reason


def test_no_forward_or_reverse_solution_leaves_recovery_and_does_not_restart_on_old_frame():
    # Reverse goes deeper; forward first crosses the existing forbidden box.
    seq = recovering(heading=0)
    scene = snapshot(1, 0)
    for ms in range(0, 210, 10):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
    decision = seq.step(200_000_000, perception=scene, heading_rad=0, cumulative_distance_m=0)
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert "misgrasp_boundary_forward_unavailable" in decision.reason
    assert decision.gripper_posture is GripperPosture.CLOSED
    for ms in range(210, 710, 10):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
        decision = seq.step(ms * 1_000_000, perception=scene, heading_rad=0, cumulative_distance_m=0)
        assert decision.state is not MatchState.MISGRASP_BACKUP
    assert decision.angular_velocity_rad_s != 0
