"""Boundary correction owns encoder progress independently of slow images."""
from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.breakup_planner import forward_shift_for_reverse_path_mm
from rescue_vision.app.match import MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import TargetClass
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot
from test_match_breakup import sequence


LOG_POSITION = FieldPoint(-488.7411394765467, -836.8060234429158)
LOG_HEADING = 2.043492446987238


def shift(start, heading, distance_mm=250):
    runtime = load_runtime_config('configs/runtime.match.yaml')
    return forward_shift_for_reverse_path_mm(runtime.world.static_map, start, heading,
        distance_mm, (-1500, 1500, -1500, 1500), 210, 170, 20)


def test_oblique_blue_zone_overrun_uses_along_path_distance():
    required = 250 - (-1030 - LOG_POSITION.y) / -math.sin(LOG_HEADING)
    assert shift(LOG_POSITION, LOG_HEADING) == pytest.approx(required + 20)
    assert shift(LOG_POSITION, LOG_HEADING) == pytest.approx(53.0, abs=0.1)


@pytest.mark.parametrize('start,heading', [
    (FieldPoint(-1200, 0), 0), (FieldPoint(1200, 0), math.pi),
    (FieldPoint(800, -1200), math.pi/2), (FieldPoint(800, 1200), -math.pi/2),
])
def test_field_overrun_moves_forward_by_excess_plus_margin(start, heading):
    assert shift(start, heading) == pytest.approx(180)


def test_correction_cannot_cross_a_zone_or_leave_the_opposite_field_edge():
    assert shift(FieldPoint(0, 1100), math.pi/2) is None
    assert shift(FieldPoint(0, 0), 0, 2700) is None


def recovering(start=LOG_POSITION, heading=LOG_HEADING):
    seq = sequence(initial_field_position=start)
    seq.config = replace(seq.config, misgrasp_backup_distance_m=0.25)
    seq._breakup_clearance_mm = 170
    seq._gripper_full_travel_time_ns = 100_000_000
    seq._latest_heading_rad = heading
    seq._begin_misgrasp_recovery(0, 'confirmed_wrong_cargo')
    return seq


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_escape_then_reverse_progress_with_slow_flickering_perception(poll_ms, delay_ms, period_ms):
    seq = recovering()
    distance, speed = 0.0, 0.0
    latest = None
    saw_forward = saw_reverse = False
    first_forward_mm = None
    for ms in range(0, 4500, poll_ms):
        now = ms * 1_000_000
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            seq.observe_grasp_motion(replace(motion_sample(now), telemetry_sequence=ms//10,
                left_encoder_count=round(distance * 200_000), right_encoder_count=round(distance * 200_000)))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            frame = 1 + (ms-delay_ms)//period_ms
            capture = now-delay_ms*1_000_000
            # Peripheral green appears/disappears, well outside the motion.
            targets = (observation(frame, capture, GroundPoint(600, 600)),) if frame % 2 else ()
            latest = replace(snapshot(frame, capture, *targets), result_timestamp_ns=now, timing=None)
        decision = seq.step(now, perception=latest, heading_rad=LOG_HEADING,
            cumulative_distance_m=distance, left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        speed = decision.linear_velocity_m_s
        if speed > 0:
            saw_forward = True
            first_forward_mm = first_forward_mm or seq._misgrasp_forward_distance_m * 1000
            if ms < delay_ms:
                assert latest is None  # Encoder action starts before any new image.
        if speed < 0:
            saw_reverse = True
            assert saw_forward
        if decision.state is MatchState.MISGRASP_SETTLE:
            break
    else:
        pytest.fail(decision.reason)
    assert saw_forward and saw_reverse and ms < 4000
    assert first_forward_mm == pytest.approx(53, abs=0.1)
    assert seq._misgrasp_release_pose.position == LOG_POSITION
    assert distance == pytest.approx(0.053-0.25, abs=0.012)


def test_forward_escape_rejects_current_danger_and_invalid_telemetry():
    seq = recovering()
    for ms in range(0, 210, 10):
        seq.observe_grasp_motion(motion_sample(ms*1_000_000))
    now = 200_000_000
    danger = snapshot(1, now, observation(1, now, GroundPoint(180, 0), target_class=TargetClass.BLUE_DANGER))
    decision = seq.step(now, perception=danger, heading_rad=LOG_HEADING,
        cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert decision.linear_velocity_m_s == 0
    assert 'obstructed' in decision.reason
    for ms in (10, 20):
        seq.observe_grasp_motion(motion_sample(now+ms*1_000_000, flags=SensorFlags.RIGHT_ENCODER_VALID | SensorFlags.IMU_VALID))
    decision = seq.step(now+20_000_000, perception=danger, heading_rad=LOG_HEADING,
        cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert decision.linear_velocity_m_s == 0
    assert 'control_state_invalid' in decision.reason


def test_new_danger_interrupts_an_active_escape_and_clear_view_resumes_it():
    seq = recovering()
    for ms in range(0, 210, 10):
        seq.observe_grasp_motion(motion_sample(ms*1_000_000))
    kwargs = dict(heading_rad=LOG_HEADING, cumulative_distance_m=0,
                  left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    first = seq.step(200_000_000, perception=None, **kwargs)
    assert first.linear_velocity_m_s > 0
    danger = snapshot(1, 210_000_000, observation(1, 210_000_000,
        GroundPoint(180, 0), target_class=TargetClass.BLUE_DANGER))
    seq.observe_grasp_motion(motion_sample(210_000_000))
    blocked = seq.step(210_000_000, perception=danger, **kwargs)
    assert blocked.linear_velocity_m_s == 0 and 'obstructed' in blocked.reason
    seq.observe_grasp_motion(motion_sample(220_000_000))
    # A late older empty image cannot replace the newer danger evidence.
    old = seq.step(220_000_000, perception=snapshot(2, 205_000_000), **kwargs)
    assert old.linear_velocity_m_s == 0
    seq.observe_grasp_motion(motion_sample(230_000_000))
    resumed = seq.step(230_000_000, perception=snapshot(3, 230_000_000), **kwargs)
    assert resumed.linear_velocity_m_s > 0
    gap = seq.step(600_000_000, perception=None, **kwargs)
    assert gap.linear_velocity_m_s == 0 and 'control_state_invalid' in gap.reason


def test_escape_deadline_does_not_restart_while_old_region_reappears():
    seq = recovering()
    kwargs = dict(heading_rad=LOG_HEADING, cumulative_distance_m=0,
                  left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    for ms in range(0, 210, 10):
        seq.observe_grasp_motion(motion_sample(ms*1_000_000))
    first = seq.step(200_000_000, perception=None, **kwargs)
    assert first.linear_velocity_m_s > 0
    deadline = seq._noncontact_started_ns + round(seq._noncontact_budget_s*1e9)
    for ns in range(210_000_000, deadline+10_000_000, 10_000_000):
        seq.observe_grasp_motion(motion_sample(ns))
        scene = snapshot(ns//10_000_000, ns, observation(ns//10_000_000, ns, GroundPoint(400, 600)))
        decision = seq.step(ns, perception=scene, **kwargs)
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert seq._misgrasp_forward_distance_m is None
    assert 'misgrasp_boundary_forward_timeout' in decision.reason
    seq.observe_grasp_motion(motion_sample(deadline+10_000_000))
    again = seq.step(deadline+10_000_000, perception=scene, **kwargs)
    assert again.state is not MatchState.MISGRASP_BACKUP
    assert seq._misgrasp_forward_distance_m is None
