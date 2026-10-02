"""2148 recording: blocked relocation must still produce actual progress."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.app.breakup_planner import relocation_segment_clear
from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass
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


def test_escape_still_rejects_danger_and_unavailable_capture_pose():
    seq = sequence(initial_field_position=FieldPoint(1400,0))
    seq._latest_heading_rad = math.pi
    seq._record_pose_history(0,math.pi,0.)
    seq._latest_perception = snapshot(1,0,observation(1,0,GroundPoint(300,0),target_class=TargetClass.BLUE_DANGER))
    assert seq._relocation_path_clear(0,math.pi,0.3) is False
    seq._latest_perception = snapshot(2,0)
    assert seq._relocation_path_clear(0,math.pi,0.3) is True
    seq._latest_perception = snapshot(3,0,observation(3,0,GroundPoint(800,0)))
    seq._pose_history.clear()
    assert seq._relocation_path_clear(0,math.pi,0.3) is None
