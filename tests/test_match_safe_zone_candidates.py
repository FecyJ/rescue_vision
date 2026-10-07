from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass, UndistortedBoundingBox
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot
from test_match_breakup_latency import with_safe_zone
from test_match_near_field import _sequence


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
def test_orange_overlapping_opponent_bbox_advances_with_delayed_frames(poll_ms, delay_ms, period_ms):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER
    latest = None
    for ms in range(0, 2200, poll_ms):
        now = ms * 1_000_000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            frame = (ms-delay_ms)//period_ms+1
            capture = (ms-delay_ms)*1_000_000
            members = [observation(frame,capture,GroundPoint(700,0),target_class=TargetClass.ORANGE_INJURED)]
            if frame % 2 == 0:
                members.append(observation(frame,capture,GroundPoint(900,350),target_class=TargetClass.BLACK_CORE,box_x=60))
            latest = with_safe_zone(frame,capture,UndistortedBoundingBox(0,0,40,40),members)
        decision = flow.step(now,perception=latest,heading_rad=0.0,cumulative_distance_m=0.0,
            left_speed_feedback_m_s=0.0,right_speed_feedback_m_s=0.0)
        if decision.linear_velocity_m_s > 0:
            assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN
            assert flow.grasp_task.entry_class is TargetClass.ORANGE_INJURED
            break
    else:
        pytest.fail(f'Orange was never approached: {decision.reason}')


@pytest.mark.parametrize('capture_point,in_zone', [(GroundPoint(100,1350),True),(GroundPoint(700,0),False)])
def test_safe_zone_membership_uses_capture_pose_after_rotation(capture_point, in_zone):
    flow = _sequence(transports=1)
    flow._latest_heading_rad = 0.0
    flow._record_pose_history(0,0.0,0.0)
    flow._fallback_field_position = FieldPoint(900,0)
    flow._latest_heading_rad = math.pi / 2
    flow._record_pose_history(600_000_000,math.pi / 2,0.9)
    flow._last_timestamp_ns = 600_000_000
    assert flow._ground_in_safe_zone(capture_point,0) is in_zone


def test_overlapping_bbox_without_ground_geometry_does_not_invent_delivery():
    flow = _sequence(transports=1)
    item = replace(observation(1,0,GroundPoint(700,0)),ground_point=None)
    scene = with_safe_zone(1,0,UndistortedBoundingBox(0,0,40,40),(item,))
    assert flow.grasp_excluded_observation_indices(scene) == frozenset()
    flow._update_tracker(0,scene)
    assert not flow._graspable_target_is_usable(flow._tracker.tracks[0])
