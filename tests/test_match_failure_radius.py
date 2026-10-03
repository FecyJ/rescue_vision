"""Physical failure memory must leave adjacent supplies eligible."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from test_gripper_width_sequence import snapshot_at
from test_match_near_field import _sequence
from test_near_field_grasp import GREEN, target


def failed_sequence(*, cluster_mm: float = 100.0):
    flow = _sequence(transports=1, max_observation_age_ms=1000)
    flow.config = replace(flow.config, cluster_group_ground_mm=cluster_mm,
                          green_max_age_ms=1000)
    flow._started = True
    flow._latest_heading_rad = 0
    flow._latest_cumulative_distance_m = 0
    flow._record_pose_history(0, 0, 0)
    flow._adopt_grasp_task(0, track_id=1, target_class=GREEN,
                          point=GroundPoint(300, 0), field=FieldPoint(300, 0))
    flow._remember_near_field_failure(0, 'no_safe_grasp_or_recovery')
    flow._grasp_task = None
    return flow


@pytest.mark.parametrize('cluster_mm', [30, 100, 200])
@pytest.mark.parametrize('offset_mm,blocked', [(0, True), (40, True), (40.01, False), (52, False)])
def test_failure_radius_is_40_mm_regardless_of_cluster_distance(cluster_mm, offset_mm, blocked):
    flow = failed_sequence(cluster_mm=cluster_mm)
    member, = flow._tracker.update(1, (target(99, y=offset_mm, timestamp=1).observation,))
    assert flow._target_attempt_blocked(member, 1) is blocked
    assert flow._target_attempt_blocked(replace(member, track_id=member.track_id + 100), 1) is blocked


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_delayed_neighbor_is_selected_while_failed_target_reappears(poll_ms, delay_ms, period_ms):
    flow = failed_sequence()
    # Fast polling and repeated scenes never erase the original physical failure.
    for frame in range(1, 4):
        capture_ns = frame * period_ms * 1_000_000
        published_ns = capture_ns + delay_ms * 1_000_000
        for now in range(flow._last_timestamp_ns or 0, published_ns + 1, poll_ms * 1_000_000):
            flow._record_pose_history(now, 0, 0)
        flow._last_timestamp_ns = published_ns
        members = [target(1, timestamp=capture_ns, frame=frame)]
        if frame == 3:
            members.append(target(2, y=52, timestamp=capture_ns, frame=frame))
        flow._latest_perception = snapshot_at(frame, capture_ns, tuple(members))
        tracks = flow._tracker.update(capture_ns, flow._latest_perception.observations)
        failed = next(t for t in tracks if t.ground_point.y == 0)
        assert flow._target_attempt_blocked(replace(failed, track_id=100 + frame), published_ns)
        if frame < 3:
            assert flow._find_approach_seed(published_ns, prefer_nearest=True) is None
    neighbor = next(t for t in tracks if t.ground_point.y == 52)
    decision = flow._return_to_near_field_search(published_ns, 'no_safe_grasp_or_recovery')
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert flow.selected_track_id == neighbor.track_id
    assert not flow._target_attempt_blocked(neighbor, published_ns)
