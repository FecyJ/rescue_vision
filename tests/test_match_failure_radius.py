"""Fresh candidates must not inherit a historical failure-region blacklist."""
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
@pytest.mark.parametrize('offset_mm', [0, 40, 40.01, 52])
def test_historical_failure_does_not_exclude_any_fresh_candidate(cluster_mm, offset_mm):
    flow = failed_sequence(cluster_mm=cluster_mm)
    member, = flow._tracker.update(1, (target(99, y=offset_mm, timestamp=1).observation,))
    assert not flow._target_reuses_failed_scene(member, 1)
    assert not flow._target_reuses_failed_scene(replace(member, track_id=member.track_id + 100), 1)


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_delayed_failed_region_reappearance_is_selected_without_robot_relocation(
    poll_ms, delay_ms, period_ms,
):
    flow = failed_sequence()
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER
    capture_ns = period_ms * 1_000_000
    published_ns = capture_ns + delay_ms * 1_000_000
    for now in range(0, published_ns + 1, poll_ms * 1_000_000):
        flow._record_pose_history(now, 0, 0)
    flow._last_timestamp_ns = published_ns
    members = (target(99, timestamp=capture_ns, frame=2),)
    latest = snapshot_at(2, capture_ns, members)
    flow._latest_perception = latest
    flow._tracker.update(capture_ns, latest.observations)
    # The historical failed target is eligible again on real new evidence,
    # with neither 100 mm motion nor a tracker/session identity requirement.
    assert not flow._target_reuses_failed_scene(flow._tracker.tracks[0], published_ns)
    decision = flow._step_dynamic_cluster_search(published_ns, 0)
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert flow.selected_track_id == flow._tracker.tracks[0].track_id
    assert flow.estimated_field_position == FieldPoint(0, 0)
