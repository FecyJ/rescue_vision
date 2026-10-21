"""18:00/18:43: leave the actual safe-zone overlap after delivery."""
from __future__ import annotations

import math

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from test_match import field_to_ground, observation, snapshot
from test_match_near_field import _sequence


@pytest.mark.parametrize("dt,delay,period", [(0.005, 0.3, 0.25), (0.01, 0.6, 0.4)])
@pytest.mark.parametrize("position,heading", [
    (FieldPoint(-152.84, 898.29), 1.08045),
    (FieldPoint(-165, -900), -1.08),
])
def test_static_block_after_first_delivery_moves_without_manual_nudge(dt, delay, period, position, heading):
    seq = _sequence(transports=1, config=load_runtime_config("configs/runtime.match.yaml").match)
    seq._started = True
    seq._fallback_field_position = position
    seq._latest_heading_rad = heading
    seq._latest_cumulative_distance_m = 0.
    seq._adopt_grasp_task(0, track_id=1, target_class=observation(1, 0, GroundPoint(300, 0)).target_class,
        point=GroundPoint(300, 0), field=FieldPoint(200, 600))
    assert seq._near_field_segment_clear(heading, 0.) is True
    assert seq._near_field_segment_clear(heading, 0.2) is False
    failed = seq._return_to_near_field_search(100_000_000, "static_path_blocked")
    assert failed.state is MatchState.RELOCATE_FORWARD
    assert seq.grasp_task is None
    assert not seq._near_field_failures

    # Main-camera targets continue arriving while the measured escape runs.
    # Their field locations and IDs must not cause another stationary handoff.
    def scene(frame, capture_ns, pose):
        point = field_to_ground(pose, FieldPoint(-140, position.y))
        return snapshot(frame, capture_ns, observation(frame, capture_ns, point))

    plant = MotionPlant(seq, heading=heading, dt=dt, latency_s=delay,
        frame_interval_s=period, perception=scene)
    moving = plant.until(lambda d: d.linear_velocity_m_s > 0.05, seconds=5)
    assert moving.state is MatchState.RELOCATE_FORWARD
    assert seq._transport_count == 1
    plant.until(lambda d: d.state is MatchState.SEARCH_CLUSTER, seconds=10)
    assert math.hypot(seq.estimated_field_position.x, seq.estimated_field_position.y) < 50


def test_static_target_route_block_at_legal_origin_still_reselects():
    seq = _sequence(transports=1)
    seq._latest_heading_rad = 0.
    seq._latest_cumulative_distance_m = 0.
    decision = seq._return_to_near_field_search(100_000_000, "static_path_blocked")
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.angular_velocity_rad_s != 0
    assert seq._near_field_failures == []


def test_existing_overlap_does_not_allow_a_route_that_deepens_it():
    seq = _sequence(transports=1)
    seq._fallback_field_position = FieldPoint(-152.84, 898.29)
    seq._latest_heading_rad = math.pi / 2
    assert seq._relocation_path_clear(0, math.pi / 2, 0.3) is False
    assert seq._relocation_path_clear(0, -math.pi / 2, 0.3) is True
