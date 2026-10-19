"""A launch heading anchor supersedes preparation gaps, not later gaps."""

from __future__ import annotations

import math

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import MatchPreflight, MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from test_match import make_sequence, observation, snapshot


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_launch_discards_preparation_gap_but_new_transport_gap_still_recovers(
    poll_ms, delay_ms, period_ms,
):
    seq = make_sequence(initial_field_position=FieldPoint(-500, -300))
    seq.preflight(0, MatchPreflight(True, True, True, True, True, True))
    seq.observe_heading_gap(100_000_000)
    seq.start(1_000_000_000)

    def flickering(frame, capture_ns, pose):
        del pose
        targets = (observation(frame, capture_ns, GroundPoint(1500, 700)),) if frame % 2 else ()
        return snapshot(frame, capture_ns, *targets)

    position, target = seq.estimated_field_position, seq._safe_zone_d1_target()
    heading = math.atan2(target.y - position.y, target.x - position.x)
    plant = MotionPlant(seq, heading=heading, dt=poll_ms / 1000,
        latency_s=delay_ms / 1000, frame_interval_s=period_ms / 1000, perception=flickering)
    # Handoff through the production close-complete path with one supply.
    seq.state = MatchState.TRANSPORT_CLOSE_GRIPPER
    seq._gripper_phase_started_ns = 0
    plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=2)
    assert seq.carried_target_count == 1
    assert seq._safe_zone_phase == "forward_d1_line"
    assert not seq._heading_requires_visual_correction
    assert seq._heading_gap_timestamp_ns is None
    assert not any("safe_zone_nominal_heading" in d.reason for d in plant.records)
    plant.until(lambda d: plant.frame >= 4 and plant.latest is not None, seconds=2)
    assert plant.distance > 0

    # A gap during delivery must still cancel the absolute route, even with
    # no new image. Carrying cargo and the gap's actual time are retained.
    plant.perception = None
    plant.pending.clear()
    previous_frame = plant.latest
    gap_ns = plant.time_ns
    seq.observe_heading_gap(gap_ns)
    assert seq._heading_requires_visual_correction
    assert seq._heading_gap_timestamp_ns == gap_ns
    assert seq._safe_zone_phase == "aligning_to_safe_zone_nominal"
    plant.until(lambda d: d.angular_velocity_rad_s != 0, seconds=1)
    assert plant.latest is previous_frame
    assert seq.carried_target_count == 1
    assert "safe_zone_nominal_heading" in plant.decision.reason
