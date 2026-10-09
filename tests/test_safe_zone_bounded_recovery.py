"""Bounded recovery from failed safe-zone calibration."""
from __future__ import annotations

import math

import pytest

from rescue_vision.perception import SafeZoneColor
from noncontact_support import MotionPlant


@pytest.mark.parametrize('dt,delay,period', [(.005, .3, .25), (.01, .6, .4)])
def test_persistent_failure_searches_then_new_valid_pair_resumes(dt, delay, period):
    from test_match_missing_zone_search import carrying_sequence, zone_scene
    seq = carrying_sequence()
    seq._safe_zone_phase = 'calibration_evidence_required'
    plant = MotionPlant(seq, heading=math.pi/2, dt=dt,
        latency_s=delay, frame_interval_s=period,
        perception=lambda frame,capture,pose: zone_scene(frame,capture,pose))
    plant.until(lambda d: seq._safe_zone_phase == 'searching_any_safe_zone', seconds=4)
    assert plant.decision.angular_velocity_rad_s > 0
    assert plant.distance == 0
    assert seq.carried_target_count == 1
    plant.perception = lambda frame,capture,pose: zone_scene(frame,capture,pose, SafeZoneColor.RED)
    plant.until(lambda d: seq._safe_zone_phase == 'align_d2_line', seconds=4)
    assert seq.safe_zone_calibration_pose is not None
    assert seq._transport_count == 1
