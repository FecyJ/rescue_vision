"""Bounded numeric traces from the two real 2026-10-26 matches."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rescue_vision.motion.collision import CollisionDetector, CollisionRecoveryConfig
from rescue_vision.motion.protocol import OdometryImu, SensorFlags


CASES = json.loads(Path(__file__).with_name("collision_response_20261026.json").read_text())["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["source"])
def test_competition_command_response_does_not_trigger_collision(case):
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    for index, row in enumerate(case["samples"]):
        host_us, device_us, flags, left, right, target_left, target_right, measured_left, measured_right = row
        sample = OdometryImu(index, 1_000_000_000 + host_us * 1000, index,
            1_000_000 + device_us, 0, 0, 0, 0, 0, 0, 0, 9800, 2500, SensorFlags(flags))
        event = detector.observe(sample, commanded_speeds_m_s=(left, right),
            target_speeds_m_s=(target_left, target_right),
            measured_speeds_m_s=(measured_left, measured_right), enabled=True)
        assert event is None, (case["source"], host_us, event.diagnostic())
