from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.motion.heading import HeadingTracker
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample


def tracker():
    per_count = 2 * math.pi * .033 / 60000
    return HeadingTracker(per_count, per_count, .235, -1, .16)


def test_match1431_missing_1260_ms_recovers_93_degree_encoder_turn():
    heading = tracker()
    first = replace(motion_sample(169_431_000_000), sample_timestamp_us=428502000,
                    left_encoder_count=7230540, right_encoder_count=3875662)
    second = replace(motion_sample(170_712_000_000), sample_timestamp_us=429762000,
                     left_encoder_count=7286038, right_encoder_count=3820339)
    heading.observe(first)
    delta = heading.observe(second)
    assert math.degrees(delta.delta_rad) == pytest.approx(-93.372587)
    assert delta.source == 'encoder_gap'
    assert delta.requires_visual_correction
    # The following fresh gyro sample contributes only its own 10 ms.
    next_sample = replace(second, sample_timestamp_us=429772000, gyro_z_urad_s=-1000000)
    assert heading.observe(next_sample).delta_rad == pytest.approx(.01)
    assert heading.observe(next_sample).delta_rad == 0


def test_gyro_integration_does_not_depend_on_encoder_validity_or_host_delay():
    heading = tracker()
    heading.observe(motion_sample(0))
    delayed = replace(motion_sample(10_000_000, gyro=-2000000, flags=SensorFlags.IMU_VALID),
                      received_timestamp_ns=2_000_000_000)
    delta = heading.observe(delayed)
    assert delta.source == 'gyro'
    assert delta.delta_rad == pytest.approx(.02)
    assert not delta.requires_visual_correction


def test_long_gap_never_extrapolates_last_gyro_over_missing_history():
    heading = tracker()
    heading.observe(motion_sample(0))
    delta = heading.observe(motion_sample(1_260_000_000, gyro=3000000,
                                         flags=SensorFlags.IMU_VALID))
    assert delta.delta_rad == 0
    assert delta.source == 'unrecoverable_gap'
    assert delta.requires_visual_correction


def test_invalid_gyro_uses_actual_wheel_differences_once():
    heading = tracker()
    heading.observe(motion_sample(0))
    sample = replace(motion_sample(10_000_000, flags=SensorFlags.LEFT_ENCODER_VALID |
                                  SensorFlags.RIGHT_ENCODER_VALID),
                     left_encoder_count=-100, right_encoder_count=100)
    assert heading.observe(sample).delta_rad == pytest.approx(200 * heading.left_m_per_count / .235)
    assert heading.observe(sample).delta_rad == 0
