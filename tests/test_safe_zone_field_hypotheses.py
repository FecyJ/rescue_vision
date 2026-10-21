"""2246 regression: a mirrored red fit outside the field must never drive D2."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.geometry.types import FieldPoint
from rescue_vision.localization import FieldPose2D, SafeZoneCornerLocalizer, SafeZoneCornerRejectionReason
from rescue_vision.perception import FieldFeatureDetectionResult, FieldFeatureQuality, SafeZoneColor, UndistortedBoundingBox
from rescue_vision.world import PhysicalRegionKind, PhysicalStaticRegion
from test_static_landmarks import _safe_zone_from_pose, static_map
from test_match_safe_zone_latency import feed_stationary, setup_sequence


def measured_field_map():
    field = PhysicalStaticRegion('field',PhysicalRegionKind.FIELD,(
        FieldPoint(-1500,-1500),FieldPoint(1500,-1500),
        FieldPoint(1500,1500),FieldPoint(-1500,1500)))
    base = static_map()
    return replace(base,configured_regions=(field,))


def unknown_blue_features(frame,capture_ns,delay_ms,pose):
    zone = _safe_zone_from_pose(pose,color=SafeZoneColor.BLUE)
    zone = replace(zone,physical_color=SafeZoneColor.UNKNOWN,
                   box=UndistortedBoundingBox(10,10,100,100),
                   quality=zone.quality | {FieldFeatureQuality.IDENTITY_UNRESOLVED})
    return FieldFeatureDetectionResult(frame,capture_ns,capture_ns+delay_ms*1_000_000,
                                       (640,480),(zone,),None)


def test_2246_low_residual_red_fit_beyond_far_wall_is_rejected():
    pose = FieldPose2D(FieldPoint(-215,500),math.radians(-93.4))
    prior = FieldPose2D(FieldPoint(-177,509),math.radians(-77.5))
    features = unknown_blue_features(1,1_000_000_000,400,pose)
    # An erroneous red identity reproduces the off-field branch even though
    # metric geometry alone still fits. The log does not store the raw pair.
    zone = replace(features.safe_zones[0],physical_color=SafeZoneColor.RED)
    features = replace(features,safe_zones=(zone,))
    # With no configured field, reproduce the old best-fit failure: same
    # heading but a red translation over 2.7 m outside the real field.
    base = SafeZoneCornerLocalizer(replace(static_map(), configured_regions=()))
    localizer = SafeZoneCornerLocalizer(measured_field_map(), replace(
        base.config, max_observation_age_ms=800))
    without_field = SafeZoneCornerLocalizer(replace(static_map(), configured_regions=()),localizer.config).localize(features,prior_pose=prior)
    assert without_field.observation.physical_color is SafeZoneColor.RED
    assert without_field.observation.pose.position.y > 2700
    fixed = localizer.localize(features,prior_pose=prior)
    assert fixed.observation is None
    assert fixed.rejection is SafeZoneCornerRejectionReason.POSE_OUTSIDE_FIELD


@pytest.mark.parametrize('point', [FieldPoint(1800,500),FieldPoint(-1800,500)])
def test_all_off_field_solutions_return_explicit_rejection(point):
    pose = FieldPose2D(point,-math.pi/2)
    features = unknown_blue_features(1,100,0,pose)
    localization = SafeZoneCornerLocalizer(measured_field_map()).localize(features,prior_pose=pose)
    assert localization.observation is None
    assert localization.rejection is SafeZoneCornerRejectionReason.POSE_OUTSIDE_FIELD


def test_large_real_drift_inside_field_still_corrects():
    observed = FieldPose2D(FieldPoint(170,-42),math.radians(73))
    prior = FieldPose2D(FieldPoint(170,411),math.radians(69.5))
    features = FieldFeatureDetectionResult(1,100,100,(640,480),(_safe_zone_from_pose(observed),),None)
    result = SafeZoneCornerLocalizer(measured_field_map()).localize(features,prior_pose=prior)
    assert result.observation.pose.position.y == pytest.approx(-42)


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
@pytest.mark.parametrize('identity', [SafeZoneColor.UNKNOWN, SafeZoneColor.RED])
def test_opponent_geometry_never_commits_wrong_d2(poll_ms,delay_ms,period_ms,identity):
    seq = setup_sequence()
    seq._safe_zone_corner_localizer = SafeZoneCornerLocalizer(measured_field_map(),seq._safe_zone_corner_localizer.config)
    seq._safe_zone_phase = 'collecting_safe_zone_keys_closed'
    seq._safe_zone_observation_deadline_ns = 1_200_000_000
    seq._fallback_field_position = FieldPoint(-177,509)
    seq._latest_heading_rad = seq._raw_heading_rad = math.radians(-77.5)
    feed_stationary(seq,0,700)
    from test_match import snapshot
    latest = None
    rejected_invalid_pose = False
    for ms in range(700,1501,poll_ms):
        if ms > 700:
            feed_stationary(seq,ms,ms)
        if (ms-700)%period_ms==0:
            frame = (ms-700)//period_ms+1
            features = unknown_blue_features(frame,(ms-delay_ms)*1_000_000,delay_ms,
                FieldPose2D(FieldPoint(-215,500),math.radians(-93.4)))
            features = replace(features, safe_zones=(replace(
                features.safe_zones[0], physical_color=identity),))
            latest = replace(snapshot(frame,features.capture_timestamp_ns),field_features=features,
                result_timestamp_ns=features.result_timestamp_ns,timing=None)
        seq._latest_perception = latest
        decision = seq._step_transport_release(ms*1_000_000)
        expected = ('destination_identity_mismatch:blue' if identity is SafeZoneColor.UNKNOWN
                    else 'pose_outside_field')
        rejected_invalid_pose |= seq._safe_zone_calibration_last_failure == expected
        assert seq.safe_zone_calibration_pose is None
        assert seq._safe_zone_phase != 'align_d2_line'
        assert decision.linear_velocity_m_s <= 0
    assert rejected_invalid_pose
