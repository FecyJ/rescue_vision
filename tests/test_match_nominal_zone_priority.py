"""1915 regression: other-zone frames must not preempt the team heading."""
from __future__ import annotations

from dataclasses import replace

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import GripperPosture
from rescue_vision.localization import normalize_angle
from rescue_vision.perception import SafeZoneColor, TargetClass
from rescue_vision.perception.field_feature_types import FieldFeatureQuality
from rescue_vision.world import TeamColor
from test_match import safe_zone_snapshot_for_pose
from test_match_safe_zone_latency import setup_sequence


def carrying_sequence():
    seq = setup_sequence()
    seq.config = replace(seq.config, safe_zone_calibration_confirmation_frames=1)
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    seq._transport_count = 1
    seq._cargo_capture_floor_ns = 0
    return seq


def zone_scene(frame, capture, pose, color=None):
    snapshot = safe_zone_snapshot_for_pose(frame, capture, pose)
    zones = snapshot.field_features.safe_zones if color is not None else ()
    zones = tuple(replace(zone, physical_color=color) for zone in zones)
    return replace(snapshot, field_features=replace(snapshot.field_features, safe_zones=zones))


@pytest.mark.parametrize('dt,delay,period', [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize('team', [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize('visible', ['opponent', 'unknown', 'flicker'])
def test_other_zone_cannot_interrupt_nominal_turn(dt, delay, period, team, visible):
    seq = carrying_sequence()
    seq._team_color = team
    seq._safe_zone_forward_y_sign = -1 if team is TeamColor.BLUE else 1
    opponent = SafeZoneColor.BLUE if team is TeamColor.RED else SafeZoneColor.RED
    seq.observe_heading_gap(1_000_000_000)

    def perception(frame, capture, pose):
        color = (opponent if visible == 'opponent' else SafeZoneColor.UNKNOWN)
        if ((visible == 'flicker' and frame % 2)
                or abs(normalize_angle(pose.heading_rad - seq._safe_zone_forward_heading_rad())) < .25):
            color = None
        snap = zone_scene(frame, capture, pose, opponent if color is not None else None)
        # A visible box with no usable pose must never manufacture localization.
        zones = tuple(replace(zone,
            physical_color=color,
            quality=zone.quality | ({FieldFeatureQuality.IDENTITY_UNRESOLVED}
                                   if color is SafeZoneColor.UNKNOWN else set()),
            image_left_landmark=replace(zone.image_left_landmark, ground=None),
            image_right_landmark=replace(zone.image_right_landmark, ground=None))
            for zone in snap.field_features.safe_zones)
        return replace(snap, field_features=replace(snap.field_features, safe_zones=zones))

    plant = MotionPlant(seq, heading=0, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=perception)
    plant.until(lambda d: seq._safe_zone_phase == 'observing_nominal_safe_zone', seconds=10)
    assert abs(normalize_angle(plant.heading - seq._safe_zone_forward_heading_rad())) < .1
    assert any('safe_zone_nominal_heading' in d.reason for d in plant.records)
    assert not any('safe_zone_search_seen_stop' in d.reason for d in plant.records)
    assert seq._heading_offset_rad == 0
    assert seq.safe_zone_calibration_pose is None
    plant.until(lambda d: seq._safe_zone_phase == 'searching_any_safe_zone', seconds=3)
    assert plant.decision.angular_velocity_rad_s > 0
    assert all(d.linear_velocity_m_s == 0 for d in plant.records)
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
    assert seq.carried_target_count == 1

    # A bounded unsuccessful observation does not let the same region bypass
    # nominal alignment when recovery is entered again.
    seq._begin_safe_zone_acquisition(plant.time_ns)
    start = len(plant.records)
    plant.until(lambda d: seq._safe_zone_phase == 'observing_nominal_safe_zone', seconds=5)
    assert abs(normalize_angle(plant.heading - seq._safe_zone_forward_heading_rad())) < .1
    assert not any('safe_zone_search_seen_stop' in d.reason for d in plant.records[start:])


@pytest.mark.parametrize('dt,delay,period', [(.005, .3, .25), (.01, .6, .4)])
def test_own_zone_can_still_brake_nominal_turn_and_calibrate(dt, delay, period):
    seq = carrying_sequence()
    seq.observe_heading_gap(1_000_000_000)
    plant = MotionPlant(seq, heading=0, dt=dt, latency_s=delay,
        frame_interval_s=period,
        perception=lambda f,c,p: zone_scene(f,c,p,SafeZoneColor.RED))
    plant.until(lambda d: d.soft_brake, seconds=3)
    assert 'valid_zone_brake_before_calibration' in plant.decision.reason
    assert seq.safe_zone_calibration_pose is None
    assert abs(plant.angular) > .06
    plant.until(lambda d: seq._safe_zone_phase == 'align_d2_line', seconds=4)
    assert seq.safe_zone_calibration_pose is not None
    assert seq.carried_target_count == 1
