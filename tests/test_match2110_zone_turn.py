"""21:10 t=262.3 s: cropped-zone direction cannot spin away from the destination."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D, normalize_angle
from rescue_vision.perception import SafeZoneColor, UndistortedBoundingBox
from rescue_vision.world import TeamColor
from test_match import field_to_ground, observation, safe_zone_snapshot
from test_match_calibration_bbox_search import search_sequence, cropped_pair


@pytest.mark.parametrize("team,heading,box", [
    (TeamColor.RED, -0.61, (30, 10, 100, 90)),
    (TeamColor.BLUE, 0.61, (0, 10, 70, 90)),
])
@pytest.mark.parametrize("dt,delay,period", [(0.005, 0.3, 0.25), (0.01, 0.6, 0.4)])
def test_clipped_zone_behind_wrong_side_turns_toward_destination_then_calibrates(team, heading, box, dt, delay, period):
    seq = search_sequence(team)
    direction = seq._safe_zone_forward_y_sign
    desired = direction * math.pi / 2

    def scene(frame, capture_ns, pose):
        snap = safe_zone_snapshot(frame, capture_ns,
            field_to_ground(pose, FieldPoint(0, direction * 1137)),
            field_to_ground(pose, FieldPoint(-direction * 330, direction * 1137)),
            field_to_ground(pose, FieldPoint(direction * 330, direction * 1137)))
        zone = replace(snap.field_features.safe_zones[0], physical_color=SafeZoneColor(team.value),
            box=UndistortedBoundingBox(*(box if abs(normalize_angle(desired-pose.heading_rad)) > .1
                                        else (10,10,70,90))))
        if frame % 2:
            zone = replace(zone, image_left_landmark=replace(zone.image_left_landmark,
                ground=None, undistorted=None, confidence=0))
        return replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)),
            observations=((observation(frame, capture_ns, GroundPoint(900,500)),) if frame%2 else ()))

    plant = MotionPlant(seq, heading=heading, dt=dt, latency_s=delay,
        frame_interval_s=period, perception=scene)
    plant.latest = scene(2, plant.time_ns-round(delay*1e9), FieldPose2D(seq.estimated_field_position, heading))
    first = plant.tick()
    assert first.angular_velocity_rad_s * direction > 0
    assert seq._noncontact_controller.target_heading_rad == pytest.approx(desired)
    deadline = seq._safe_zone_calibration_deadline_ns
    plant.until(lambda d: seq._safe_zone_phase == "align_d2_line", seconds=5)
    assert seq._safe_zone_calibration_pose is not None
    assert seq._safe_zone_calibration_deadline_ns == deadline
    assert abs(normalize_angle(plant.heading-desired)) < .1
    assert seq.carried_target_count == 1


@pytest.mark.parametrize("dt,delay,period", [(0.005, 0.3, 0.25), (0.01, 0.6, 0.4)])
def test_local_bbox_scan_finishes_measured_quarter_radian_without_new_image(dt, delay, period):
    seq = search_sequence()
    seq._safe_zone_phase = "scanning_safe_zone_keypoints"
    seq._safe_zone_bbox_turn_direction = -1.
    plant = MotionPlant(seq, heading=math.pi / 2, dt=dt, latency_s=delay, frame_interval_s=period)
    plant.latest = cropped_pair(1, plant.time_ns-round(delay*1e9), round(delay*1000), (30,10,100,90))
    old_frame = plant.latest
    plant.until(lambda d: seq._safe_zone_phase == "stopping_after_bbox_keypoints", seconds=3)
    assert plant.latest is old_frame
    assert abs(normalize_angle(plant.heading-math.pi/2)) < .4
    assert seq.state is MatchState.TRANSPORT_RELEASE
    assert seq.carried_target_count == 1
    assert all(d.linear_velocity_m_s == 0 for d in plant.records)
