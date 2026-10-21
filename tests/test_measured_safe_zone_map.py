"""Measured entrance geometry must drive area, candidate and path decisions."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.breakup_planner import safe_zone_intersection
from rescue_vision.app.match import MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass
from rescue_vision.world import PhysicalRegionKind, RegionKind, TeamColor
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot
from test_match_approach_continuity import approach_sequence

PROFILES = ('match', 'match_nb', 'strategy', 'example')


@pytest.mark.parametrize('profile', PROFILES)
@pytest.mark.parametrize('team,sign', [(TeamColor.RED, 1), (TeamColor.BLUE, -1)])
def test_runtime_regions_share_measured_entrance_and_width(profile, team, sign):
    config = load_runtime_config(f'configs/runtime.{profile}.yaml')
    static_map = config.world.static_map
    landmarks = static_map.safe_zone_landmarks_for(team)
    front = landmarks.ground_anchor_field.y
    polygon = static_map.safe_zone_polygon_field(team)
    assert min(sign*p.y for p in polygon) == sign*front
    assert min(p.x for p in polygon) == -330
    assert max(p.x for p in polygon) == 330
    assert max(sign*p.y for p in polygon) == 1500
    assert static_map.safe_zone_dimensions_mm(team) == pytest.approx((660, 1500-abs(front)))
    assert not any('material' in r.kind.value or 'injured' in r.kind.value
                   for r in static_map.configured_regions)
    # The old 1200/300 rectangle missed both this front strip and side strip.
    inside = FieldPoint(sign*320, front+sign*20)
    outside = FieldPoint(sign*320, front-sign*1)
    assert safe_zone_intersection(static_map, inside, inside, 0)
    assert safe_zone_intersection(static_map, outside, outside, 0) is False
    assert safe_zone_intersection(static_map, outside, inside, 0)
    own_regions = replace(config.world, team_color=team).mission_regions()
    material = next(r for r in own_regions if r.kind is RegionKind.OWN_MATERIAL)
    injured = next(r for r in own_regions if r.kind is RegionKind.OWN_INJURED)
    assert all(sign*p.x <= 0 for p in material.polygon_field)
    assert all(sign*p.x >= 0 for p in injured.polygon_field)


def test_changing_landmarks_rebuilds_regions_without_stale_derived_polygons():
    config = load_runtime_config('configs/runtime.match.yaml')
    original = config.world.static_map
    red = original.safe_zone_landmarks_for(TeamColor.RED)
    moved = replace(red, ground_anchor_field=FieldPoint(20, 1100),
                    near_field_corner_a=FieldPoint(-350, 1100),
                    near_field_corner_b=FieldPoint(390, 1100))
    updated = replace(original, safe_zone_landmarks=(moved, original.safe_zone_landmarks_for(TeamColor.BLUE)))
    polygon = updated.safe_zone_polygon_field(TeamColor.RED)
    assert {p.x for p in polygon} == {-350, 390}
    assert {p.y for p in polygon} == {1100, 1500}
    material = next(r for r in updated.regions if r.kind is PhysicalRegionKind.RED_MATERIAL)
    assert max(p.x for p in material.polygon_field) == 20
    assert updated.safe_zone_polygon_field(TeamColor.BLUE) == original.safe_zone_polygon_field(TeamColor.BLUE)


def test_rotated_entrance_uses_outward_side_and_field_boundary():
    static_map = load_runtime_config('configs/runtime.match.yaml').world.static_map
    red = static_map.safe_zone_landmarks_for(TeamColor.RED)
    turned = replace(red, ground_anchor_field=FieldPoint(1120, 0),
                     near_field_corner_a=FieldPoint(1120, -330),
                     near_field_corner_b=FieldPoint(1120, 330))
    static_map = replace(static_map, safe_zone_landmarks=(turned,))
    assert {p.x for p in static_map.safe_zone_polygon_field(TeamColor.RED)} == {1120, 1500}
    material = next(r for r in static_map.regions if r.kind is PhysicalRegionKind.RED_MATERIAL)
    assert {p.y for p in material.polygon_field} == {0, 330}


def test_duplicate_polygon_is_rejected_instead_of_overriding_measurement(tmp_path):
    raw = yaml.safe_load(Path('configs/runtime.match.yaml').read_text())
    raw['world']['static_map']['regions'].append({
        'region_id': 'red-material', 'kind': 'red_material',
        'polygon_field_mm': [[-300, 1200], [0, 1200], [0, 1500], [-300, 1500]],
    })
    path = tmp_path/'runtime.yaml'
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="remove duplicate polygons:.*red-material"):
        load_runtime_config(path)


def test_landmark_only_localization_does_not_invent_rear_boundary():
    static_map = load_runtime_config('configs/runtime.match.yaml').world.static_map
    static_map = replace(static_map, configured_regions=())
    assert static_map.safe_zone_landmarks_for(TeamColor.RED).usable
    assert static_map.safe_zone_polygon_field(TeamColor.RED) is None


@pytest.mark.parametrize('team,sign', [(TeamColor.RED, 1), (TeamColor.BLUE, -1)])
def test_measured_strip_excludes_cargo_and_preserves_danger_without_zone_bbox(team, sign):
    seq = approach_sequence()
    seq._team_color = team
    seq.config = replace(seq.config, safe_zone_opponent_target_exclusion_enabled=False)
    front = seq._breakup_static_map.safe_zone_landmarks_for(team).ground_anchor_field.y
    point = GroundPoint(sign*320, front+sign*20)
    items = tuple(observation(1, 0, point, target_class=cls, box_x=10+20*i)
                  for i, cls in enumerate(TargetClass))
    raw = snapshot(1, 0, *items)
    expected = frozenset(i for i, item in enumerate(items) if item.target_class is not TargetClass.BLUE_DANGER)
    assert seq.grasp_excluded_observation_indices(raw) == expected
    assert raw.observations == items


@pytest.mark.parametrize('poll_ms,period_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
@pytest.mark.parametrize('team,sign', [(TeamColor.RED, 1), (TeamColor.BLUE, -1)])
def test_delayed_measured_strip_target_reselects_in_bounded_time(poll_ms, period_ms, delay_ms, team, sign):
    seq = approach_sequence()
    seq._team_color = team
    seq._perception_interval_ns = period_ms*1_000_000
    front = seq._breakup_static_map.safe_zone_landmarks_for(team).ground_anchor_field.y
    seq._tracker._tracks[1] = replace(seq._selected_target(), ground_point=GroundPoint(sign*320, front+sign*20))
    seq._green_target_field_point = FieldPoint(sign*320, front+sign*20)
    for ms in range(0, delay_ms+poll_ms+1, poll_ms):
        now = ms*1_000_000
        seq.observe_grasp_motion(motion_sample(now))
        seq._record_pose_history(now, 0, 0)
        if ms < delay_ms:
            continue
        raw = snapshot(2, 0, observation(2, 0, GroundPoint(sign*320, front+sign*20)))
        raw = replace(raw, result_timestamp_ns=now, timing=None)
        seq._latest_perception = raw
        decision = seq._step_formal_green_approach(now, 0)
        assert decision.state is MatchState.SEARCH_CLUSTER
        assert decision.reason == 'approach_target_in_safe_zone_reselect'
        assert seq.selected_track_id is None
        break
    else:
        pytest.fail('zone target did not exit approach within the first delayed result')
