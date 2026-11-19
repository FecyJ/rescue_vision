"""Opponent-zone candidate gate; physical zone and obstacle facts remain intact."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.match import MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.perception import FieldFeatureQuality, SafeZoneColor, TargetClass
from rescue_vision.perception.types import UndistortedBoundingBox
from rescue_vision.world import TeamColor
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot
from test_match_approach_continuity import approach_sequence
from test_match_breakup_latency import safe_zone_features


SWITCH = "safe_zone_opponent_target_exclusion_enabled"
PROFILES = ("match", "match_nb", "strategy", "example")


@pytest.mark.parametrize("profile", PROFILES)
def test_runtime_profiles_keep_opponent_candidate_exclusion_enabled(profile):
    assert getattr(load_runtime_config(f"configs/runtime.{profile}.yaml").match, SWITCH) is True


@pytest.mark.parametrize("enabled", [None, False, True])
def test_yaml_switch_defaults_to_enabled_and_reaches_sequence(tmp_path, enabled):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    if enabled is None:
        raw["match"].pop(SWITCH)
    else:
        raw["match"][SWITCH] = enabled
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path)
    expected = True if enabled is None else enabled
    assert getattr(config.match, SWITCH) is expected
    assert getattr(config.build_match_sequence().config, SWITCH) is expected


@pytest.mark.parametrize("invalid", ["false", 0, 1, None])
def test_yaml_switch_requires_boolean_and_reports_value(tmp_path, invalid):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"][SWITCH] = invalid
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"{SWITCH}.*got {invalid!r}"):
        load_runtime_config(path)


def zone_snapshot(frame, capture_ns, color, *members):
    features = safe_zone_features(frame, capture_ns, UndistortedBoundingBox(0, 0, 100, 100))
    quality = frozenset({FieldFeatureQuality.IDENTITY_UNRESOLVED}) if color is SafeZoneColor.UNKNOWN else frozenset()
    features = replace(features, safe_zones=(replace(features.safe_zones[0], physical_color=color, quality=quality),))
    return replace(snapshot(frame, capture_ns, *members), field_features=features)


@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize("color", list(SafeZoneColor))
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("fence_visible", [False, True])
def test_bbox_gate_requires_near_side_fence_for_both_teams(team, color, enabled, fence_visible):
    seq = approach_sequence()
    seq._team_color = team
    seq.config = replace(seq.config, safe_zone_opponent_target_exclusion_enabled=enabled)
    member = replace(
        observation(1, 0, GroundPoint(900, 0)),
        near_side_purple_fence_checked=True,
        near_side_purple_fence_visible=fence_visible,
    )
    raw = zone_snapshot(1, 0, color, member)
    seq._latest_perception = raw
    excluded = fence_visible
    assert seq._target_overlaps_safe_zone_bbox(member, for_candidate=True) is excluded
    assert seq._graspable_target_is_usable(seq._selected_target()) is not excluded
    assert seq.grasp_excluded_observation_indices(raw) == (frozenset({0}) if excluded else frozenset())
    assert seq._has_searchable_collectible_information() is not excluded
    # Delivery background consumes physical facts independently of candidate policy.
    assert seq._target_overlaps_safe_zone_bbox(member, for_candidate=False)
    assert raw.observations == (member,)


@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize("zone_team", [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("fence_visible", [False, True])
def test_field_gate_uses_near_side_fence_evidence_when_zone_box_is_near(
    team, zone_team, enabled, fence_visible,
):
    seq = approach_sequence()
    seq._team_color = team
    seq.config = replace(seq.config, safe_zone_opponent_target_exclusion_enabled=enabled)
    point = GroundPoint(100, 1300 if zone_team is TeamColor.RED else -1300)
    member = replace(
        observation(1, 0, point),
        near_side_purple_fence_checked=True,
        near_side_purple_fence_visible=fence_visible,
    )
    raw = zone_snapshot(1, 0, SafeZoneColor.RED if zone_team is TeamColor.RED else SafeZoneColor.BLUE, member)
    seq._latest_perception = raw
    seq._tracker._tracks[1] = replace(seq._selected_target(), ground_point=point)
    map_excluded = fence_visible and (enabled or zone_team is team)
    assert seq._ground_in_safe_zone(
        point, 0, for_candidate=True, candidate_target=member,
    ) is map_excluded
    # The neighboring detector box independently excludes a candidate when its
    # near-side purple band is visible, for either team and either zone color.
    assert seq._graspable_target_is_usable(seq._selected_target()) is not fence_visible
    assert seq.grasp_excluded_observation_indices(raw) == (
        frozenset({0}) if fence_visible else frozenset()
    )
    assert seq._ground_in_safe_zone(point, 0, for_candidate=False)


@pytest.mark.parametrize("enabled", [True, False])
def test_danger_in_opponent_bbox_remains_in_planning_input(enabled):
    seq = approach_sequence()
    seq.config = replace(seq.config, safe_zone_opponent_target_exclusion_enabled=enabled)
    danger = observation(1, 0, GroundPoint(300, 0), target_class=TargetClass.BLUE_DANGER)
    raw = zone_snapshot(1, 0, SafeZoneColor.BLUE, danger)
    assert seq.grasp_excluded_observation_indices(raw) == frozenset()
    assert raw.observations == (danger,)


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize("target_class", [TargetClass.GREEN_SUPPLY, TargetClass.ORANGE_INJURED])
def test_delayed_opponent_bbox_keeps_approaching_with_fast_polling(
    poll_ms, frame_ms, delay_ms, enabled, team, target_class,
):
    seq = approach_sequence()
    seq._started = True
    seq.config = replace(seq.config, safe_zone_opponent_target_exclusion_enabled=enabled)
    seq._team_color = team
    opponent = SafeZoneColor.BLUE if team is TeamColor.RED else SafeZoneColor.RED
    initial = observation(1, 0, GroundPoint(900, 0), target_class=target_class)
    seq._tracker._tracks[1] = replace(seq._selected_target(), target_class=target_class,
                                    class_probabilities=initial.class_probabilities)
    seq.grasp_task.entry_class = target_class
    task = seq.grasp_task
    latest = None
    moving = False
    for ms in range(delay_ms, delay_ms + 2 * frame_ms + poll_ms, poll_ms):
        now = ms * 1_000_000
        seq.observe_grasp_motion(motion_sample(now))
        if (ms - delay_ms) % frame_ms == 0:
            capture = (ms - delay_ms) * 1_000_000
            frame = (ms - delay_ms) // frame_ms + 2
            members = [replace(
                observation(frame, capture, GroundPoint(900, 0), target_class=target_class),
                near_side_purple_fence_checked=True,
                near_side_purple_fence_visible=False,
            )]
            if frame % 2:
                members.append(observation(frame, capture, GroundPoint(1100, 250), box_x=50))
            latest = replace(zone_snapshot(frame, capture, opponent, *members),
                             result_timestamp_ns=now, timing=None)
        decision = seq.step(now, perception=latest, heading_rad=0, cumulative_distance_m=0,
                            left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
        assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN, decision.reason
        assert seq.grasp_task is task
        assert seq.selected_track_id == 1
        moving |= decision.linear_velocity_m_s > 0
    assert moving


def test_disabling_candidate_gate_keeps_actual_safe_zone_path_rejection():
    seq = approach_sequence()
    seq.config = replace(seq.config, safe_zone_opponent_target_exclusion_enabled=False)
    # The first approach stops outside the zone. The full stroke would enter it.
    point = GroundPoint(100, -1300)
    assert not seq._ground_in_safe_zone(point, 0, for_candidate=True)
    assert not seq._candidate_path_blocked(point, breakup=False)
    assert seq._candidate_path_blocked(point, breakup=False, direct_grasp=True)


def test_without_nearby_zone_box_map_candidate_exclusion_still_applies():
    seq = approach_sequence()
    point = GroundPoint(100, 1300)
    member = observation(1, 0, point)
    seq._latest_perception = snapshot(1, 0, member)
    assert not member.near_side_purple_fence_checked
    assert seq._ground_in_safe_zone(point, 0, for_candidate=True, candidate_target=member)
    assert seq.grasp_excluded_observation_indices(seq._latest_perception) == frozenset({0})


def test_new_frame_does_not_reuse_old_track_fence_pixels():
    seq = approach_sequence()
    old = replace(observation(1, 0, GroundPoint(900, 0)),
                  near_side_purple_fence_checked=True, near_side_purple_fence_visible=True)
    seq._latest_perception = zone_snapshot(1, 0, SafeZoneColor.RED, old)
    target = seq._selected_target()
    assert seq._target_overlaps_safe_zone_bbox(target, for_candidate=True)
    seq._latest_perception = zone_snapshot(2, 400_000_000, SafeZoneColor.RED)
    assert not seq._target_overlaps_safe_zone_bbox(target, for_candidate=True)
    assert seq._near_side_purple_fence_evidence(target) == (False, False)
