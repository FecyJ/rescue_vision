from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_field_grasp import NearFieldGraspConfig
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.motion import GripperKinematics
from test_gripper_width_sequence import motion_sample, prep, sequence
from test_half_clamped_cargo import flow_with_half, half_observation
from test_match import observation, snapshot
from test_near_field_grasp import BLUE, GREEN, selector, target
from test_near_gripper_control import O, near


PROFILES = ("match", "match_nb", "cc", "strategy", "example")


@pytest.mark.parametrize("profile", PROFILES)
def test_profiles_expose_independent_blue_sweep_thresholds(profile):
    config = load_runtime_config(f"configs/runtime.{profile}.yaml")
    assert config.near_field_grasp.opening_blue_sweep_threshold_mm == 28.3
    assert config.match.half_clamp_blue_sweep_threshold_mm == 38.3
    if not config.match.enabled:
        return  # The example profile deliberately disables hardware/match assembly.
    flow = config.build_match_sequence()
    assert flow._near_field_pickup.opening_blue_sweep_threshold_mm == 28.3
    assert flow.config.half_clamp_blue_sweep_threshold_mm == 38.3


@pytest.mark.parametrize("thresholds", [None, (0.0, 0.0), (7.0, 11.0)])
def test_yaml_thresholds_load_and_reach_match_assembly(tmp_path, thresholds):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    keys = (("near_field_grasp", "opening_blue_sweep_threshold_mm"),
            ("match", "half_clamp_blue_sweep_threshold_mm"))
    for index, (section, key) in enumerate(keys):
        if thresholds is None:
            raw[section].pop(key)
        else:
            raw[section][key] = thresholds[index]
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    flow = load_runtime_config(path).build_match_sequence()
    expected = thresholds or (28.3, 38.3)
    assert flow._near_field_pickup.opening_blue_sweep_threshold_mm == expected[0]
    assert flow.config.half_clamp_blue_sweep_threshold_mm == expected[1]


@pytest.mark.parametrize("section,key", [
    ("near_field_grasp", "opening_blue_sweep_threshold_mm"),
    ("match", "half_clamp_blue_sweep_threshold_mm"),
])
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "10", None])
def test_yaml_thresholds_reject_invalid_distances(tmp_path, section, key, value):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw[section][key] = value
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=key):
        load_runtime_config(path)


@pytest.mark.parametrize("blue_size_mm", [4.0, 400.0])
def test_opening_threshold_boundary_and_auto_retreat_ignore_blue_size_and_margin(blue_size_mm):
    pickup = sequence(opening_retreat_distance_m=None, opening_retreat_clearance_mm=100)
    pickup.target_geometry = replace(pickup.target_geometry,
        blue_danger=replace(pickup.target_geometry.blue_danger,
                            length_mm=blue_size_mm, width_mm=blue_size_mm))
    plan = selector().select((target(),)).plan
    assert plan is not None
    blue = target(2, x=190, y=70, cls=BLUE)
    prepared = replace(prep(plan), targets=plan.members + (blue,))
    left, right = pickup.grasp_angles_for_plan(plan)
    jaws = GripperKinematics()
    gap = jaws.opening_sweep_distance_mm(blue.observation.ground_point,
        left_relative_angle_deg=90-left, right_relative_angle_deg=right-90)
    assert gap > 0
    pickup.opening_blue_sweep_threshold_mm = gap - 0.01
    assert 2 not in pickup.opening_sweep_target_ids(prepared)
    pickup.opening_blue_sweep_threshold_mm = gap
    assert 2 in pickup.opening_sweep_target_ids(prepared)
    distance = pickup.opening_retreat_required_distance_m(prepared)
    assert 0 < distance < .005  # No blue body radius or 100 mm generic margin added.
    moved = replace(blue, observation=replace(blue.observation,
        ground_point=GroundPoint(190+distance*1000, 70)))
    shifted = replace(prepared, targets=plan.members + (moved,))
    assert 2 not in pickup.opening_sweep_target_ids(shifted)


def test_other_classes_keep_physical_radius_for_opening_sweep():
    pickup = sequence(opening_blue_sweep_threshold_mm=0)
    green = target(2, x=190, y=70, cls=GREEN)
    assert pickup._opening_sweep_threshold_mm(green) == pytest.approx(40 / 2**.5)
    assert NearFieldGraspConfig(opening_blue_sweep_threshold_mm=0).opening_blue_sweep_threshold_mm == 0


@pytest.mark.parametrize("threshold,blocked", [(0, False), (10, False), (20, True)])
@pytest.mark.parametrize("blue_size_mm", [4.0, 400.0])
def test_half_stroke_uses_direct_distance_without_blue_radius_or_safety_margin(threshold, blocked, blue_size_mm):
    flow = flow_with_half()
    flow.config = replace(flow.config, half_clamp_blue_sweep_threshold_mm=threshold,
                          safety_margin_mm=100)
    pickup = flow._near_field_pickup
    pickup.closed_angles = (80, 100)
    pickup.target_geometry = replace(pickup.target_geometry,
        blue_danger=replace(pickup.target_geometry.blue_danger,
                            length_mm=blue_size_mm, width_mm=blue_size_mm))
    flow._latest_heading_rad = 0
    flow._record_pose_history(200_000_000, 0, 0)
    flow._latest_perception = snapshot(1, 200_000_000,
        observation(1, 200_000_000, GroundPoint(207.1, -51), target_class=BLUE))
    assert flow._open_gripper_stroke_path_clear(200_000_000, 0, 30, (63,117)) is not blocked
    if blocked:
        assert f"threshold_mm={threshold}" in flow._near_adjust_path_blocker


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5,300,250), (10,600,400)])
@pytest.mark.parametrize("threshold,blocked", [(10,False), (20,True)])
def test_delayed_orange_half_clamp_advances_or_rejects_at_configured_threshold(
    poll_ms, delay_ms, period_ms, threshold, blocked,
):
    flow = flow_with_half()
    flow._transport_target_classes = (O,)
    flow._near_field_pickup.closed_angles = (80,100)
    flow._near_adjust_half_open_angles_deg = (63,117)
    flow.config = replace(flow.config, half_clamp_blue_sweep_threshold_mm=threshold)
    latest = scene = None
    speed = distance = 0.0
    started = closed = None
    moved = False
    for ms in range(0, 5000, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000,
                count=10000+round(distance*10000)))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            capture = ms-delay_ms
            latest = (near(ms, (O,), capture_ms=capture)
                      if closed is not None and capture >= closed+50 else
                      half_observation(ms, (), O, capture_ms=capture))
            # Peripheral appearances flicker without erasing the orange core.
            if capture // period_ms % 2:
                latest = replace(latest, targets=latest.targets + near(ms, (GREEN,),
                    inside=False, enclosed=False, capture_ms=capture).targets)
            blue = observation(ms, capture*1_000_000, GroundPoint(207.1,-51), target_class=BLUE)
            scene = replace(snapshot(ms, capture*1_000_000, blue), result_timestamp_ns=ms*1_000_000, timing=None)
        decision = flow.step(ms*1_000_000, perception=scene, near_observation=latest,
            heading_rad=0, cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        speed = decision.linear_velocity_m_s
        if flow.state is MatchState.NEAR_CARGO_ADJUST:
            started = started or ms
            moved |= speed > 0
            if flow._near_adjust_phase == "close":
                closed = closed or ms
        elif started is not None:
            if blocked:
                assert flow.state is MatchState.MISGRASP_OPEN
                assert "path_blocked:blue_arm_sweep" in decision.reason
                assert not moved
            else:
                assert flow.state is MatchState.TRANSPORT_ALIGN_RED_ZONE, decision.reason
                assert decision.gripper_posture is GripperPosture.CLOSED
                assert flow._transport_target_classes == (O,)
                assert moved
            assert ms-started < 4000
            break
    else:
        pytest.fail("half-clamp did not advance within 5 seconds")


def test_strategy_custom_assembly_passes_opening_threshold():
    from rescue_vision.app.match_strategy import MatchSequence

    config = load_runtime_config("configs/runtime.strategy.yaml")
    config = replace(config, near_field_grasp=replace(config.near_field_grasp,
        opening_blue_sweep_threshold_mm=7))
    assert MatchSequence.from_app_config(config)._strategy_saved_near_field_pickup.opening_blue_sweep_threshold_mm == 7


def test_zero_opening_threshold_still_blocks_blue_center_in_sweep():
    pickup = sequence(opening_blue_sweep_threshold_mm=0)
    plan = selector().select((target(),)).plan
    prepared = replace(prep(plan), targets=plan.members + (target(2, x=52.5, y=75, cls=BLUE),))
    assert 2 in pickup.opening_sweep_target_ids(prepared)


@pytest.mark.parametrize("point", [GroundPoint(207.1,-51), GroundPoint(52.5,-75)])
def test_half_sweep_blocks_exact_threshold_including_zero(point):
    from rescue_vision.app.near_field_grasp import polygon_distance

    flow = flow_with_half()
    flow._near_field_pickup.closed_angles = (80,100)
    flow._latest_heading_rad = 0
    flow._record_pose_history(200_000_000, 0, 0)
    flow._latest_perception = snapshot(1, 200_000_000,
        observation(1, 200_000_000, point, target_class=BLUE))
    jaws = GripperKinematics()
    tip = jaws.right_tip_position(17)
    pivot = GroundPoint(52.5,-75)
    region = (pivot,tip,GroundPoint(tip.x+30,tip.y),GroundPoint(pivot.x+30,pivot.y))
    gap = polygon_distance((point,), region)
    flow.config = replace(flow.config, half_clamp_blue_sweep_threshold_mm=gap)
    assert flow._open_gripper_stroke_path_clear(200_000_000, 0, 30, (63,117)) is False
    if gap > 0:
        flow.config = replace(flow.config, half_clamp_blue_sweep_threshold_mm=gap-.01)
        assert flow._open_gripper_stroke_path_clear(200_000_000, 0, 30, (63,117)) is True
