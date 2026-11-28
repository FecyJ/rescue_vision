from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from noncontact_support import MotionPlant
from rescue_vision.app.breakup_planner import BreakupSceneContext
from rescue_vision.app.gripper_width_sequence import GraspPreparationSession, GraspSceneAction
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.app.near_field_grasp import GraspTargetTracker, NearFieldHandoffPrior
from rescue_vision.geometry.types import FieldPoint, GroundPoint, RawPixel
from rescue_vision.tracking import TrackingConfig
from test_gripper_width_sequence import motion_sample, snapshot_at
from test_half_clamp_before_transport import pending_close
from test_half_clamped_cargo import flow_with_half, half_observation
from test_match_d2_retry import delivery_sequence
from test_near_cargo_recovery import cargo_observation
from test_near_field_grasp import projector, selector, target
from test_near_gripper_control import B, G, K, O

POLYGON = (RawPixel(100, 100), RawPixel(600, 100), RawPixel(400, 600))


@pytest.mark.parametrize("profile", ["runtime.match.yaml", "runtime.jetson.match.yaml"])
def test_finals_yaml_uses_the_same_strategy_as_cli(tmp_path, profile):
    raw = yaml.safe_load((Path("configs") / profile).read_text(encoding="utf-8"))
    features = raw["pre_match_features"]
    assert isinstance(features.pop("finals_single_pickup_enabled"), bool)
    config_path = tmp_path / profile
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    baseline = load_runtime_config(config_path)
    assert not baseline.match.finals_single_pickup

    features["finals_single_pickup_enabled"] = False
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_runtime_config(config_path) == baseline

    features["finals_single_pickup_enabled"] = True
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_runtime_config(config_path) == baseline.for_finals_single_pickup()

    features["finals_single_pickup_enabled"] = "false"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=r"pre_match_features[.]finals_single_pickup_enabled"):
        load_runtime_config(config_path)


@pytest.fixture
def non_finals_config(tmp_path):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    raw["pre_match_features"]["finals_single_pickup_enabled"] = False
    config_path = tmp_path / "match.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_runtime_config(config_path)


def test_single_pickup_assembly():
    config = load_runtime_config("configs/runtime.match.yaml")
    assert config.match.finals_single_pickup and not config.near_field_grasp.collect_black_core
    seq = config.build_match_sequence()
    assert seq.config.safe_zone_d2_retry.enabled
    assert seq.near_field_policy.allowed_classes == {G}
    seq._transport_count = 1
    assert seq.near_field_policy.allowed_classes == {O, G}
    assert seq.near_field_policy.max_targets == 1 and seq.near_field_policy.longitudinal_obstacle_extent
    assert not seq._near_field_pickup.entry_confirmation_enabled
    seq._transport_target_classes = (G,)
    assert not seq._can_greedy_pickup()


@pytest.mark.parametrize("color,half,overlap,expected", [
    (B, True, .3, MatchState.NEAR_CARGO_ADJUST), (B, False, .9, MatchState.MISGRASP_OPEN),
    (B, True, 0., None), (B, False, .01, None),
    (G, True, 1., None), (O, True, 1., None), (K, True, 1., None),
])
def test_yellow_transport_only_reacts_to_blue_inside_current_jaws(color, half, overlap, expected):
    flow = flow_with_half()
    flow.config = replace(flow.config, finals_single_pickup=True)
    flow._transport_target_classes = (O,)
    obs = half_observation(600, (G,), color, capture_ms=300)
    candidate = replace(obs.targets[-1], half_clamped=half, gripper_overlap_fraction=overlap,
                        closed_overlap_fraction=.8)
    obs = replace(obs, gripper_polygon=POLYGON, targets=(obs.targets[0], candidate))
    flow.observe_grasp_motion(motion_sample(600_000_000))
    decision = flow.step(600_000_000, perception=None, near_observation=obs,
                         heading_rad=0., cumulative_distance_m=0.)
    if expected is None:
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.NEAR_CARGO_ADJUST}
        assert flow.carried_target_classes == (O,)
    else:
        assert decision.state is expected
        if half:
            assert flow._near_adjust_distance_m < 0


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("load,visible,geometry,empty", [
    (G, (), True, True), (G, (G,), True, False), (G, (), False, False),
    (O, (), True, False), (O, (G,), True, False),
])
def test_only_empty_green_at_d2_returns_to_search(dt, delay, period, load, visible, geometry, empty):
    seq = delivery_sequence()
    seq.config = replace(seq.config, finals_single_pickup=True)
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = "stopping_before_d2_opening"
    seq._transport_target_classes = (load,)
    def scene(frame, stamp, ready):
        return replace(cargo_observation(frame, stamp, ready, visible), safe_zone_border_visible=True,
                       closure_polygon=POLYGON if geometry else ())
    plant = MotionPlant(seq, dt=dt, latency_s=delay, frame_interval_s=period, near_perception=scene)
    decision = plant.until(lambda d: d.gripper_posture is GripperPosture.OPEN, seconds=1.6)
    assert seq._transport_count == 0
    if empty:
        assert decision.state is MatchState.SEARCH_CLUSTER and decision.angular_velocity_rad_s != 0
        assert decision.reason.startswith("d2_empty_green_start_search")
        assert seq._needs_first_green and not seq.carried_target_classes
    else:
        assert decision.reason == "safe_zone_d2_reached_start_opening"
        assert seq.carried_target_classes == (load,)
        if load is O:
            assert plant.latest_near is None


@pytest.mark.parametrize("kind", [G, O])
def test_closed_plan_hands_off_to_d1_with_other_color_in_frame(kind):
    seq = pending_close(kind)
    seq.config = replace(seq.config, finals_single_pickup=True)
    seq._near_field_grasp_config = replace(seq._near_field_grasp_config, max_targets=1, collect_black_core=False)
    evidence = half_observation(500, (G, K), O)
    for ms in range(450, 501, 10):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
    decision = seq.step(500_000_000, perception=None, near_observation=evidence,
                        heading_rad=0., cumulative_distance_m=0.)
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert seq._safe_zone_phase == "align_d1_line"
    assert seq.carried_target_classes == (kind,)


def test_d2_blue_has_priority_over_empty_green_and_black_alone_does_not_retry():
    seq = delivery_sequence()
    seq.config = replace(seq.config, finals_single_pickup=True)
    seq._d2_arrival_ns = seq._safe_zone_stop_since_ns = 1_000_000_000
    seq._latest_near_observation = replace(cargo_observation(7, 1_100_000_000, 1_400_000_000, (B,)),
                                           closure_polygon=POLYGON, safe_zone_border_visible=True)
    decision = seq._check_finals_cargo_at_d2(1_400_000_000)
    assert decision.state is MatchState.MISGRASP_OPEN and "blue_danger" in decision.reason
    seq._safe_zone_stop_since_ns = 1_000_000_000
    for classes, expected in [((K,), "clear"), ((G,), "objects_in_gripper"),
                              ((O,), "objects_in_gripper"), ((G, B), "objects_in_gripper"),
                              ((O, B), "objects_in_gripper"), ((B,), "clear"), ((K, B), "clear")]:
        seq._latest_near_observation = replace(seq._latest_near_observation,
                                               d2_in_gripper_below_fence_classes=classes)
        status, _ = seq._observe_safe_zone_d2_delivery(1_400_000_000, 1_000_000_000, GripperPosture.CLOSED)
        assert status == expected

@pytest.mark.parametrize("delivered", [0, 1])
@pytest.mark.parametrize("kind", [G, O, K, B])
def test_finals_sweep_distinguishes_side_neighbors_from_longitudinal_blockers(delivered, kind):
    config = load_runtime_config("configs/runtime.match.yaml").for_finals_single_pickup()
    seq = config.build_match_sequence()
    seq._transport_count = delivered
    policy = seq.near_field_policy
    planner = selector()
    planner.target_geometry = config.perception.target_ground_geometry
    member = target(1, x=300)
    plan = planner.select((member,), policy=policy).plan
    assert plan is not None
    front = max(p.x for p in plan.regions[0])
    left = max(p.y for p in plan.regions[0])
    for x, y, blocked in [(300, left + 15, kind is B), (260, 0, True),
                          (340, 0, True), (front + 10, 0, True), (front + 100, 0, False)]:
        neighbor = target(2, x=x, y=y, cls=kind)
        scene = (member, neighbor)
        choice = planner.select(scene, locked_ids=(1,), policy=policy, align=False)
        assert (choice.plan is None) == blocked
        assert (planner.recheck(plan, scene, progress_mm=0, policy=policy) is not None) == blocked


@pytest.mark.parametrize("finals,blocked,objective,action", [
    (True, True, FieldPoint(350, 0), GraspSceneAction.RECOVERY),
    (False, True, FieldPoint(350, 0), GraspSceneAction.MOTION),
    (True, True, FieldPoint(900, 0), GraspSceneAction.MOTION),
    (True, False, FieldPoint(350, 0), GraspSceneAction.GRASP),
])
def test_center_breakup_beats_edge_turn_but_yields_to_straight_pickup(
    non_finals_config, finals, blocked, objective, action,
):
    config = non_finals_config
    if finals:
        config = config.for_finals_single_pickup()
    planner = selector(confirmation_frames=1, max_targets=1)
    session = GraspPreparationSession(
        GraspTargetTracker(TrackingConfig(1, 80, .1, 500, 1, .1).build_tracker(),
                           projector(), planner.config), planner,
    )
    seq = config.build_match_sequence()
    center = target(1, x=350)
    side = target(2, x=305, y=165)
    # The front pair overlaps one single-grasp stroke, while the side target
    # has a fully feasible plan that still needs an alignment turn.
    neighbors = (target(3, x=300),) if blocked else ()
    scene = snapshot_at(1, 100_000_000, (center, side, *neighbors))
    context = BreakupSceneContext(config.match, FieldPoint(0, 0), 0., config.world.static_map,
                                 (-1500, 1500, -1500, 1500), 110.15,
                                 objective_field=objective)
    prior = NearFieldHandoffPrior(G, GroundPoint(350, 0), 1)
    result = session.update(scene, locked_ids=None, policy=seq.near_field_policy,
                            recovery_context=context, handoff_prior=prior)
    assert result.action is action, result
    assert result.ready
    if action is GraspSceneAction.RECOVERY:
        assert result.recovery_plan.aim.y == pytest.approx(0.)
        assert result.checked_member_ids is None
        assert any(reason.startswith("prefer_local_breakup:") for reason in result.selection.rejections)
    else:
        assert result.selection.plan.members[0].observation.ground_point.y == (165 if blocked else 0)

def test_finals_uses_straight_green_before_side_yellow(non_finals_config):
    planner = selector(max_targets=1)
    green = target(1, x=290)
    yellow = target(2, x=310, y=180, cls=O)
    for config, member_id in [(non_finals_config, 2), (non_finals_config.for_finals_single_pickup(), 1)]:
        flow = config.build_match_sequence()
        flow._transport_count = 1
        assert planner.select((green, yellow), policy=flow.near_field_policy).plan.member_ids == (member_id,)
