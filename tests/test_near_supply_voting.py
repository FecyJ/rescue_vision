from dataclasses import replace
from pathlib import Path

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState
from rescue_vision.app.match import MatchSequence, MatchState
from rescue_vision.app.near_gripper import SupplyConfirmationWindow
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_camera_detection import NearDetectionConfig
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample, sequence, start
from test_half_clamped_cargo import flow_with_half, half_observation
from test_misgrasp_retaining_recheck import verifying_flow
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


def test_formal_match_loads_the_shared_window():
    config = load_runtime_config(Path("configs/runtime.match.yaml"))
    config = replace(config, near_detection=replace(
        config.near_detection, supply_vote_required=2, supply_vote_window=4))
    flow = MatchSequence.from_app_config(config)
    assert flow._near_supply_confirmation.required == 2
    assert flow._near_supply_confirmation.frames.maxlen == 4


@pytest.mark.parametrize("required,window", [(0, 5), (6, 5), (True, 5), (3, 5.0)])
def test_vote_config_bounds(required, window):
    with pytest.raises(ValueError, match="supply_vote_required"):
        NearDetectionConfig(supply_vote_required=required, supply_vote_window=window)


def test_one_window_voting_preserves_whole_load_and_rejects_old_or_duplicate_frames():
    window = SupplyConfirmationWindow(3, 5)
    for at, classes in zip(range(500, 751, 50), [(G, K), (G,), (G, K), (K,), (G,), (G, K)]):
        observation = near(at, classes)
        window.observe(observation)
        window.observe(replace(observation))
    assert window.progress(observation, 750_000_000, floor_ns=0, max_age_ns=800_000_000) == (2, 5)
    assert window.progress(observation, 750_000_000, floor_ns=651_000_000, max_age_ns=800_000_000) == (1, 2)
    assert window.progress(observation, 900_000_000, floor_ns=0, max_age_ns=100_000_000) == (0, 0)


def step(flow, at, observation, speeds=(0., 0.)):
    flow.observe_grasp_motion(motion_sample(at * 1_000_000))
    return flow.step(at * 1_000_000, perception=None, near_observation=observation,
                     heading_rad=0., cumulative_distance_m=0.,
                     left_speed_feedback_m_s=speeds[0], right_speed_feedback_m_s=speeds[1])


@pytest.mark.parametrize("actual,first", [((G, K), True), ((G, G, G, G), False)])
@pytest.mark.parametrize("during_pickup", [False, True])
def test_green_and_black_overcount_awaits_vote_even_for_new_load(actual, first, during_pickup):
    flow = closed_transport()
    flow._near_supply_confirmation = SupplyConfirmationWindow(3, 5)
    flow._transport_count = 0 if first else 1
    flow._greedy_active = during_pickup and not first
    flow.config = replace(flow.config, suspend_near_cargo_recovery_en_route=False)
    flow._near_adjust_half_open_angles_deg = (63., 117.)
    if during_pickup:
        if first:
            flow._transport_target_classes = ()
        flow.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
        flow._near_field_pickup._near_capture_floor_ns = 500_000_000
    for at, reported in [(550, actual), (600, (G,)), (650, actual), (700, (G,))]:
        assert step(flow, at, near(at, reported)).state is not MatchState.MISGRASP_OPEN
    decision = step(flow, 750, near(750, actual))
    assert decision.state is MatchState.MISGRASP_OPEN
    assert "near_supply_votes=3/3" in decision.reason
    assert "near_supply_window_frames=5/5" in decision.reason


def test_green_half_retreat_waits_for_three_matching_votes():
    flow = flow_with_half(MatchState.TRANSPORT_ALIGN_RED_ZONE)
    flow._transport_count = 0
    flow._near_supply_confirmation = SupplyConfirmationWindow(3, 5)
    for at in (550, 600):
        assert step(flow, at, half_observation(at)).state is not MatchState.NEAR_CARGO_ADJUST
    assert step(flow, 650, near(650, (G,))).state is not MatchState.NEAR_CARGO_ADJUST
    assert step(flow, 700, half_observation(700)).state is MatchState.NEAR_CARGO_ADJUST
    assert flow._near_adjust_distance_m < 0


def test_empty_reselect_uses_same_vote_and_pausing_speed_discards_old_votes():
    flow = closed_transport()
    flow._greedy_active = False
    flow._near_supply_confirmation = SupplyConfirmationWindow(3, 5)
    for at in (550, 600):
        assert step(flow, at, near(at, ())).state is not MatchState.SEARCH_CLUSTER
    step(flow, 650, None, (1., 1.))
    step(flow, 660, None)
    for at, classes in [(700, ()), (750, (G,)), (800, ())]:
        assert step(flow, at, near(at, classes)).state is not MatchState.SEARCH_CLUSTER
    decision = step(flow, 850, near(850, ()))
    assert "near_closed_cargo_empty" in decision.reason


@pytest.mark.parametrize("current,actual,reason", [
    ((G,), (G, B), "near_cargo_blue_danger"),
    ((O,), (O, K), "near_cargo_injured_mixed_or_multiple"),
])
def test_blue_and_orange_violations_keep_single_frame_timing(current, actual, reason):
    flow = closed_transport()
    flow._near_supply_confirmation = SupplyConfirmationWindow(3, 5)
    flow._transport_target_classes = current
    decision = step(flow, 550, near(550, actual))
    assert decision.state is MatchState.MISGRASP_OPEN
    assert reason in decision.reason


@pytest.mark.parametrize("kind", [G, K])
def test_single_planned_supply_still_closes_and_brakes_on_first_frame(kind):
    pickup = sequence(near_camera_control=True, entry_min_inside_fraction=.90)
    plan = selector().select((target(x=440, cls=kind),)).plan
    start(pickup, plan)
    observation = near(200, (kind,))
    observation = replace(observation, targets=(replace(
        observation.targets[0], closed_overlap_fraction=.90),))
    decision = pickup.step(200_000_000, None, cumulative_distance_m=.01, near_observation=observation)
    assert decision.state is GripperWidthPickupState.STOPPING
    assert decision.gripper_angles_deg == pickup.closed_angles
    assert decision.soft_brake



def test_one_missing_green_half_frame_does_not_cancel_prepared_forward():
    flow = flow_with_half(MatchState.TRANSPORT_ALIGN_RED_ZONE)
    flow._near_supply_confirmation = SupplyConfirmationWindow(3, 5)
    for at in (550, 600, 650):
        result = step(flow, at, half_observation(at))
    assert result.state is MatchState.NEAR_CARGO_ADJUST
    result = step(flow, 660, near(660, (G,)))
    assert result.state is MatchState.NEAR_CARGO_ADJUST
    assert "forward_cancelled" not in result.reason


@pytest.mark.parametrize("collect_quorum", [False, True])
def test_reclosed_pure_supply_release_requires_a_vote(collect_quorum):
    flow = verifying_flow()
    flow._transport_target_classes = (G,)
    flow._transport_count = 0
    flow._misgrasp_recheck_supply_votes = True
    flow._misgrasp_recheck_reason = "near_cargo_first_delivery_requires_single_green"
    flow._misgrasp_recheck_deadline_ns = 750_000_000
    flow._near_supply_confirmation = SupplyConfirmationWindow(3, 5)
    for at in range(510, 651, 10):
        result = step(flow, at, near(at, (G, K), capture_ms=600) if at >= 600 else None)
    assert flow._misgrasp_recheck_phase == "verify"
    assert "recheck_failed" not in result.reason
    if collect_quorum:
        step(flow, 660, near(660, (G, K)))
        result = step(flow, 670, near(670, (G, K)))
        assert "recheck_failed=near_cargo_first_delivery_requires_single_green" in result.reason
    else:
        result = step(flow, 750, near(750, (G,)))
        assert result.reason == "misgrasp_recheck_supply_unconfirmed"
