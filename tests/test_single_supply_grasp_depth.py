"""Single green/black adds 40 mm beyond the scaled K0 endpoint and does not close prematurely."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.near_field_grasp import NearFieldGraspPolicy
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_field_grasp import NearFieldGraspConfig
from test_gripper_width_sequence import motion_sample, sequence, start
from test_near_field_grasp import BLACK, GREEN, ORANGE, selector, target
from test_near_gripper_control import near


@pytest.mark.parametrize('cls', [BLACK, GREEN])
@pytest.mark.parametrize('endpoint', [162., 128.])
def test_single_supply_scaled_endpoint_is_capped_by_closed_body_reach(endpoint, cls):
    planner = selector(target_final_x_mm=162., greedy_target_final_x_mm=128.)
    policy = NearFieldGraspPolicy(frozenset((BLACK, GREEN)), 3, target_final_x_mm=endpoint)
    item = target(x=300, cls=cls)
    plan = planner.select((item,), policy=policy).plan
    assert plan is not None
    diagnostic = planner.candidate_geometry(item, policy=policy)
    body_limit = 125.21572875 if cls is GREEN else 130.40598923
    final_x = min(endpoint * .9 - 40., body_limit)
    assert diagnostic.target_final_x_mm == pytest.approx(final_x)
    assert plan.forward_distance_mm == pytest.approx(300 - final_x)
    assert diagnostic.forward_distance_mm == plan.forward_distance_mm
    assert diagnostic.corridor_end_x_mm == max(p.x for p in plan.regions[0])
    baseline = selector(target_final_x_mm=endpoint, single_supply_extra_forward_mm=0.).select((item,)).plan
    added = min(endpoint * .9, body_limit) - final_x
    assert plan.forward_distance_mm - baseline.forward_distance_mm == pytest.approx(added)
    assert max(p.x for p in plan.regions[0]) - max(p.x for p in baseline.regions[0]) == pytest.approx(added)


@pytest.mark.parametrize('classes', [(ORANGE,), (GREEN, GREEN), (BLACK, BLACK), (GREEN, BLACK)])
def test_depth_change_is_specific_to_single_supplies(classes):
    members = tuple(target(i + 1, y=0 if len(classes) == 1 else (i * 50 - 25), cls=cls)
                    for i, cls in enumerate(classes))
    before = selector(single_supply_extra_forward_mm=0.).select(members).plan
    after = selector().select(members).plan
    assert before is not None and after is not None
    assert after.member_ids == before.member_ids
    assert after.forward_distance_mm == before.forward_distance_mm
    assert after.opening_servo_angles_deg == before.opening_servo_angles_deg


@pytest.mark.parametrize('cls', [BLACK, GREEN])
@pytest.mark.parametrize('endpoint', [162., 128.])
def test_single_supply_adds_another_two_centimetres_to_existing_checked_stroke(endpoint, cls):
    item = target(x=300, cls=cls)
    previous = selector(target_final_x_mm=endpoint, single_supply_extra_forward_mm=20.)
    current = selector(target_final_x_mm=endpoint)
    before = previous.select((item,)).plan
    after = current.select((item,)).plan
    assert before is not None and after is not None
    without_extra = selector(target_final_x_mm=endpoint, single_supply_extra_forward_mm=0.)
    baseline = without_extra.select((item,)).plan
    assert baseline is not None
    previous_gain = (0. if cls is GREEN else 4.60598923) if endpoint == 162 else 20.
    assert before.forward_distance_mm - baseline.forward_distance_mm == pytest.approx(previous_gain)
    # The previous ordinary green stroke already included 0.584 mm from
    # physical closed-tip reach. Keep that full-body calculation authoritative.
    added = 19.41572875 if cls is GREEN and endpoint == 162 else 20.
    assert after.forward_distance_mm - before.forward_distance_mm == pytest.approx(added)
    assert added == pytest.approx(20., abs=1.)
    assert max(p.x for p in after.regions[0]) - max(p.x for p in before.regions[0]) == pytest.approx(added)


@pytest.mark.parametrize('cls', [BLACK, GREEN])
def test_deeper_single_supply_sweep_still_respects_checked_maximum_distance(cls):
    item = target(x=390, cls=cls)
    assert selector(target_final_x_mm=128., max_forward_distance_mm=280.,
                    single_supply_extra_forward_mm=0.).select((item,)).plan is not None
    result = selector(target_final_x_mm=128., max_forward_distance_mm=280.).select((item,))
    assert result.plan is None
    assert any('forward_distance_exceeded' in reason for reason in result.rejections)


@pytest.mark.parametrize('field', ['single_black_target_final_x_scale', 'single_green_target_final_x_scale'])
@pytest.mark.parametrize('scale', [0., -0.1, 1.01])
def test_single_supply_endpoint_scale_has_explicit_configuration_bounds(scale, field):
    with pytest.raises(ValueError, match=field):
        replace(NearFieldGraspConfig(), **{field: scale})


def test_production_config_has_single_supply_depth_adjustment():
    config = load_runtime_config('configs/runtime.match.yaml')
    assert config.near_field_grasp.single_black_target_final_x_scale == .9
    assert config.near_field_grasp.single_green_target_final_x_scale == .9
    assert config.near_field_grasp.single_supply_extra_forward_mm == 40.


@pytest.mark.parametrize('cls,carried', [(BLACK, ()), (GREEN, ()), (ORANGE, ()),
                                         (BLACK, (GREEN,)), (GREEN, (GREEN,))])
@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_single_target_reaches_deeper_k0_before_closing_with_slow_near_images(
        poll_ms, delay_ms, period_ms, carried, cls):
    pickup = sequence(near_camera_control=True, max_observation_age_ms=1200,
                      deceleration_m_s2=2.)
    endpoint = 128. if carried else 162.
    plan = selector(target_final_x_mm=endpoint).select((target(x=300, cls=cls),)).plan
    assert plan is not None
    d = start(pickup, plan)
    speed = d.linear_velocity_m_s
    distance = 0.
    latest = None
    ready_before_endpoint = False
    arrived_ms = None
    for ms in range(poll_ms, 6000, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            pickup.observe_motion(motion_sample(ms * 1_000_000,
                count=10000 + round(distance * 10000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture_ms = ms - delay_ms
            latest = near(ms, carried + (cls,), capture_ms=capture_ms)
            # An unrelated outside member can flicker without changing entry.
            if capture_ms // period_ms % 2:
                outside = near(ms, (ORANGE,), inside=False, enclosed=False, capture_ms=capture_ms)
                latest = replace(latest, targets=latest.targets + outside.targets)
        d = pickup.step(ms * 1_000_000, None, cumulative_distance_m=distance,
                        near_observation=latest, carried_classes=carried,
                        first_delivery=cls is GREEN and not carried)
        if latest is not None and distance * 1000 < plan.forward_distance_mm:
            ready_before_endpoint = True
            assert d.state in {State.OPENING, State.FORWARD}
            assert d.linear_velocity_m_s > 0
        if d.state is State.WAIT_ENTRY:
            arrived_ms = arrived_ms or ms
            assert distance * 1000 >= plan.forward_distance_mm
        if d.state is State.STOPPING:
            assert arrived_ms is not None
            assert 'checked_limit' in d.reason or 'wait_real_stop' in d.reason
        if d.state is State.CLOSING:
            assert pickup.motion_evidence.stationary_since(ms * 1_000_000) is not None
        speed = d.linear_velocity_m_s
        if d.state is State.VERIFY_CARGO:
            assert latest is not None
            assert ready_before_endpoint and arrived_ms is not None
            assert pickup.result is not None
            assert not pickup.result.capture_confirmed
            assert distance * 1000 == pytest.approx(plan.forward_distance_mm, abs=1.)
            # Bound includes the additional 40 mm travel; waiting budgets are unchanged.
            assert ms < 5400
            break
    else:
        pytest.fail(f'Single target did not make bounded progress: {d.reason}')


@pytest.mark.parametrize('cls', [BLACK, GREEN])
def test_single_supply_at_deeper_limit_still_requires_usable_near_entry_evidence(cls):
    pickup = sequence(near_camera_control=True)
    plan = selector(target_final_x_mm=162.).select((target(x=300, cls=cls),)).plan
    start(pickup, plan)
    outside = near(200, (cls,), inside=False, enclosed=False)
    d = pickup.step(200_000_000, None, cumulative_distance_m=plan.forward_distance_mm / 1000,
                    near_observation=outside, first_delivery=False)
    assert d.state is State.WAIT_ENTRY
    d = pickup.step(210_000_000, None, cumulative_distance_m=plan.forward_distance_mm / 1000,
                    near_observation=outside, first_delivery=False)
    assert d.state is State.WAIT_ENTRY
    assert pickup.result is None


@pytest.mark.parametrize('cls', [BLACK, GREEN])
def test_blue_entity_in_added_single_supply_stroke_prevents_commit(cls):
    from rescue_vision.app.breakup_planner import physical_radii
    from test_near_field_grasp import BLUE
    policy = NearFieldGraspPolicy(frozenset((cls,)), 1, obstacle_extent_required=True)
    item = target(x=300, cls=cls)
    original = selector(target_final_x_mm=128., single_supply_extra_forward_mm=0.)
    plan = original.select((item,), policy=policy).plan
    assert plan is not None
    radius = physical_radii(original.target_geometry.blue_danger)[1]
    danger = target(2, x=max(p.x for p in plan.regions[0]) + radius + 5., cls=BLUE)
    assert original.select((item, danger), policy=policy).plan is not None
    deeper = selector(target_final_x_mm=128.).select((item, danger), policy=policy)
    assert deeper.plan is None
    assert 'blocked_target:2:blue_danger' in deeper.rejections


@pytest.mark.parametrize('cls,expected_endpoint', [(GREEN, 59.), (BLACK, 70.)])
def test_single_supply_depth_scales_are_independent(cls, expected_endpoint):
    planner = selector(single_green_target_final_x_scale=.9, single_black_target_final_x_scale=1.)
    diagnostic = planner.candidate_geometry(target(cls=cls))
    assert diagnostic.target_final_x_mm == pytest.approx(expected_endpoint)
