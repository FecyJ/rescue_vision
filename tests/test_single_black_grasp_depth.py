"""Single black uses a 10% inward K0 endpoint and does not close prematurely."""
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


@pytest.mark.parametrize('endpoint', [162., 128.])
def test_single_black_plan_and_diagnostic_use_ten_percent_inward_endpoint(endpoint):
    planner = selector(target_final_x_mm=162., greedy_target_final_x_mm=128.)
    policy = NearFieldGraspPolicy(frozenset((BLACK, GREEN)), 3, target_final_x_mm=endpoint)
    black = target(x=300, cls=BLACK)
    plan = planner.select((black,), policy=policy).plan
    assert plan is not None
    diagnostic = planner.candidate_geometry(black, policy=policy)
    assert diagnostic.target_final_x_mm == pytest.approx(endpoint * .9)
    assert plan.forward_distance_mm == pytest.approx(300 - endpoint * .9)
    assert diagnostic.forward_distance_mm == plan.forward_distance_mm
    assert diagnostic.corridor_end_x_mm == max(p.x for p in plan.regions[0])
    baseline = selector(target_final_x_mm=endpoint, single_black_target_final_x_scale=1.).select((black,)).plan
    assert plan.forward_distance_mm - baseline.forward_distance_mm == pytest.approx(endpoint * .1)
    assert max(p.x for p in plan.regions[0]) - max(p.x for p in baseline.regions[0]) == pytest.approx(endpoint * .1)


@pytest.mark.parametrize('classes', [(GREEN,), (ORANGE,), (BLACK, BLACK), (GREEN, BLACK)])
def test_depth_change_is_specific_to_single_black(classes):
    members = tuple(target(i + 1, y=0 if len(classes) == 1 else (i * 50 - 25), cls=cls)
                    for i, cls in enumerate(classes))
    before = selector(single_black_target_final_x_scale=1.).select(members).plan
    after = selector(single_black_target_final_x_scale=.9).select(members).plan
    assert before is not None and after is not None
    assert after.member_ids == before.member_ids
    assert after.forward_distance_mm == before.forward_distance_mm
    assert after.opening_servo_angles_deg == before.opening_servo_angles_deg


def test_deeper_single_black_sweep_still_respects_checked_maximum_distance():
    black = target(x=400, cls=BLACK)
    assert selector(target_final_x_mm=162., max_forward_distance_mm=250.,
                    single_black_target_final_x_scale=1.).select((black,)).plan is not None
    result = selector(target_final_x_mm=162., max_forward_distance_mm=250.).select((black,))
    assert result.plan is None
    assert any('forward_distance_exceeded' in reason for reason in result.rejections)


@pytest.mark.parametrize('scale', [0., -0.1, 1.01])
def test_single_black_endpoint_scale_has_explicit_configuration_bounds(scale):
    with pytest.raises(ValueError, match='single_black_target_final_x_scale'):
        replace(NearFieldGraspConfig(), single_black_target_final_x_scale=scale)


def test_production_config_has_single_black_depth_adjustment():
    config = load_runtime_config('configs/runtime.match.yaml')
    assert config.near_field_grasp.single_black_target_final_x_scale == .9


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('carried', [(), (GREEN,)])
def test_single_black_reaches_deeper_k0_before_closing_with_slow_near_images(
        poll_ms, delay_ms, period_ms, carried):
    pickup = sequence(near_camera_control=True, max_observation_age_ms=1200,
                      deceleration_m_s2=2.)
    endpoint = 128. if carried else 162.
    plan = selector(target_final_x_mm=endpoint).select((target(x=300, cls=BLACK),)).plan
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
            latest = near(ms, carried + (BLACK,), capture_ms=capture_ms)
            # An unrelated outside member can flicker without changing entry.
            if capture_ms // period_ms % 2:
                outside = near(ms, (ORANGE,), inside=False, enclosed=False, capture_ms=capture_ms)
                latest = replace(latest, targets=latest.targets + outside.targets)
        d = pickup.step(ms * 1_000_000, None, cumulative_distance_m=distance,
                        near_observation=latest, carried_classes=carried, first_delivery=False)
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
            assert distance * 1000 == pytest.approx(300 - endpoint * .9, abs=1.)
            assert ms < 5000
            break
    else:
        pytest.fail(f'Single black did not make bounded progress: {d.reason}')


def test_single_black_at_deeper_limit_still_requires_usable_near_entry_evidence():
    pickup = sequence(near_camera_control=True)
    plan = selector(target_final_x_mm=162.).select((target(x=300, cls=BLACK),)).plan
    start(pickup, plan)
    outside = near(200, (BLACK,), inside=False, enclosed=False)
    d = pickup.step(200_000_000, None, cumulative_distance_m=plan.forward_distance_mm / 1000,
                    near_observation=outside, first_delivery=False)
    assert d.state is State.WAIT_ENTRY
    d = pickup.step(210_000_000, None, cumulative_distance_m=plan.forward_distance_mm / 1000,
                    near_observation=outside, first_delivery=False)
    assert d.state is State.WAIT_ENTRY
    assert pickup.result is None


def test_blue_entity_in_added_single_black_stroke_prevents_commit():
    from rescue_vision.app.breakup_planner import physical_radii
    from test_near_field_grasp import BLUE
    policy = NearFieldGraspPolicy(frozenset((BLACK,)), 1, obstacle_extent_required=True)
    black = target(x=300, cls=BLACK)
    original = selector(target_final_x_mm=162., single_black_target_final_x_scale=1.)
    plan = original.select((black,), policy=policy).plan
    assert plan is not None
    radius = physical_radii(original.target_geometry.blue_danger)[1]
    danger = target(2, x=max(p.x for p in plan.regions[0]) + radius + 5., cls=BLUE)
    assert original.select((black, danger), policy=policy).plan is not None
    deeper = selector(target_final_x_mm=162.).select((black, danger), policy=policy)
    assert deeper.plan is None
    assert 'blocked_target:2:blue_danger' in deeper.rejections
