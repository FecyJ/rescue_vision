"""Checked pickup strokes close on real stop without waiting for near entry images."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.match import MatchSequence, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_field_grasp import NearFieldGraspConfig
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample, prep, sequence, start
from test_match_near_field import _sequence
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250), (10,600,400)])
@pytest.mark.parametrize('classes,carried', [((G,),()), ((K,),()), ((O,),()), ((G,K),()), ((G,),(G,))])
@pytest.mark.parametrize('near_available', [False, True])
def test_disabled_entry_closes_promptly_on_stop_with_missing_or_unusable_near(
    poll_ms, delay_ms, period_ms, classes, carried,
    near_available,
):
    pickup = sequence(near_camera_control=True, entry_confirmation_enabled=False,
        max_observation_age_ms=1200, forward_speed_m_s=.6, cruise_speed_scale=1.5,
        deceleration_m_s2=.8, terminal_speed_gain_s_inv=8.)
    members = tuple(target(i+1, y=(i-(len(classes)-1)/2)*50, cls=cls)
                    for i, cls in enumerate(classes))
    plan = selector().select(members).plan
    start(pickup, plan)
    distance = 0.
    brake_ms = None
    latest = None
    for ms in range(poll_ms, 4000, poll_ms):
        if ms % 10 == 0:
            pickup.observe_motion(motion_sample(ms*1_000_000, count=round(distance*10000)))
        if near_available and ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            # No planned member is in the closed region. Peripheral objects
            # flicker and the delayed frame cannot establish entry.
            outside = (B,O) if ((ms-delay_ms)//period_ms) % 2 else (G,)
            latest = near(ms, outside, capture_ms=ms-delay_ms, enclosed=False, inside=False)
        decision = pickup.step(ms*1_000_000, None, cumulative_distance_m=distance,
            near_observation=latest, carried_classes=carried)
        if distance*1000 < plan.forward_distance_mm - pickup.stop_tolerance_m*1000:
            assert decision.state in {State.OPENING, State.FORWARD}
            assert decision.linear_velocity_m_s > 0
        distance += decision.linear_velocity_m_s*poll_ms/1000
        if decision.state is State.STOPPING:
            brake_ms = ms if brake_ms is None else brake_ms
            assert decision.gripper_angles_deg is None
            assert decision.linear_velocity_m_s == 0
        if decision.gripper_angles_deg is not None:
            assert brake_ms is not None and ms-brake_ms <= 100
            assert decision.state is State.VERIFY_CARGO
            assert pickup.motion_evidence.stationary_since(ms*1_000_000) is not None
            assert pickup.result is not None and not pickup.result.capture_confirmed
            assert pickup.result.member_ids == plan.member_ids
            assert 0 <= plan.forward_distance_mm - distance*1000 <= pickup.stop_tolerance_m*1000
            break
    else:
        pytest.fail('Disabled entry confirmation still waited instead of closing')


@pytest.mark.parametrize('mode', ['moving','invalid','stale','duplicate'])
def test_disabled_entry_still_refuses_close_without_real_stationary_telemetry(mode):
    pickup = sequence(near_camera_control=True, entry_confirmation_enabled=False)
    plan = selector().select((target(),)).plan
    start(pickup, plan)
    distance = plan.forward_distance_mm/1000
    assert pickup.step(190_000_000, None, cumulative_distance_m=distance).state is State.STOPPING
    pickup.observe_motion(motion_sample(210_000_000))
    pickup.observe_motion(motion_sample(220_000_000))
    now = 230_000_000
    if mode == 'moving':
        pickup.observe_motion(motion_sample(now, count=100))
    elif mode == 'invalid':
        pickup.observe_motion(motion_sample(now, flags=SensorFlags(0)))
    elif mode == 'duplicate':
        pickup.observe_motion(replace(motion_sample(now), sample_timestamp_us=220000))
    else:
        now = 800_000_000
    decision = pickup.step(now, None, cumulative_distance_m=distance, near_observation=near(now//1_000_000))
    assert decision.state is State.STOPPING
    assert decision.gripper_angles_deg is None
    timeout = pickup.step(1_500_000_000, None, cumulative_distance_m=distance)
    assert timeout.state is State.ABORTED and timeout.gripper_angles_deg is None


def test_disabled_entry_preserves_path_rejection_and_post_close_image_rules():
    plan = selector().select((target(),)).plan
    blocked = sequence(near_camera_control=True, entry_confirmation_enabled=False)
    blocked.step(0, prep(plan, ready=False), cumulative_distance_m=0)
    rejected = blocked.step(1, prep(plan), cumulative_distance_m=0, path_clear=False)
    assert rejected.state is State.ABORTED and rejected.gripper_angles_deg is None

    pickup = sequence(near_camera_control=True, entry_confirmation_enabled=False)
    start(pickup, plan)
    distance = plan.forward_distance_mm/1000
    pickup.step(190_000_000, None, cumulative_distance_m=distance)
    pickup.observe_motion(motion_sample(210_000_000))
    pickup.observe_motion(motion_sample(220_000_000))
    closed = pickup.step(230_000_000, None, cumulative_distance_m=distance)
    assert closed.state is State.VERIFY_CARGO and closed.gripper_angles_deg == (90,90)
    assert not pickup.confirm_observed_cargo(500_000_000, near(500, capture_ms=200), first_delivery=False, capacity=3)
    assert not pickup.confirm_observed_cargo(500_000_000, near(500,(G,B)), first_delivery=False, capacity=3)
    assert not pickup.result.capture_confirmed
    assert pickup.confirm_observed_cargo(500_000_000, near(500), first_delivery=False, capacity=3)
    assert pickup.result.capture_confirmed


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250), (10,600,400)])
def test_match_starts_actual_transport_without_any_pre_close_near_result(poll_ms, delay_ms, period_ms):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow._started = flow.near_camera_control = True
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    pickup.entry_confirmation_enabled = False
    plan = selector().select((target(cls=O),)).plan
    start(pickup, plan)
    closed_ms = None
    for ms in range(poll_ms, 4000, poll_ms):
        distance = min(ms*.0003, plan.forward_distance_mm/1000)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000, count=round(distance*10000)))
        # Delayed post-close frames become available only during transport.
        observation = None
        if closed_ms is not None and ms >= closed_ms+delay_ms+100:
            capture_ms = ms-delay_ms
            capture_ms -= (capture_ms-closed_ms-100) % period_ms
            observation = near(ms, (O,), capture_ms=capture_ms)
        decision = flow.step(ms*1_000_000, perception=None, near_observation=observation,
            heading_rad=0., cumulative_distance_m=distance,
            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        if pickup.result is not None:
            closed_ms = ms if closed_ms is None else closed_ms
            assert decision.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD}
            assert flow._transport_target_classes == (O,)
            if decision.linear_velocity_m_s or decision.angular_velocity_rad_s:
                assert ms-closed_ms < 200
                break
    else:
        pytest.fail('Closure without near entry did not start actual transport')


def test_production_defaults_enable_sixty_percent_single_entry_and_keep_near_cargo_control():
    for name in ('match','match_nb','strategy','example'):
        config = load_runtime_config(f'configs/runtime.{name}.yaml')
        assert config.near_field_grasp.entry_confirmation_enabled is True
        assert config.near_field_grasp.entry_min_inside_fraction == (.80 if name=='match_nb' else .60)
    config = load_runtime_config('configs/runtime.match.yaml')
    flow = MatchSequence.from_app_config(config)
    assert flow.near_camera_control and flow._near_field_pickup.near_camera_control
    assert flow._near_field_pickup.entry_confirmation_enabled is True
    assert flow._near_field_pickup.entry_min_inside_fraction == .60
    enabled = replace(config, near_field_grasp=replace(config.near_field_grasp, entry_confirmation_enabled=False))
    assert MatchSequence.from_app_config(enabled)._near_field_pickup.entry_confirmation_enabled is False
    assert NearFieldGraspConfig().entry_confirmation_enabled is True
    with pytest.raises(ValueError, match='entry_confirmation_enabled.*boolean.*1'):
        NearFieldGraspConfig(entry_confirmation_enabled=1)


def test_stop_timeout_same_cached_scene_cannot_rearm_but_new_geometry_advances():
    pickup = sequence(near_camera_control=True, entry_confirmation_enabled=False)
    plan = selector().select((target(),)).plan
    start(pickup, plan)
    distance = plan.forward_distance_mm/1000
    pickup.step(190_000_000, None, cumulative_distance_m=distance)
    expired = pickup.step(1_500_000_000, None, cumulative_distance_m=distance)
    assert expired.state is State.ABORTED
    old = replace(prep(plan, ready=False), checked_member_ids=None)
    for now in range(1_505_000_000, 1_705_000_000, 5_000_000):
        decision = pickup.step(now, old, cumulative_distance_m=distance)
        assert decision.state is State.ABORTED and decision.gripper_angles_deg is None
    now = 1_710_000_000
    new_plan = selector().select((target(x=280, timestamp=now, frame=10),)).plan
    fresh = replace(prep(new_plan, timestamp=now, ready=False), checked_member_ids=None)
    assert pickup.step(now, fresh, cumulative_distance_m=distance).state is State.VERIFYING
    resumed = pickup.step(now+5_000_000, prep(new_plan, timestamp=now), cumulative_distance_m=distance)
    assert resumed.state is State.OPENING and resumed.linear_velocity_m_s > 0
