from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as PickupState
from rescue_vision.app.match import MatchState
from rescue_vision.app.near_gripper import half_clamped_adjustment, legal_observed_cargo, near_cargo_violation, observe_near_cargo
from rescue_vision.config.runtime import load_runtime_config
from rescue_vision.geometry.types import GroundPoint
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample, start
from test_half_clamp_before_transport import pending_close
from test_half_clamped_cargo import flow_with_half, half_observation, observe_half_prefix
from test_match_near_field import _sequence
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize('classes,first', [((G, O), False), ((O, O), False),
                                          ((G, G, G, K), False), ((G, G), True)])
def test_switch_disables_load_violation_and_accepts_resolved_actual_cargo(classes, first):
    evidence = near(900, classes)
    cargo = observe_near_cargo(evidence)
    assert near_cargo_violation(cargo, first_delivery=first, capacity=3)
    assert near_cargo_violation(cargo, first_delivery=first, capacity=3,
                                load_violation_checks_enabled=False) is None
    assert legal_observed_cargo(evidence, first_delivery=first, capacity=3,
                                load_violation_checks_enabled=False) == classes


@pytest.mark.parametrize('enabled', [True, False])
def test_blue_cargo_is_rejected_with_either_switch_setting(enabled):
    evidence = near(900, (G, B))
    assert near_cargo_violation(observe_near_cargo(evidence), first_delivery=False, capacity=3,
                                load_violation_checks_enabled=enabled) == 'near_cargo_blue_danger'
    assert not legal_observed_cargo(evidence, first_delivery=False, capacity=3,
                                    load_violation_checks_enabled=enabled)
    flow = closed_transport()
    flow.config = replace(flow.config, grasp_load_violation_checks_enabled=enabled)
    flow._near_gripper_closed_floor_ns = 500_000_000
    decision = flow.step(900_000_000, perception=None, near_observation=evidence,
                         heading_rad=0., cumulative_distance_m=0.)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert 'blue_danger' in decision.reason


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('classes,first', [((G, O), False), ((O, O), False),
                                          ((G, G, G, K), False), ((G, G), True)])
def test_disabled_mixed_and_multiple_cargo_continues_transport_with_slow_images(
        poll_ms, delay_ms, period_ms, classes, first):
    flow = closed_transport()
    flow.config = replace(flow.config, grasp_load_violation_checks_enabled=False)
    flow._transport_count = 0 if first else 1
    flow._near_gripper_closed_floor_ns = 500_000_000
    latest = None
    moved = accepted = False
    for ms in range(550, 2400, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            latest = near(ms, classes, capture_ms=capture)
            if capture // period_ms % 2:
                outside = near(ms, (B, O), inside=False, enclosed=False, capture_ms=capture)
                latest = replace(latest, targets=latest.targets + outside.targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0., cumulative_distance_m=0.,
                             left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.state is not MatchState.MISGRASP_OPEN, decision.reason
        moved |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
        accepted |= flow._transport_target_classes == classes
    assert moved and accepted and flow._cargo_is_legal()
    assert 'load_violation_checks_enabled=False' in flow.near_cargo_diagnostic(2400_000_000)


@pytest.mark.parametrize('enabled', [True, False])
def test_pickup_close_verification_uses_same_switch(enabled):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select((target(1),)).plan
    start(pickup, plan)
    pickup.state = PickupState.VERIFY_CARGO
    pickup._near_capture_floor_ns = pickup._phase_ns = 500_000_000
    pickup._near_wait_deadline_ns = 2_000_000_000
    decision = pickup.step(900_000_000, None, cumulative_distance_m=0.,
                           near_observation=near(900, (G, O)), first_delivery=False, capacity=3,
                           load_violation_checks_enabled=enabled)
    assert decision.state is (PickupState.ABORTED if enabled else PickupState.COMPLETE)
    if not enabled:
        assert pickup.result.capture_confirmed
        assert pickup.result.observed_classes == (G, O)


@pytest.mark.parametrize('classes', [(G, O), (O, O), (G, G, G, K)])
def test_match_close_handoff_accepts_disabled_load_violation(classes):
    flow = pending_close()
    flow.config = replace(flow.config, grasp_load_violation_checks_enabled=False)
    for ms in range(450, 501, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        decision = flow.step(ms * 1_000_000, perception=None,
                             near_observation=near(ms, classes) if ms == 500 else None,
                             heading_rad=0., cumulative_distance_m=0.)
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert flow._transport_target_classes == classes and flow._cargo_is_legal()


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_disabled_load_checks_keep_half_correction_progress_under_slow_images(
        monkeypatch, poll_ms, delay_ms, period_ms):
    import test_half_clamp_micro_open as regression

    original = regression.micro_flow

    def disabled_flow():
        flow = original()
        flow.config = replace(flow.config, grasp_load_violation_checks_enabled=False)
        return flow

    monkeypatch.setattr(regression, 'micro_flow', disabled_flow)
    regression.test_legal_two_green_half_load_with_side_blue_advances_under_slow_images(
        poll_ms, delay_ms, period_ms, side_blue=GroundPoint(59.7, -124.1))


@pytest.mark.parametrize('enabled', [True, False])
@pytest.mark.parametrize('half,expected', [(K, .03), (O, -.06), (B, -.06)])
def test_half_clamp_detection_and_original_direction_remain_enabled(enabled, half, expected):
    flow = flow_with_half()
    flow.config = replace(flow.config, grasp_load_violation_checks_enabled=enabled)
    flow._near_gripper_closed_floor_ns = 500_000_000
    evidence = half_observation(900, (G,), half, capture_ms=550)
    assert half_clamped_adjustment(evidence, first_delivery=False, capacity=3) == expected
    if expected > 0:
        observe_half_prefix(flow, evidence)
    for ms in range(800, 901, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    decision = flow.step(900_000_000, perception=None, near_observation=evidence,
                         heading_rad=0., cumulative_distance_m=0.)
    assert decision.state is MatchState.NEAR_CARGO_ADJUST
    assert flow._near_adjust_distance_m == expected


@pytest.mark.parametrize('classes', [(G, O), (G, G, G, K)])
def test_post_half_correction_verification_does_not_release_disabled_load_violation(classes):
    flow = flow_with_half()
    flow.config = replace(flow.config, grasp_load_violation_checks_enabled=False)
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_used = True
    flow._near_adjust_phase = 'verify'
    flow._near_adjust_phase_ns = flow._cargo_capture_floor_ns = 500_000_000
    flow._near_adjust_deadline_ns = 2_000_000_000
    decision = flow.step(900_000_000, perception=None, near_observation=near(900, classes),
                         heading_rad=0., cumulative_distance_m=0.)
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert flow._transport_target_classes == classes


def test_old_mixed_cargo_does_not_replace_current_load_with_switch_disabled():
    flow = closed_transport()
    flow.config = replace(flow.config, grasp_load_violation_checks_enabled=False)
    flow._near_gripper_closed_floor_ns = 500_000_000
    flow.step(900_000_000, perception=None, near_observation=near(900, (G, O), capture_ms=450),
              heading_rad=0., cumulative_distance_m=0.)
    assert flow._transport_target_classes == (G,)


@pytest.mark.parametrize('enabled', [True, False, None])
def test_runtime_switch_loads_and_assembles_without_hardware(tmp_path, enabled):
    raw = yaml.safe_load(Path('configs/runtime.match.yaml').read_text())
    assert raw['match']['grasp_load_violation_checks_enabled'] is True
    if enabled is None:
        raw['match'].pop('grasp_load_violation_checks_enabled')
    else:
        raw['match']['grasp_load_violation_checks_enabled'] = enabled
    path = tmp_path / 'runtime.yaml'
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path)
    expected = True if enabled is None else enabled
    assert config.match.grasp_load_violation_checks_enabled is expected
    assert config.build_match_sequence().config.grasp_load_violation_checks_enabled is expected


@pytest.mark.parametrize('value', ['false', 0])
def test_runtime_switch_rejects_non_boolean_value(tmp_path, value):
    raw = yaml.safe_load(Path('configs/runtime.match.yaml').read_text())
    raw['match']['grasp_load_violation_checks_enabled'] = value
    path = tmp_path / 'runtime.yaml'
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match='grasp_load_violation_checks_enabled.*got'):
        load_runtime_config(path)
