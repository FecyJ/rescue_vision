from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import SupplyCargoPeak, observe_near_cargo
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample
from test_near_gripper_control import B, G, K, O, near


def merged_load(now_ms, classes, ratio, *, capture_ms=None):
    evidence = near(now_ms, classes, capture_ms=capture_ms)
    kind = classes[-1]
    other = tuple(t for t in evidence.targets if t.appearance_class is not kind)
    member = next(t for t in evidence.targets if t.appearance_class is kind)
    area = evidence.single_supply_area_px[0 if kind is G else 1]
    member = replace(member, visible_area_px=ratio*area, instances_resolved=False,
                     quality=('occluded_or_irregular',))
    return replace(evidence, targets=other+(member,))


@pytest.mark.parametrize('classes,ratio', [((G,K,K),2.3521550032594525),
    ((G,K,K),1.88425), ((G,G,K),1.88425), ((K,G,G),2.5)])
def test_closed_load_area_growth_retains_measured_count_without_hiding_raw_evidence(classes, ratio):
    peak = SupplyCargoPeak()
    peak.retain(classes)
    raw = observe_near_cargo(merged_load(700,classes,ratio))
    assert len(raw.classes)>3
    effective = peak.reconcile_closed(raw)
    assert len(effective.classes)==3
    assert effective.targets == raw.targets
    assert effective.supply_area_ratios == raw.supply_area_ratios
    assert peak.classes == classes
    # Distinct, usable fourth instances are actual count evidence.
    actual_four = observe_near_cargo(near(800,classes+(classes[-1],)))
    assert peak.reconcile_closed(actual_four).classes == actual_four.classes


def measured_transport(classes=(G,K,K)):
    flow = closed_transport()
    flow._greedy_active = False
    flow.config = replace(flow.config, near_detection_max_wheel_speed_m_s=.5)
    flow._latest_near_observation = near(600,classes,capture_ms=550)
    assert flow._near_cargo_conflict(600_000_000) is None
    assert flow._transport_target_classes == classes
    return flow


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
@pytest.mark.parametrize('phase', ['forward_d1_line','forward_d2_line'])
@pytest.mark.parametrize('classes', [(G,K,K),(G,G,K)])
def test_delayed_area_spikes_through_braking_advance_d1_and_d2(poll_ms,delay_ms,period_ms,phase,classes):
    flow = measured_transport(classes)
    flow.state = MatchState.TRANSPORT_FORWARD
    flow._safe_zone_phase = phase
    flow._transport_forward_distance_m = .15
    flow._transport_forward_base_distance_m = 0.
    flow._d1_line_heading_rad = flow._d2_line_heading_rad = 0.
    latest = near(700,classes,capture_ms=600)
    speed = distance = 0.
    moved = spike_seen = ignored = False
    for ms in range(700,5700,poll_ms):
        distance += speed*poll_ms/1000
        if ms%10==0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000,
                count=10000+round(distance*10000)))
        if ms>=700+delay_ms and (ms-700-delay_ms)%period_ms==0:
            latest=merged_load(ms,classes,2.3521550032594525,capture_ms=ms-delay_ms)
            if (ms-delay_ms)//period_ms%2:
                latest=replace(latest, targets=latest.targets+near(ms,(O,B),inside=False,
                    enclosed=False,capture_ms=ms-delay_ms).targets)
            spike_seen=True
        d=flow.step(ms*1_000_000,perception=None,near_observation=latest,heading_rad=0.,
            cumulative_distance_m=distance,left_speed_feedback_m_s=speed,right_speed_feedback_m_s=speed)
        assert d.state not in {MatchState.MISGRASP_OPEN,MatchState.NEAR_CARGO_ADJUST}, d.reason
        assert flow._transport_target_classes==classes
        assert d.gripper_posture is GripperPosture.CLOSED
        moved |= spike_seen and d.linear_velocity_m_s>0
        if "closed_transport_area_growth_ignored=True" in flow.near_cargo_diagnostic(ms*1_000_000):
            ignored = True
            assert flow._near_cargo_count_uncertain
        speed=d.linear_velocity_m_s
        if d.state is MatchState.TRANSPORT_RELEASE:
            assert moved
            assert flow._safe_zone_phase == ('stopping_before_calibration' if phase=='forward_d1_line'
                                             else 'stopping_before_d2_opening')
            break
    else:
        pytest.fail('Area fluctuation prevented bounded route progress')
    assert ignored


@pytest.mark.parametrize('extra,reason', [((K,),'capacity_exceeded'),((B,),'blue_danger'),((O,),'injured')])
def test_closed_count_retention_preserves_distinct_overload_and_class_violations(extra,reason):
    flow=measured_transport()
    d=flow.step(800_000_000,perception=None,near_observation=near(800,(G,K,K)+extra),
        heading_rad=0.,cumulative_distance_m=0.)
    assert d.state is MatchState.MISGRASP_OPEN
    assert reason in d.reason


@pytest.mark.parametrize('stage', ['pickup','half_adjustment','new_close'])
def test_new_acquisition_does_not_inherit_old_area_count_limit(stage):
    flow=measured_transport()
    if stage=='pickup':
        flow.state=MatchState.TRANSPORT_NEAR_FIELD_GRASP
    elif stage=='half_adjustment':
        flow.state=MatchState.NEAR_CARGO_ADJUST
    else:
        flow._near_gripper_closed_floor_ns=750_000_000
    raw=observe_near_cargo(merged_load(800,(G,K,K),2.3521550032594525))
    assert 'capacity_exceeded' in flow._near_cargo_interrupt_reason(raw)


def test_old_area_frame_cannot_change_closed_transport_count():
    flow=measured_transport()
    flow._latest_near_observation=merged_load(800,(G,K,K),2.3521550032594525,capture_ms=450)
    assert flow._near_cargo_conflict(800_000_000) is None
    assert flow._transport_target_classes==(G,K,K)
