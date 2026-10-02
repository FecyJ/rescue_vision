"""2135: a single unresolved orange component must not reopen transported cargo."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState
from rescue_vision.app.match import MatchState, GripperPosture
from rescue_vision.app.near_gripper import closed_cargo_matches
from test_gripper_width_sequence import motion_sample
from test_match_near_field import _sequence, _complete_supply_pickup
from test_near_field_grasp import target
from test_near_gripper_control import O, G, B, near


def transported_orange(confirmed=False):
    flow = _sequence(transports=1,max_observation_age_ms=1200)
    flow._started = True
    flow.config = replace(flow.config,green_max_age_ms=1200)
    flow._latest_heading_rad = 0.
    completed = _complete_supply_pickup(flow,(target(cls=O),))
    assert completed.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    pickup.state = (GripperWidthPickupState.COMPLETE if confirmed
                    else GripperWidthPickupState.VERIFY_CARGO)
    pickup._phase_ns = pickup.result.completed_timestamp_ns
    pickup.result = replace(pickup.result,capture_confirmed=confirmed)
    return flow


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,500,350),(5,600,400)])
@pytest.mark.parametrize('confirmed', [False,True])
@pytest.mark.parametrize('cause', ['contact','quality'])
def test_count_uncertainty_keeps_single_orange_closed_and_transport_moving(poll_ms,delay_ms,period_ms,confirmed,cause):
    flow = transported_orange(confirmed)
    distance = heading = linear = angular = 0.
    latest = None
    uncertain_frames = 0
    moved_with_uncertainty = False
    for ms in range(400,2701,poll_ms):
        now = ms*1_000_000
        distance += linear*poll_ms/1000
        heading += angular*poll_ms/1000
        if ms%10 == 0:
            flow.observe_grasp_motion(replace(motion_sample(now,gyro=round(angular*1e6)),
                left_encoder_count=round((distance-heading*.1175)*10000),
                right_encoder_count=round((distance+heading*.1175)*10000)))
        if ms>=400+delay_ms and (ms-400-delay_ms)%period_ms==0:
            latest = near(ms,(O,),capture_ms=ms-delay_ms)
            if uncertain_frames < 4:
                latest = replace(latest,targets=(replace(latest.targets[0],
                    instances_resolved=cause != 'contact',
                    quality=('unresolved_contact' if cause == 'contact' else 'occluded_or_irregular',)),))
                uncertain_frames += 1
        decision = flow.step(now,perception=None,near_observation=latest,heading_rad=heading,
            cumulative_distance_m=distance,left_speed_feedback_m_s=linear-angular*.1175,
            right_speed_feedback_m_s=linear+angular*.1175)
        assert decision.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE,
                                  MatchState.TRANSPORT_FORWARD,MatchState.TRANSPORT_RELEASE}
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert flow.carried_target_count == 1 and flow._transport_target_classes == (O,)
        linear,angular = decision.linear_velocity_m_s,decision.angular_velocity_rad_s
        if latest is not None and latest.targets[0].quality:
            moved_with_uncertainty |= bool(linear or angular)
            diagnostic = flow.near_cargo_diagnostic(now)
            assert 'count_resolved=False' in diagnostic and 'cargo_quality=' in diagnostic
            assert flow._near_field_pickup.result.capture_confirmed is confirmed
    assert uncertain_frames == 4 and moved_with_uncertainty
    assert closed_cargo_matches(latest,(O,))
    if confirmed:
        assert flow._near_field_pickup.result.capture_confirmed


@pytest.mark.parametrize('classes', [(O,O),(O,G),(O,B)])
@pytest.mark.parametrize('resolved', [False,True])
def test_explicit_extra_or_danger_cargo_still_releases(classes,resolved):
    flow = transported_orange(True)
    observation = near(700,classes,capture_ms=400)
    observation = replace(observation,targets=tuple(replace(t,instances_resolved=resolved)
                                                    for t in observation.targets))
    flow.observe_grasp_motion(motion_sample(700_000_000))
    decision = flow.step(700_000_000,perception=None,near_observation=observation,
        heading_rad=0.,cumulative_distance_m=0.,left_speed_feedback_m_s=0.,right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert decision.gripper_posture is GripperPosture.OPEN
