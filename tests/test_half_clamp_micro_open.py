"""16:42: legal near half cargo must not become a release and breakup charge."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import GroundPoint
from test_gripper_width_sequence import motion_sample
from test_half_clamped_cargo import flow_with_half, half_observation
from test_match import observation, snapshot
from test_near_gripper_control import B, G, O, near


def micro_flow():
    flow = flow_with_half()
    flow.config = replace(flow.config, safety_margin_mm=10.)
    # The fixture's closed endpoints are 90/90. Production 80/100 -> 63/117
    # has the same calibrated relative opening of 17 degrees on each side.
    flow._near_adjust_half_open_angles_deg = (73., 107.)
    return flow


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('side_blue', [GroundPoint(210, -105), GroundPoint(59.7, -124.1)])
def test_legal_two_green_half_load_with_side_blue_advances_under_slow_images(
        poll_ms, delay_ms, period_ms, side_blue):
    flow = micro_flow()
    latest = scene = None
    speed = distance = 0.
    started = opened = closed = deadline_ns = None
    pulse_ms = 0
    for ms in range(poll_ms, 5000, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
                count=10000 + round(distance * 10000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            if closed is not None and capture >= closed + 50:
                latest = near(ms, (G, G), capture_ms=capture)
            else:
                latest = half_observation(ms, (G,), G, capture_ms=capture)
                candidate = replace(latest.targets[-1], tip_front_fraction=.7459153809,
                                    tip_rear_fraction=.2540846191,
                                    half_clamp_boundary_source='closed_profile_occluded')
                outside = near(ms, (B,), inside=False, enclosed=False, capture_ms=capture)
                latest = replace(latest, targets=latest.targets[:-1] + (candidate,) + outside.targets)
            # Include the 01:37 blue position that used to block the body disc
            # while remaining clear of the actual micro-open arms.
            objects = [observation(1, capture * 1_000_000, GroundPoint(160, 0), target_class=G),
                       observation(1, capture * 1_000_000, side_blue, target_class=B)]
            if capture // period_ms % 2:
                objects.append(observation(1, capture * 1_000_000, GroundPoint(500, 300), target_class=G))
            scene = replace(snapshot(capture // period_ms + 1, capture * 1_000_000, *objects),
                            result_timestamp_ns=ms * 1_000_000, timing=None)
        d = flow.step(ms * 1_000_000, perception=scene, near_observation=latest,
                      heading_rad=0., cumulative_distance_m=distance,
                      left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        if d.state is MatchState.NEAR_CARGO_ADJUST:
            started = started or ms
            deadline_ns = deadline_ns or flow._near_adjust_deadline_ns
            assert flow._near_adjust_deadline_ns == deadline_ns
            assert flow._near_adjust_distance_m == .03
            if d.gripper_posture is GripperPosture.OPEN:
                opened = opened or ms
                assert d.gripper_angles_deg == (73., 107.)
            elif opened is not None:
                closed = closed or ms
            if d.linear_velocity_m_s:
                assert d.linear_velocity_m_s == .1
                pulse_ms += poll_ms
            speed = d.linear_velocity_m_s
        elif started is not None:
            assert d.state is MatchState.TRANSPORT_ALIGN_RED_ZONE, d.reason
            assert flow._transport_target_classes == (G, G)
            assert ms - started < 3000
            break
    else:
        pytest.fail(f'No bounded cargo progress: {d.reason}')
    assert pulse_ms == pytest.approx(300, abs=poll_ms)
    assert opened is not None and closed is not None


@pytest.mark.parametrize('point,distance,blocked', [
    (GroundPoint(210, -105), .03, False),  # Side blue beyond micro mouth/arms.
    (GroundPoint(59.7, -124.1), .03, False),  # 01:37 body-disc overlap alone permits gathering.
    (GroundPoint(190, 0), .03, True),     # Full target entity enters the forward stroke.
    (GroundPoint(-180, 0), -.03, False),  # Rear contact does not block release.
    (GroundPoint(210, 35), .03, True),    # Tip collision includes physical blue radius.
    (GroundPoint(300, 0), .03, False),    # Breakup reach is irrelevant to this stroke.
])
def test_micro_path_uses_actual_arms_without_body_disc_gate(point, distance, blocked):
    flow = micro_flow()
    flow._near_adjust_distance_m = distance
    flow._near_adjust_heading_rad = flow._latest_heading_rad = 0.
    flow._record_pose_history(900_000_000, 0., 0.)
    flow._latest_perception = snapshot(1, 900_000_000,
        observation(1, 900_000_000, point, target_class=B))
    assert flow._near_adjust_path_clear(900_000_000) is (not blocked)


@pytest.mark.parametrize('failure', ['path_blocked', 'deadline', 'still_pinched'])
def test_failed_half_adjustment_exits_without_forcing_released_group_charge(failure):
    flow = micro_flow()
    flow._dynamic_breakup_enabled = True
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase = 'verify' if failure == 'still_pinched' else 'open'
    flow._near_adjust_phase_ns = 100_000_000
    flow._near_adjust_deadline_ns = 600_000_000 if failure == 'deadline' else 2_000_000_000
    flow._near_adjust_distance_m = .03
    flow._near_adjust_observation = half_observation(600, (G,), G)
    if failure == 'path_blocked':
        flow._near_field_segment_clear = lambda *args, **kwargs: False
    for ms in range(400, 601, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    d = flow.step(600_000_000, perception=None, near_observation=half_observation(600, (G,), G),
                  heading_rad=0., cumulative_distance_m=0.)
    assert d.state is MatchState.MISGRASP_OPEN
    assert failure in d.reason
    assert not flow._misgrasp_breakup_requested
    # Complete the existing checked release/backup escape. No new image is
    # needed to consume telemetry progress, and the same region may reappear.
    flow._near_field_segment_clear = lambda *args, **kwargs: True
    speed = distance = 0.
    scene = None
    for ms in range(610, 6000, 10):
        distance += speed * .01
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
            count=10000 + round(distance * 10000)))
        if ms % 400 == 0:
            scene = snapshot(ms // 400, ms * 1_000_000,
                observation(ms // 400, ms * 1_000_000, GroundPoint(160 - distance * 1000, 0), target_class=G))
        d = flow.step(ms * 1_000_000, perception=scene, heading_rad=0., cumulative_distance_m=distance,
                      left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert d.state not in {MatchState.BREAKUP_SETTLE, MatchState.BREAKUP_FORWARD}
        assert 'breakup_locked_group' not in d.reason
        speed = d.linear_velocity_m_s
        if d.state is MatchState.SEARCH_CLUSTER:
            assert d.angular_velocity_rad_s != 0
            assert not flow._misgrasp_breakup_active
            break
    else:
        pytest.fail(f'No bounded half failure exit: {d.reason}')


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("neighbour", [G, O])
def test_main_neighbour_overlap_keeps_orange_regrip_forward_under_slow_images(
        poll_ms, delay_ms, period_ms, neighbour):
    from test_near_gripper_control import O
    flow = micro_flow()
    flow._transport_target_classes = (O,)
    latest = scene = None
    speed = distance = 0.0
    started = opened = closed = None
    pulse_ms = 0
    for ms in range(poll_ms, 5000, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
                count=10000 + round(distance * 10000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            latest = (near(ms, (O,), capture_ms=capture)
                      if closed is not None and capture >= closed + 50
                      else half_observation(ms, (), O, capture_ms=capture))
            scene = replace(snapshot(capture // period_ms + 1, capture * 1_000_000,
                observation(1, capture * 1_000_000, GroundPoint(155, 50), target_class=neighbour)),
                result_timestamp_ns=ms * 1_000_000, timing=None)
        d = flow.step(ms * 1_000_000, perception=scene, near_observation=latest,
            heading_rad=0.0, cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        if d.state is MatchState.NEAR_CARGO_ADJUST:
            started = started or ms
            assert flow._near_adjust_distance_m == .03
            if d.gripper_posture is GripperPosture.OPEN:
                opened = opened or ms
                assert d.gripper_angles_deg == (73.0, 107.0)
            elif opened is not None:
                closed = closed or ms
            if d.linear_velocity_m_s:
                assert d.linear_velocity_m_s == .1
                pulse_ms += poll_ms
            speed = d.linear_velocity_m_s
        elif started is not None:
            assert d.state is MatchState.TRANSPORT_ALIGN_RED_ZONE, d.reason
            assert flow._transport_target_classes == (O,)
            break
    else:
        pytest.fail(f"No bounded orange regrip progress: {d.reason}")
    assert pulse_ms == pytest.approx(300, abs=poll_ms)
    assert opened is not None and closed is not None
