"""A side black target is not captured cargo during near-gripper recovery."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import GroundPoint
from test_gripper_width_sequence import motion_sample
from test_half_clamp_micro_open import micro_flow
from test_half_clamped_cargo import half_observation
from test_match import observation, snapshot
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize("point", [
    GroundPoint(206.96, -34.66), GroundPoint(207.63, -66.82),
    GroundPoint(190, -32), GroundPoint(215, 0), GroundPoint(165, 0),
])
def test_first_green_half_does_not_interrupt_transport_near_a_black_target(point):
    flow = micro_flow()
    flow._transport_count = 0
    for ms in range(700, 901, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    scene = snapshot(1, 900_000_000,
        observation(1, 900_000_000, GroundPoint(155, 0), target_class=G),
        observation(1, 900_000_000, point, target_class=K))
    decision = flow.step(900_000_000, perception=scene,
        near_observation=half_observation(900, (), G, capture_ms=600),
        heading_rad=0., cumulative_distance_m=0.)
    assert decision.state not in {MatchState.NEAR_CARGO_ADJUST, MatchState.MISGRASP_OPEN}
    assert decision.gripper_posture is GripperPosture.CLOSED


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_orange_regrip_completes_when_delayed_side_black_arrives_without_new_near_frame(
        poll_ms, delay_ms, period_ms):
    flow = micro_flow()
    flow._transport_target_classes = (O,)
    speed = distance = 0.
    latest = scene = None
    opened = closed = started = None
    pulse_ms = 0
    delivered_side = False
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
            if capture // period_ms % 2:
                outside = near(ms, (K, B), inside=False, enclosed=False, capture_ms=capture)
                latest = replace(latest, targets=latest.targets + outside.targets)
        # A new main result arrives between near frames, after the pulse starts.
        # Polls must keep progressing while the near observation is unchanged.
        if started is not None and flow._near_adjust_phase == "move" and not delivered_side:
            capture = ms - delay_ms
            scene = replace(snapshot(2, capture * 1_000_000,
                observation(2, capture * 1_000_000, GroundPoint(155, 0), target_class=O),
                observation(2, capture * 1_000_000, GroundPoint(206.96, -34.66), target_class=K)),
                result_timestamp_ns=ms * 1_000_000, timing=None)
            delivered_side = True
        d = flow.step(ms * 1_000_000, perception=scene, near_observation=latest,
                      heading_rad=0., cumulative_distance_m=distance,
                      left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        if d.state is MatchState.NEAR_CARGO_ADJUST:
            started = started or ms
            if d.gripper_posture is GripperPosture.OPEN:
                opened = opened or ms
            elif opened is not None:
                closed = closed or ms
            if d.linear_velocity_m_s:
                assert d.linear_velocity_m_s == .1
                pulse_ms += poll_ms
        elif started is not None:
            assert d.state is MatchState.TRANSPORT_ALIGN_RED_ZONE, d.reason
            assert flow._transport_target_classes == (O,)
            assert d.gripper_posture is GripperPosture.CLOSED
            assert ms - started < 3000
            break
        speed = d.linear_velocity_m_s
    else:
        pytest.fail(f"Orange did not complete bounded regrip: {d.reason}")
    assert delivered_side and opened is not None and closed is not None
    assert pulse_ms == pytest.approx(300, abs=poll_ms)


@pytest.mark.parametrize("source", ["main_core", "near_cargo", "near_half", "danger"])
def test_orange_regrip_uses_actual_near_black_and_main_danger(source):
    flow = micro_flow()
    flow._transport_target_classes = (O,)
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase = "move"
    flow._near_adjust_distance_m = .03
    flow._near_adjust_move_until_ns = 1_200_000_000
    flow._near_adjust_phase_ns = 900_000_000
    flow._near_adjust_deadline_ns = 3_000_000_000
    flow._near_adjust_heading_rad = 0.
    flow._near_adjust_observation = half_observation(900, (), O, capture_ms=600)
    scene = None
    latest = None
    for ms in range(700, 1001, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        flow._record_pose_history(ms * 1_000_000, 0., 0.)
    if source in {"main_core", "danger"}:
        scene = snapshot(1, 1_000_000_000,
            observation(1, 1_000_000_000, GroundPoint(165, 0), target_class=K if source == "main_core" else B))
    elif source == "near_cargo":
        latest = near(1000, (O, K), capture_ms=800)
    else:
        latest = half_observation(1000, (), O, capture_ms=800)
        black = half_observation(1000, (), K, capture_ms=800).targets[0]
        black = replace(black, closed_overlap_fraction=.2)
        latest = replace(latest, targets=(*latest.targets, black))
    d = flow.step(1_000_000_000, perception=scene, near_observation=latest,
                  heading_rad=0., cumulative_distance_m=0.)
    if source == "main_core":
        assert d.state is MatchState.NEAR_CARGO_ADJUST, d.reason
        assert d.linear_velocity_m_s == .1
    elif source == "near_half":
        assert d.state is MatchState.NEAR_CARGO_ADJUST, d.reason
        assert flow._near_adjust_distance_m < 0
        assert d.linear_velocity_m_s == 0
    else:
        assert d.state is MatchState.MISGRASP_OPEN, d.reason
        assert d.linear_velocity_m_s == 0
