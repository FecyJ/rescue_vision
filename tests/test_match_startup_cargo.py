"""PA11 放行后的开场不能被准备期爪内投影抢占。"""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchPreflight, MatchState
from rescue_vision.app import match_runtime
from rescue_vision.config import MatchOpeningTurn
from rescue_vision.mission import SafetySignals
from noncontact_support import MotionPlant
from test_match import make_sequence, runtime_config
from test_match_near_field import _sequence
from test_near_gripper_control import B, G, O, near


@pytest.mark.parametrize("state", [
    MatchState.STARTUP_TURN_RIGHT, MatchState.STARTUP_TURN_SETTLE,
    MatchState.STARTUP_FORWARD, MatchState.STARTUP_FORWARD_SETTLE,
    MatchState.OPENING_SEQUENCE, MatchState.OPENING_SETTLE,
    MatchState.NB_OPENING_SEQUENCE, MatchState.NB_OPENING_GRIPPER_OPEN,
])
def test_opening_does_not_release_reconcile_or_adjust_near_cargo(state) -> None:
    flow = _sequence()
    flow.state = state
    flow._latest_near_observation = near(500, (B, O))
    assert flow._near_cargo_conflict(500_000_000) is None
    assert flow._maybe_adjust_half_clamped(500_000_000) is None
    assert flow._transport_target_classes == ()
    assert "check_phase=disabled_during_opening" in flow.near_cargo_diagnostic(500_000_000)
    flow._latest_near_observation = near(510, (G,))
    assert flow._near_cargo_conflict(510_000_000) is None
    assert flow._transport_target_classes == ()
    assert not flow._near_cargo_route_changed


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_pa11_launch_runs_opening_with_slow_near_frames_and_flicker(
    monkeypatch, poll_ms, delay_ms, period_ms,
) -> None:
    flow = make_sequence(config=runtime_config(
        opening_actions=(MatchOpeningTurn(-0.3, 0.5, 0.05),),
    ))
    flow.preflight(0, MatchPreflight(True, True, True, True, True, True))
    monkeypatch.setattr(match_runtime.time, "monotonic_ns", lambda: 1_000_000_000)
    released_ns = match_runtime._wait_for_start_request(
        service=lambda: None, should_stop=lambda: False, start_request=lambda: 0,
    )
    assert released_ns == 1_000_000_000
    flow.start(released_ns)
    assert flow._near_gripper_closed_floor_ns > released_ns
    plant = MotionPlant(flow, heading=0, dt=poll_ms / 1000)
    original_step = flow.step
    latest = near(990, (B, O), capture_ms=800)
    next_result_ms = 1000 + delay_ms
    result_count = 0

    def step(timestamp_ns, **kwargs):
        nonlocal latest, next_result_ms, result_count
        now_ms = timestamp_ns // 1_000_000
        if now_ms >= next_result_ms:
            result_count += 1
            latest = near(now_ms, (B, O) if result_count % 2 else (G,),
                          capture_ms=now_ms - delay_ms)
            next_result_ms += period_ms
        return original_step(timestamp_ns, near_observation=latest, **kwargs)

    monkeypatch.setattr(flow, "step", step)
    for _ in range(5000 // poll_ms):
        decision = plant.tick()
        assert decision.gripper_posture is GripperPosture.CLOSED, decision.reason
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.MISGRASP_BACKUP,
                                      MatchState.NEAR_CARGO_ADJUST}, decision.reason
        assert flow._transport_target_classes == ()
        if decision.state is MatchState.SEARCH_CLUSTER:
            break
    else:
        pytest.fail(f"开场未在有界时间内完成：{decision.reason}")
    moving = [d for d in plant.records if d.angular_velocity_rad_s != 0]
    assert moving and moving[0].timestamp_ns - released_ns <= 100_000_000
    assert result_count >= 2  # 包含慢帧和外围类别闪烁，重复轮询也完成真实转角。


def test_prelaunch_capture_is_rejected_after_opening_but_new_danger_still_releases() -> None:
    flow = _sequence()
    flow.state = MatchState.BOOT
    flow.preflight(0, MatchPreflight(True, True, True, True, True, True))
    flow.start(1_000_000_000)
    flow.state = MatchState.SEARCH_CLUSTER
    floor_ns = flow._near_gripper_closed_floor_ns
    assert floor_ns is not None and floor_ns > 1_000_000_000
    now_ms = floor_ns // 1_000_000 + 20
    flow._latest_near_observation = near(now_ms, (B, O), capture_ms=990)
    assert flow._near_cargo_conflict(now_ms * 1_000_000) is None
    flow._latest_near_observation = near(now_ms, (B,))
    assert flow._near_cargo_conflict(now_ms * 1_000_000) == "near_cargo_blue_danger"


def test_opening_still_honors_explicit_stop() -> None:
    flow = _sequence()
    flow.state = MatchState.BOOT
    flow.preflight(0, MatchPreflight(True, True, True, True, True, True))
    flow.start(1_000_000_000)
    decision = flow.step(
        1_010_000_000, perception=None, heading_rad=0, cumulative_distance_m=0,
        near_observation=near(1010, (B, O)),
        safety=SafetySignals(last_motion_timestamp_ns=1_010_000_000, external_stop_requested=True),
    )
    assert decision.state is MatchState.TERMINAL_STOP
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0


def test_opening_without_control_feedback_cannot_drive() -> None:
    flow = _sequence()
    flow.config = replace(flow.config, opening_actions=(MatchOpeningTurn(-0.3, 0.5, 0),))
    flow.state = MatchState.BOOT
    flow.preflight(0, MatchPreflight(True, True, True, True, True, True))
    flow.start(1_000_000_000)
    decision = flow.step(
        1_010_000_000, perception=None, heading_rad=None, cumulative_distance_m=None,
        near_observation=near(1010, (B, O)),
    )
    assert decision.state is MatchState.OPENING_SEQUENCE
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert decision.gripper_posture is GripperPosture.CLOSED
