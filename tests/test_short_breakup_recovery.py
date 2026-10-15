"""Blocked half-clamp recovery reaches a checked short push under slow perception."""
from __future__ import annotations

from dataclasses import replace

import pytest
import yaml

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import GroundPoint
from test_gripper_width_sequence import motion_sample
from test_half_clamped_cargo import flow_with_half
from test_match import observation, snapshot
from test_near_gripper_control import B


@pytest.mark.parametrize('profile', ['match', 'match_nb', 'cc', 'strategy', 'example'])
def test_profiles_use_ten_mm_minimum_retreat(profile):
    assert load_runtime_config(f'configs/runtime.{profile}.yaml').match.breakup_retreat_clearance_mm == 10


def test_omitted_retreat_minimum_uses_ten_mm_default(tmp_path):
    from pathlib import Path

    raw = yaml.safe_load(Path('configs/runtime.match.yaml').read_text())
    del raw['match']['breakup_retreat_clearance_mm']
    path = tmp_path / 'runtime.yaml'
    path.write_text(yaml.safe_dump(raw))
    assert load_runtime_config(path).match.breakup_retreat_clearance_mm == 10


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('phase', ['open', 'move'])
def test_blue_blocked_half_clamp_releases_backs_up_and_starts_short_push(
        poll_ms, delay_ms, period_ms, phase):
    flow = flow_with_half()
    production = load_runtime_config('configs/runtime.match.yaml').match
    flow.config = replace(flow.config, breakup_confirmation_frames=1,
                          misgrasp_backup_distance_m=.15,
                          misgrasp_breakup_forward_distance_m=.2,
                          misgrasp_breakup_backward_distance_m=.04,
                          breakup_retreat_clearance_mm=production.breakup_retreat_clearance_mm,
                          breakup_no_plan_reobserve_ms=production.breakup_no_plan_reobserve_ms)
    flow.state = MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase = phase
    flow._near_adjust_phase_ns = 0
    flow._near_adjust_heading_rad = 0
    flow._near_adjust_distance_m = .03
    flow._near_adjust_move_until_ns = 10_000_000_000
    flow._near_adjust_deadline_ns = 10_000_000_000
    start_ms = 100 + delay_ms
    for ms in range(0, start_ms+1, poll_ms):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000, count=10000))
        flow._record_pose_history(ms*1_000_000, 0, 0)
    capture = 100_000_000
    latest = replace(snapshot(1, capture,
        observation(1, capture, GroundPoint(120, 0)),
        observation(1, capture, GroundPoint(190, 0), target_class=B, box_x=40)),
        result_timestamp_ns=start_ms*1_000_000, timing=None)
    last = flow.step(start_ms*1_000_000, perception=latest, heading_rad=0,
                     cumulative_distance_m=0, left_speed_feedback_m_s=0,
                     right_speed_feedback_m_s=0)
    assert last.state is MatchState.MISGRASP_OPEN
    assert 'path_blocked:blue_arm_sweep' in last.reason
    assert 'breakup_requested=True' in last.reason
    assert last.linear_velocity_m_s == 0

    queued = []
    distance = 0.0
    states = {last.state}
    for ms in range(start_ms+poll_ms, start_ms+6000, poll_ms):
        now = ms*1_000_000
        speed = last.linear_velocity_m_s
        distance += speed*poll_ms/1000
        flow.observe_grasp_motion(motion_sample(now, count=10000+round(distance*10000)))
        if ms % period_ms == 0:
            frame = ms//period_ms + 2
            members = [observation(frame, now, GroundPoint(120-distance*1000, 0)),
                       observation(frame, now, GroundPoint(190-distance*1000, 0),
                                   target_class=B, box_x=40)]
            # Unrelated scene flicker must not replace the released core.
            if frame % 2:
                members.append(observation(frame, now, GroundPoint(600, 300), box_x=80))
            queued.append((ms+delay_ms, snapshot(frame, now, *members)))
        while queued and queued[0][0] <= ms:
            _, latest = queued.pop(0)
            latest = replace(latest, result_timestamp_ns=now, timing=None)
        last = flow.step(now, perception=latest, heading_rad=0,
                         cumulative_distance_m=distance,
                         left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        states.add(last.state)
        if last.state is MatchState.BREAKUP_FORWARD and last.linear_velocity_m_s > 0:
            assert last.gripper_posture is GripperPosture.CLOSED
            assert flow._breakup_plan.backward_distance_mm == 40
            break
    else:
        pytest.fail(f'{last}; {flow.cluster_diagnostic(now)}')
    assert {MatchState.MISGRASP_BACKUP, MatchState.MISGRASP_SETTLE,
            MatchState.BREAKUP_SETTLE, MatchState.BREAKUP_FORWARD} <= states
