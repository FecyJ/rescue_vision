"""Ordinary breakup retreat configuration and encoder-controlled execution."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.config import load_runtime_config
from test_gripper_width_sequence import motion_sample
from test_match_breakup import frozen_plan, sequence


@pytest.mark.parametrize('name', ['runtime.match.yaml', 'runtime.example.yaml', 'runtime.strategy.yaml'])
def test_ordinary_retreat_profiles_use_twenty_centimeters(name):
    config = load_runtime_config(Path('configs') / name)
    assert config.match.breakup_backward_distance_m == 0.20
    if config.match.enabled:
        assert config.build_match_sequence().config.breakup_backward_distance_m == 0.20


@pytest.mark.parametrize('distance', [None, 0.13, 0.27])
def test_ordinary_retreat_loads_independent_distance(tmp_path, distance):
    raw = yaml.safe_load(Path('configs/runtime.match.yaml').read_text())
    if distance is None:
        raw['match'].pop('breakup_backward_distance_m')
    else:
        raw['match']['breakup_backward_distance_m'] = distance
    raw['match']['misgrasp_breakup_backward_distance_m'] = 0.08
    path = tmp_path / 'runtime.yaml'
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path).match
    assert config.breakup_backward_distance_m == (0.20 if distance is None else distance)
    assert config.misgrasp_breakup_backward_distance_m == 0.08
    flow = sequence()
    flow.config = config
    assert flow._breakup_segment_speed_limit(forward=False) == config.breakup_forward_speed_m_s
    flow._misgrasp_breakup_active = True
    assert flow._breakup_segment_speed_limit(forward=False) == config.misgrasp_breakup_backward_speed_m_s


@pytest.mark.parametrize('distance', [0, -0.2, True, float('nan'), float('inf')])
def test_ordinary_retreat_rejects_invalid_distance(tmp_path, distance):
    raw = yaml.safe_load(Path('configs/runtime.match.yaml').read_text())
    raw['match']['breakup_backward_distance_m'] = distance
    path = tmp_path / 'runtime.yaml'
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match='breakup_backward_distance_m'):
        load_runtime_config(path)
    with pytest.raises(ValueError, match='breakup_backward_distance_m'):
        replace(sequence().config, breakup_backward_distance_m=distance)


@pytest.mark.parametrize('poll_ms', [5, 10])
def test_ordinary_push_stops_then_retreats_twenty_centimeters_without_new_images(poll_ms):
    flow = sequence()
    frozen_plan(flow, forward=200, backward=flow.config.breakup_backward_distance_m * 1000)
    flow.state = MatchState.BREAKUP_FORWARD
    distance = 0.0
    last = None
    peak = 0.0
    retreat_base = None
    retreated = False
    for ms in range(0, 4000, poll_ms):
        now = ms * 1_000_000
        speed = 0 if last is None else last.linear_velocity_m_s
        distance += speed * poll_ms / 1000
        peak = max(peak, distance)
        flow.observe_grasp_motion(motion_sample(now, count=10000 + round(distance * 100000)))
        last = flow.step(now, perception=None, heading_rad=0, cumulative_distance_m=distance,
                         left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert last.gripper_posture is GripperPosture.CLOSED
        if flow.state is MatchState.BREAKUP_BACKWARD:
            if retreat_base is None:
                retreat_base = distance
                assert speed == 0
            retreated |= last.linear_velocity_m_s < 0
        if flow.state is MatchState.SEARCH_CLUSTER:
            break
    assert retreated
    assert ms < 4000
    assert last.state is MatchState.SEARCH_CLUSTER
    assert peak >= 0.199
    assert retreat_base - distance == pytest.approx(0.20, abs=0.002)
    assert flow._breakup_actual_backward_mm == pytest.approx(200, abs=2)
    assert len(flow._breakup_attempts) == 1
