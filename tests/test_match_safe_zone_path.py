from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import pytest
import yaml

from rescue_vision.config import load_runtime_config
from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass
from test_gripper_width_sequence import motion_sample
from test_match import observation, runtime_config, snapshot
from test_match_near_field import _preparation, _sequence
from test_near_field_grasp import selector, target


@pytest.mark.parametrize("margin,blocked", [(None, True), (170, True), (0, False)])
def test_safe_zone_path_margin_loads_and_controls_vehicle_path(tmp_path, margin, blocked):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"].pop("safe_zone_path_margin_mm")
    if margin is not None:
        raw["match"]["safe_zone_path_margin_mm"] = margin
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    flow = load_runtime_config(path).build_match_sequence()
    flow._fallback_field_position = FieldPoint(0, 0)
    flow._latest_heading_rad = -math.pi / 2

    assert flow._near_field_segment_clear(-math.pi / 2, 1.0) is not blocked
    assert flow._near_field_segment_clear(-math.pi / 2, 1.13) is False
    assert not flow._ground_in_safe_zone(GroundPoint(1000, 0), 0, for_candidate=True)
    assert flow._robot_path_clearance_mm() == 210.0


@pytest.mark.parametrize("margin", [-1, True, float("inf"), "170"])
def test_safe_zone_path_margin_requires_nonnegative_finite_mm(tmp_path, margin):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"]["safe_zone_path_margin_mm"] = margin
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))

    with pytest.raises(ValueError, match="match.safe_zone_path_margin_mm"):
        load_runtime_config(path)


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
@pytest.mark.parametrize("margin_mm", [170, 80])
def test_approach_handoff_precedes_full_orange_grasp_path_check(
    poll_ms, frame_ms, delay_ms, margin_mm,
):
    flow = _sequence(transports=1, max_observation_age_ms=1000, config=runtime_config(
        safe_zone_path_margin_mm=margin_mm, green_max_age_ms=1000,
    ))
    flow._near_field_grasp_config = replace(flow._near_field_grasp_config, target_final_x_mm=162)
    flow._fallback_field_position = FieldPoint(0, -540)
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER
    heading = -math.pi / 2
    orange = TargetClass.ORANGE_INJURED
    distance = speed = 0.0
    captured = {}
    latest = None
    drove = False
    for ms in range(0, 5500, poll_ms):
        now = ms * 1_000_000
        distance += speed * poll_ms / 1000
        if ms % frame_ms == 0:
            captured[ms] = GroundPoint(575 - distance * 1000, 0)
        capture_ms = ms - delay_ms
        if capture_ms in captured:
            frame = capture_ms // frame_ms + 1
            capture = capture_ms * 1_000_000
            members = [observation(frame, capture, captured[capture_ms], target_class=orange)]
            if frame % 2 == 0:
                members.append(observation(frame, capture, GroundPoint(500, 200), box_x=50))
            latest = replace(snapshot(frame, capture, *members), result_timestamp_ns=now, timing=None)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now, count=round(distance * 100000)))
        decision = flow.step(now, perception=latest, heading_rad=heading,
                             cumulative_distance_m=distance,
                             left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        speed = decision.linear_velocity_m_s
        drove |= speed > 0.0
        if decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            break
    assert drove
    assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, (decision.reason, distance)
    assert flow.estimated_field_position.y == pytest.approx(-665, abs=5)

    orange_range = 1115 + flow.estimated_field_position.y
    capture_ms = ((ms + 100 + frame_ms - 1) // frame_ms) * frame_ms
    capture = capture_ms * 1_000_000
    frame = capture_ms // frame_ms + 1
    orange_member = target(x=orange_range, cls=orange, timestamp=capture, frame=frame)
    plan = selector().select((orange_member,), policy=flow.near_field_policy).plan
    assert plan is not None
    published_ms = capture_ms + delay_ms
    ready_ms = published_ms + 20
    prepared = replace(
        _preparation(plan, session_id=flow.near_field_session_id, timestamp_ns=capture),
        result_timestamp_ns=published_ms * 1_000_000,
        prepared_timestamp_ns=ready_ms * 1_000_000,
    )
    for stopped_ms in range(ms + poll_ms, ready_ms + poll_ms, poll_ms):
        now = stopped_ms * 1_000_000
        if stopped_ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now, count=round(distance * 100000)))
        if stopped_ms == published_ms:
            latest = replace(snapshot(frame, capture, orange_member.observation),
                             result_timestamp_ns=now, timing=None)
            assert flow.grasp_scene_capture_valid(latest, now)
            flow.record_grasp_planning_submission(latest, now)
        ready = stopped_ms == ready_ms
        clear = flow.near_field_plan_path_clear(plan, heading) if ready else None
        decision = flow.step(now, perception=latest, heading_rad=heading,
                             cumulative_distance_m=distance,
                             left_speed_feedback_m_s=0, right_speed_feedback_m_s=0,
                             near_field_preparation=prepared if ready else None,
                             near_field_path_clear=clear)
        if not ready:
            assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, decision.reason
            assert decision.gripper_angles_deg is None
    if margin_mm == 170:
        assert clear is False
        assert "reason=static_path_blocked" in flow.near_field_last_failure_diagnostic
        assert decision.state is MatchState.RELOCATE_FORWARD
        assert decision.linear_velocity_m_s == 0 and decision.gripper_angles_deg is None
    else:
        assert clear is True
        assert decision.reason.startswith("near_field_opening:"), decision.reason
        assert decision.gripper_angles_deg is not None


def test_approach_rejects_when_handoff_path_itself_enters_zone_margin():
    flow = _sequence(transports=1, config=runtime_config(safe_zone_path_margin_mm=170))
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER
    orange = observation(1, 0, GroundPoint(1450, 350), target_class=TargetClass.ORANGE_INJURED)
    decision = flow.step(0, perception=snapshot(1, 0, orange),
                         heading_rad=-math.pi / 2, cumulative_distance_m=0.0)
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.linear_velocity_m_s == 0.0
    assert "orange_injured,path_blocked" in flow.approach_seed_diagnostic(0)
