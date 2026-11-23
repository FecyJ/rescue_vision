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
@pytest.mark.parametrize("crosses_boundary", [False, True])
def test_delayed_grasp_checks_actual_safe_zone_boundary(
    poll_ms, frame_ms, delay_ms, crosses_boundary,
):
    flow = _sequence(transports=1, max_observation_age_ms=1000, config=runtime_config(
        safe_zone_path_margin_mm=170, green_max_age_ms=1000,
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
    if crosses_boundary:
        plan = replace(plan, forward_distance_mm=470)
    assert flow._safe_zone_path_blocked(heading, plan.forward_distance_mm / 1000) is True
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
    if crosses_boundary:
        assert clear is False
        assert "reason=static_path_blocked" in flow.near_field_last_failure_diagnostic
        assert decision.state is MatchState.RELOCATE_FORWARD
        assert decision.linear_velocity_m_s == 0 and decision.gripper_angles_deg is None
    else:
        assert clear is True
        assert decision.reason.startswith("near_field_opening:"), decision.reason
        assert decision.gripper_angles_deg is not None


def test_approach_allows_handoff_path_that_only_enters_zone_margin():
    flow = _sequence(transports=1, config=runtime_config(safe_zone_path_margin_mm=170))
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER
    orange = observation(1, 0, GroundPoint(1450, 350), target_class=TargetClass.ORANGE_INJURED)
    decision = flow.step(0, perception=snapshot(1, 0, orange),
                         heading_rad=-math.pi / 2, cumulative_distance_m=0.0)
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert "orange_injured,accepted" in flow.approach_seed_diagnostic(0)


def test_black_supplementary_grasp_from_2132_log_stops_before_blue_zone():
    flow = _sequence(transports=4, config=runtime_config(safe_zone_path_margin_mm=100))
    flow._fallback_field_position = FieldPoint(226.99, -780.15)
    heading = -1.3874
    flow._latest_heading_rad = heading
    flow._greedy_active = True
    member = target(x=391.66, cls=TargetClass.BLACK_CORE)
    plan = selector().select((member,), policy=flow.near_field_policy).plan
    assert plan is not None
    plan = replace(plan, forward_distance_mm=316.46)

    assert flow._safe_zone_path_blocked(heading, 0.31646) is True
    assert flow.near_field_plan_path_clear(plan, heading) is True


def test_field_edge_target_stays_eligible_while_vehicle_path_must_stay_in_bounds():
    flow = _sequence(transports=1, config=load_runtime_config("configs/runtime.match.yaml").match)
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER
    flow._fallback_field_position = FieldPoint(1250, 0)
    heading = math.pi / 2
    # The block is 50 mm inside the east wall. The approach seed is already in range.
    member = observation(1, 0, GroundPoint(300, -200), target_class=TargetClass.BLACK_CORE)
    flow.step(0, perception=snapshot(1, 0, member), heading_rad=heading, cumulative_distance_m=0)

    assert "black_core,accepted" in flow.approach_seed_diagnostic(0)
    assert flow._near_field_segment_clear(heading, 0.2, grasping=True) is True
    assert flow._near_field_segment_clear(0, 0.2, grasping=True) is False
