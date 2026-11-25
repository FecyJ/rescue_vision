"""18:00/18:43: leave the actual safe-zone overlap after delivery."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_field_grasp import NearFieldHandoffPrior
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from test_gripper_width_sequence import motion_sample
from test_match import field_to_ground, observation, snapshot
from test_match_near_field import _preparation, _sequence
from test_near_field_grasp import BLACK, selector, target
from test_near_gripper_control import near


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_static_block_during_supplementary_pickup_delivers_current_cargo(poll_ms, delay_ms, period_ms):
    runtime = load_runtime_config("configs/runtime.match.yaml")
    seq = _sequence(transports=1, config=replace(runtime.match, green_max_age_ms=1200),
                    max_observation_age_ms=1200)
    seq._started = True
    seq._fallback_field_position = FieldPoint(0, -900)
    heading = -math.pi / 2
    seq._latest_heading_rad = heading
    seq._transport_target_classes = (BLACK,)
    seq._cargo_capture_floor_ns = 0
    seq._begin_greedy_scan(0)
    seq._greedy_progress_rad = 3.058
    point = GroundPoint(200, 0)
    handoff_ms = period_ms - 100
    for ms in range(0, handoff_ms, 10):
        now = ms * 1_000_000
        seq.observe_grasp_motion(motion_sample(now))
        seq._record_pose_history(now, heading, 0.0)
    seq._begin_near_field_grasp(handoff_ms * 1_000_000,
                               handoff_prior=NearFieldHandoffPrior(BLACK, point, 22))

    capture_ns = period_ms * 1_000_000
    publish_ms = period_ms + delay_ms
    ready_ms = publish_ms + 20
    member = target(22, x=point.x, cls=BLACK, timestamp=capture_ns, frame=1)
    scene = replace(snapshot(1, capture_ns, member.observation),
                    result_timestamp_ns=publish_ms * 1_000_000, timing=None)
    plan = selector().select((member,), policy=seq.near_field_policy).plan
    assert plan is not None
    plan = replace(plan, forward_distance_mm=240)
    preparation = replace(_preparation(plan, session_id=seq.near_field_session_id, timestamp_ns=capture_ns),
                          result_timestamp_ns=scene.result_timestamp_ns, prepared_timestamp_ns=ready_ms * 1_000_000)
    for ms in range(handoff_ms, ready_ms + poll_ms, poll_ms):
        now = ms * 1_000_000
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now))
        latest = scene if ms >= publish_ms else None
        if ms == publish_ms:
            assert seq.grasp_scene_capture_valid(scene, now)
            seq.record_grasp_planning_submission(scene, now)
        ready = ms == ready_ms
        clear = seq.near_field_plan_path_clear(plan, heading) if ready else None
        decision = seq.step(now, perception=latest, near_observation=near(ms, (BLACK,)),
                            heading_rad=heading, cumulative_distance_m=0.0,
                            left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0,
                            near_field_preparation=preparation if ready else None,
                            near_field_path_clear=clear)
        if not ready:
            assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, decision.reason
    assert clear is False
    assert decision.reason == "greedy_return:static_path_blocked"
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.soft_brake
    assert seq.grasp_task is None
    assert seq.carried_target_classes == (BLACK,)
    assert not seq._can_greedy_pickup()

    def reappearing_target(frame, stamp, pose):
        candidate = observation(frame, stamp, field_to_ground(pose, FieldPoint(0, -1100)), target_class=BLACK)
        nearby = (observation(frame, stamp, GroundPoint(500, 350)),) if frame % 2 else ()
        return snapshot(frame, stamp, candidate, *nearby)

    plant = MotionPlant(seq, heading=heading, dt=poll_ms / 1000, latency_s=delay_ms / 1000,
                        frame_interval_s=period_ms / 1000, perception=reappearing_target)
    plant.time_ns = now
    plant.next_capture_ns = now
    plant.frame = 1
    for _ in range(6000 // poll_ms):
        seq._latest_near_observation = near(plant.time_ns // 1_000_000, (BLACK,))
        moved = plant.tick()
        assert moved.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD}
        if moved.linear_velocity_m_s > 0.1:
            break
    else:
        pytest.fail(f"D1 delivery did not move: {moved.reason}")
    assert plant.latest is not None
    assert seq.carried_target_classes == (BLACK,)

    seq._finish_safe_zone_exit(plant.time_ns)
    seq._transport_target_classes = (BLACK,)
    assert seq._can_greedy_pickup()


@pytest.mark.parametrize("dt,delay,period", [(0.005, 0.3, 0.25), (0.01, 0.6, 0.4)])
@pytest.mark.parametrize("position,heading", [
    (FieldPoint(-152.84, 898.29), 1.08045),
    (FieldPoint(-165, -900), -1.08),
])
def test_static_block_after_first_delivery_moves_without_manual_nudge(dt, delay, period, position, heading):
    seq = _sequence(transports=1, config=load_runtime_config("configs/runtime.match.yaml").match)
    seq._started = True
    seq._fallback_field_position = position
    seq._latest_heading_rad = heading
    seq._latest_cumulative_distance_m = 0.
    seq._adopt_grasp_task(0, track_id=1, target_class=observation(1, 0, GroundPoint(300, 0)).target_class,
        point=GroundPoint(300, 0), field=FieldPoint(200, 600))
    assert seq._near_field_segment_clear(heading, 0.) is True
    assert seq._near_field_segment_clear(heading, 0.2) is False
    failed = seq._return_to_near_field_search(100_000_000, "static_path_blocked")
    assert failed.state is MatchState.RELOCATE_FORWARD
    assert seq.grasp_task is None
    assert not seq._near_field_failures

    # Main-camera targets continue arriving while the measured escape runs.
    # Their field locations and IDs must not cause another stationary handoff.
    def scene(frame, capture_ns, pose):
        point = field_to_ground(pose, FieldPoint(-140, position.y))
        return snapshot(frame, capture_ns, observation(frame, capture_ns, point))

    plant = MotionPlant(seq, heading=heading, dt=dt, latency_s=delay,
        frame_interval_s=period, perception=scene)
    moving = plant.until(lambda d: d.linear_velocity_m_s > 0.05, seconds=5)
    assert moving.state is MatchState.RELOCATE_FORWARD
    assert seq._transport_count == 1
    plant.until(lambda d: d.state is MatchState.SEARCH_CLUSTER, seconds=10)
    assert math.hypot(seq.estimated_field_position.x, seq.estimated_field_position.y) < 50


def test_static_target_route_block_at_legal_origin_still_reselects():
    seq = _sequence(transports=1)
    seq._latest_heading_rad = 0.
    seq._latest_cumulative_distance_m = 0.
    decision = seq._return_to_near_field_search(100_000_000, "static_path_blocked")
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.angular_velocity_rad_s != 0
    assert seq._near_field_failures == []


def test_existing_overlap_does_not_allow_a_route_that_deepens_it():
    seq = _sequence(transports=1)
    seq._fallback_field_position = FieldPoint(-152.84, 898.29)
    seq._latest_heading_rad = math.pi / 2
    assert seq._relocation_path_clear(0, math.pi / 2, 0.3) is False
    assert seq._relocation_path_clear(0, -math.pi / 2, 0.3) is True
