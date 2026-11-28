"""20:45: recovered cargo owns delivery; interrupted pushes cannot time the next trip."""
from __future__ import annotations

import math

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass
from test_match import make_sequence, observation, runtime_config, snapshot, start_sequence
from test_match_near_field import _sequence
from test_near_gripper_control import B, K, O, near


@pytest.mark.parametrize("dt,latency,interval", [(0.005, 0.3, 0.25), (0.01, 0.6, 0.4)])
@pytest.mark.parametrize("actual", [K, O])
def test_recovered_closed_cargo_retires_grasp_deadline_before_delivery(dt, latency, interval, actual):
    seq = _sequence(transports=1, config=runtime_config(
        action_settle_time_s=0.0, grasp_task_timeout_ms=500,
        safe_zone_d2_to_final_speed_m_s=0.55,
    ))
    seq._started = True
    seq.state = MatchState.SEARCH_CLUSTER
    seq._adopt_grasp_task(0, track_id=1, target_class=actual,
        point=GroundPoint(120, 0), field=FieldPoint(120, 0))
    old_deadline = seq.grasp_task.deadline_ns
    # The plan failed, then delayed post-close evidence reveals the real load.
    recovered = seq.step(700_000_000, perception=None,
        near_observation=near(700, (actual,), capture_ms=400),
        heading_rad=math.pi / 2, cumulative_distance_m=0.,
        left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert recovered.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert seq._transport_target_classes == (actual,)
    assert seq.grasp_task is None

    # Exercise the public control loop after D1/D2, beyond the old task budget.
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = "opening_before_final_forward"
    seq._gripper_phase_started_ns = 0
    plant = MotionPlant(seq, heading=math.pi / 2, dt=dt, latency_s=latency,
        frame_interval_s=interval, perception=_flickering_scene)
    before = seq._transport_count
    released = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=3)
    push = [d for d in plant.records if d.linear_velocity_m_s > 0]
    assert plant.records[0].timestamp_ns > old_deadline
    assert plant.records[0].linear_velocity_m_s == pytest.approx(0.55)
    deadline_ns = push[0].timestamp_ns + 1_100_000_000
    assert f"deadline_ns={deadline_ns}," in push[0].reason
    assert deadline_ns - 120_000_000 <= push[-1].timestamp_ns < deadline_ns <= released.timestamp_ns
    assert all(d.state is MatchState.TRANSPORT_FORWARD for d in push)
    assert released.gripper_posture is GripperPosture.PARALLEL
    assert seq._transport_count == before + 1


def _flickering_scene(frame, stamp, pose):
    return snapshot(frame, stamp, *(
        (observation(frame, stamp, GroundPoint(800, 600)),) if frame % 2 else ()
    ))


@pytest.mark.parametrize("dt,latency,interval", [(0.005, 0.3, 0.25), (0.01, 0.6, 0.4)])
@pytest.mark.parametrize("cancel", ["search", "misgrasp"])
@pytest.mark.parametrize("open_delay_s", [0.0, .3])
def test_interrupted_orange_push_cannot_skip_next_black_delivery(dt, latency, interval, cancel, open_delay_s):
    seq = make_sequence(config=runtime_config(
        safe_zone_d2_to_final_speed_m_s=0.55, safe_zone_d2_to_final_duration_s=1.1,
        safe_zone_d2_to_final_open_delay_s=open_delay_s,
    ))
    start_sequence(seq)
    seq._transport_target_classes = (TargetClass.ORANGE_INJURED,)
    seq._start_safe_zone_transport(100_000_000, transport_opened=False,
        posture=GripperPosture.CLOSED, reason="orange_transport")
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = "opening_before_final_forward"
    seq._gripper_phase_started_ns = 0
    plant = MotionPlant(seq, heading=math.pi / 2, dt=dt, latency_s=latency,
        frame_interval_s=interval, perception=_flickering_scene)
    first = plant.tick()
    assert first.linear_velocity_m_s == pytest.approx(0.55)
    old_deadline = seq._safe_zone_final_forward_until_ns
    before = seq._transport_count
    for _ in range(round(0.28 / dt)):
        plant.tick()
    if cancel == "search":
        seq._return_to_near_field_search(plant.time_ns, "grasp_task_deadline")
    else:
        seq._begin_misgrasp_recovery(plant.time_ns, "near_cargo_blue_danger", breakup=False)
    assert seq._transport_count == before
    assert seq._safe_zone_final_forward_until_ns is None

    # Preserve a historical deadline as in the recorded process, including a
    # restart at the same position. A new route must initialize its own timer.
    seq._safe_zone_final_forward_until_ns = old_deadline
    seq._transport_target_classes = (TargetClass.BLACK_CORE,)
    plant = MotionPlant(seq, heading=math.pi / 2, dt=dt, latency_s=latency,
        frame_interval_s=interval, perception=_flickering_scene)
    plant.time_ns = old_deadline + 18_000_000_000
    plant.next_capture_ns = plant.time_ns
    seq._start_safe_zone_transport(plant.time_ns, transport_opened=False,
        posture=GripperPosture.CLOSED, reason="black_transport")
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = "opening_before_final_forward"
    seq._gripper_phase_started_ns = 0
    released = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=3)
    push = [d for d in plant.records if d.linear_velocity_m_s > 0]
    assert plant.records[0].linear_velocity_m_s == pytest.approx(0.55)
    deadline_ns = push[0].timestamp_ns + 1_100_000_000
    assert f"deadline_ns={deadline_ns}," in push[0].reason
    assert deadline_ns - 120_000_000 <= push[-1].timestamp_ns < deadline_ns <= released.timestamp_ns
    assert seq._transport_count == before + 1
    open_ns = plant.records[0].timestamp_ns + round(open_delay_s * 1e9)
    for d in plant.records:
        if d.state is MatchState.TRANSPORT_FORWARD:
            assert d.gripper_posture is (GripperPosture.OPEN if d.timestamp_ns >= open_ns else GripperPosture.TRANSPORT)
    assert seq._delivered_supply_counts[TargetClass.ORANGE_INJURED] == 0
    assert seq._delivered_supply_counts[TargetClass.BLACK_CORE] == 1
    assert released.gripper_posture is GripperPosture.PARALLEL
    assert released.linear_velocity_m_s < 0


def test_recovered_cargo_with_blue_still_releases_instead_of_transporting():
    seq = _sequence(transports=1)
    seq._started = True
    seq.state = MatchState.SEARCH_CLUSTER
    seq._adopt_grasp_task(0, track_id=1, target_class=K,
        point=GroundPoint(120, 0), field=FieldPoint(120, 0))
    decision = seq.step(700_000_000, perception=None,
        near_observation=near(700, (K, B), capture_ms=400),
        heading_rad=0., cumulative_distance_m=0.)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert seq._transport_count == 1


def test_unfinished_grasp_without_cargo_still_exits_at_original_deadline():
    seq = make_sequence(config=runtime_config(grasp_task_timeout_ms=500))
    start_sequence(seq)
    seq._adopt_grasp_task(0, track_id=1, target_class=TargetClass.BLACK_CORE,
        point=GroundPoint(120, 0), field=FieldPoint(120, 0))
    decision = seq.step(500_000_000, perception=None,
        heading_rad=0., cumulative_distance_m=0.)
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason == "near_field_route:reselect:grasp_task_deadline"
    assert seq.grasp_task is None
    assert seq.carried_target_count == seq._transport_count == 0
