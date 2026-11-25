from __future__ import annotations

import math
from dataclasses import replace

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.mission import SafetySignals
from rescue_vision.motion.collision import CollisionEvidence
from rescue_vision.perception import TargetClass
from test_match import make_sequence, observation, snapshot, start_sequence


def collide(seq, timestamp_ns):
    seq.observe_collision(CollisionEvidence(timestamp_ns, "right", .46, -.105, .12, .05))


@pytest.mark.parametrize("dt,latency,interval", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("arrived_before_collision", [False, True])
def test_retreat_without_new_image_resumes_original_delivery_goal(dt, latency, interval, arrived_before_collision):
    seq = make_sequence(initial_field_position=FieldPoint(0, 0))
    start_sequence(seq)
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = "forward_d2_line"
    seq._d2_line_start_position = FieldPoint(0, 0)
    seq._d2_line_heading_rad = 0.0
    seq._transport_forward_base_distance_m = 0.0
    seq._transport_forward_distance_m = .5
    plant = MotionPlant(seq, dt=dt, latency_s=latency, frame_interval_s=interval,
        perception=lambda f, stamp, pose: snapshot(f, stamp, *(
            (observation(f, stamp, GroundPoint(800, 600)),) if f % 2 else ())))
    plant.distance = 1.0  # The shared telemetry fixture uses counts as sequence IDs.
    original = plant.tick()
    assert original.linear_velocity_m_s > 0
    goal = seq._noncontact_controller
    goal._braking_latched = arrived_before_collision
    collide(seq, plant.time_ns)
    first = plant.tick()
    assert first.state is MatchState.COLLISION_RETREAT
    assert first.linear_velocity_m_s <= -.4  # Immediate substantial reverse request, within braking limits.
    assert first.gripper_posture is GripperPosture.CLOSED
    assert seq.carried_target_count == 1
    # No new image is needed for recovery or the original action's return.
    plant.perception = None
    plant.pending.clear()
    done = plant.until(lambda d: "collision_retreat_complete" in d.reason, seconds=1.8)
    assert done.state is MatchState.TRANSPORT_FORWARD
    assert seq._noncontact_controller is goal
    assert plant.distance < .85  # Actually clear the old 100 mm retreat range before resuming.
    assert seq.carried_target_count == 1
    forward = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=.1)
    assert forward.state is MatchState.TRANSPORT_FORWARD
    assert seq._transport_forward_distance_m == .5
    assert seq._transport_count == 0


@pytest.mark.parametrize("phase", ["forward_final_closed", "forward_final_open"])
def test_d2_ramp_never_enters_collision_recovery(phase):
    seq = make_sequence(initial_field_position=FieldPoint(-130, 815))
    start_sequence(seq)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = phase
    assert seq.collision_ramp_exempt
    collide(seq, 1_000_000_000)
    assert seq._collision_pending is None
    plant = MotionPlant(seq, heading=math.pi/2)
    first = plant.tick()
    assert first.linear_velocity_m_s > 0
    assert first.state is MatchState.TRANSPORT_FORWARD
    seq.state = MatchState.RETURN_BACKUP
    assert not seq.collision_ramp_exempt
    assert seq.collision_detection_enabled


@pytest.mark.parametrize("reason", ["timeout", "danger", "boundary", "old_event", "old_telemetry", "stop"])
def test_recovery_rejects_risk_and_cannot_wait_forever(reason):
    seq = make_sequence(initial_field_position=FieldPoint(-1240, 0) if reason == "boundary" else FieldPoint(0, 0))
    start_sequence(seq)
    seq.state = MatchState.SEARCH_CLUSTER
    now = 1_000_000_000
    if reason == "old_telemetry":
        from test_gripper_width_sequence import motion_sample
        seq.observe_grasp_motion(motion_sample(now - 300_000_000))
    else:
        from test_gripper_width_sequence import motion_sample
        seq.observe_grasp_motion(motion_sample(now))
    collide(seq, now - 300_000_000 if reason == "old_event" else now)
    scene = (snapshot(1, now, replace(observation(1, now, GroundPoint(-200, 0)),
             target_class=TargetClass.BLUE_DANGER, model_target_class=TargetClass.BLUE_DANGER))
             if reason == "danger" else None)
    decision = seq.step(now, perception=scene, heading_rad=0., cumulative_distance_m=0.,
        left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.,
        safety=SafetySignals(last_motion_timestamp_ns=now, external_stop_requested=True)
            if reason == "stop" else None)
    if reason == "boundary":
        assert decision.linear_velocity_m_s == 0
        assert decision.soft_brake
        assert "path_blocked" in decision.reason
        assert seq.state is not MatchState.COLLISION_RETREAT
    elif reason == "stop":
        assert decision.state is MatchState.TERMINAL_STOP
    elif reason == "old_event":
        assert decision.state is MatchState.SEARCH_CLUSTER
    elif reason == "old_telemetry":
        assert decision.linear_velocity_m_s == 0
    else:
        assert decision.linear_velocity_m_s < 0
        decision = seq.step(now + 1_900_000_000, perception=None, heading_rad=0., cumulative_distance_m=0.)
        assert decision.state is not MatchState.COLLISION_RETREAT
        assert decision.soft_brake
        # Same region reappearing does not reactivate the old collision event.
        assert seq._collision_pending is None
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.gripper_angles_deg is None


@pytest.mark.parametrize("posture,angles", [
    (GripperPosture.OPEN, None), (GripperPosture.TRANSPORT, None),
    (GripperPosture.OPEN, (25., 155.)), (GripperPosture.TRANSPORT, (25., 155.)),
])
def test_collision_retreat_closes_instead_of_reusing_old_opening(posture, angles, monkeypatch):
    seq = make_sequence()
    start_sequence(seq)
    seq.state = MatchState.SEARCH_CLUSTER
    plant = MotionPlant(seq)
    plant.distance = 1.0
    with monkeypatch.context() as previous_task:
        previous_task.setattr(seq, "_step_actions", lambda stamp, **kwargs:
            seq._decision(stamp, .2, 0., "previous_task_opening", posture=posture,
                          gripper_angles_deg=angles))
        previous = seq.step(900_000_000, perception=None, heading_rad=0., cumulative_distance_m=plant.distance)
    assert previous.gripper_posture is posture
    collide(seq, plant.time_ns)
    decision = plant.tick()
    assert decision.linear_velocity_m_s < 0
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.gripper_angles_deg is None
    assert seq._near_gripper_command_closed
    done = plant.until(lambda d: "collision_retreat_complete" in d.reason, seconds=1.8)
    assert done.state is MatchState.SEARCH_CLUSTER
    assert all(d.gripper_posture is GripperPosture.CLOSED and d.gripper_angles_deg is None
               for d in plant.records)


@pytest.mark.parametrize("was_stopping", [False, True])
def test_committed_pickup_rebases_after_retreat_without_moving_its_endpoint(was_stopping):
    from test_gripper_width_sequence import sequence, selector, target, start
    from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState

    pickup = sequence()
    plan = selector().select((target(1, y=0),)).plan
    assert plan is not None
    start(pickup, plan)
    endpoint = pickup._distance_start + plan.forward_distance_mm / 1000
    if was_stopping:
        pickup.state = GripperWidthPickupState.STOPPING
    pickup.resume_after_retreat(700_000_000, -.1)
    assert pickup.active_plan.member_ids == plan.member_ids
    assert pickup._distance_start + pickup.active_plan.forward_distance_mm / 1000 == pytest.approx(endpoint)
    decision = pickup.step(700_000_001, None, cumulative_distance_m=-.1)
    assert decision.state is GripperWidthPickupState.FORWARD
    assert decision.linear_velocity_m_s > 0


def test_new_blue_observation_does_not_interrupt_active_collision_retreat():
    from test_gripper_width_sequence import motion_sample
    seq = make_sequence()
    start_sequence(seq)
    seq.state = MatchState.SEARCH_CLUSTER
    seq.observe_grasp_motion(motion_sample(1_000_000_000))
    collide(seq, 1_000_000_000)
    first = seq.step(1_000_000_000, perception=None, heading_rad=0., cumulative_distance_m=0.,
        left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert first.linear_velocity_m_s < 0
    now = 1_010_000_000
    danger = replace(observation(1, now, GroundPoint(-200, 0)),
        target_class=TargetClass.BLUE_DANGER, model_target_class=TargetClass.BLUE_DANGER)
    seq.observe_grasp_motion(motion_sample(now))
    continuing = seq.step(now, perception=snapshot(1, now, danger), heading_rad=0., cumulative_distance_m=0.,
        left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert continuing.linear_velocity_m_s < 0 and not continuing.soft_brake
    assert seq.state is MatchState.COLLISION_RETREAT
