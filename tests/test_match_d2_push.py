"""D2 push keeps its configured speed with fast control and delayed perception."""
from __future__ import annotations

import math

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass
from test_match import make_sequence, observation, runtime_config, snapshot, start_sequence


@pytest.mark.parametrize("dt,latency,interval", [(.005,.3,.25), (.01,.6,.4)])
@pytest.mark.parametrize("phase", ["forward_final_closed", "forward_final_open"])
@pytest.mark.parametrize("target_class,speed", [
    (TargetClass.GREEN_SUPPLY, .5), (TargetClass.BLACK_CORE, .8),
    (TargetClass.ORANGE_INJURED, .6),
])
def test_d2_push_maintains_category_speed_then_exits_without_fine_correction(
    dt, latency, interval, phase, target_class, speed,
):
    seq = make_sequence(config=runtime_config(
        safe_zone_d2_to_final_speed_m_s=speed if target_class is not TargetClass.ORANGE_INJURED else .1,
        safe_zone_orange_d2_to_final_speed_m_s=speed if target_class is TargetClass.ORANGE_INJURED else .1,
        safe_zone_d2_to_final_max_linear_deceleration_m_s2=1.0,
        safe_zone_exit_distance_m=.3,
    ), initial_field_position=FieldPoint(-130, 815))
    start_sequence(seq)
    seq._transport_target_classes = (target_class,)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = phase
    seq._transport_forward_base_distance_m = 0.0
    seq._transport_forward_distance_m = .3

    def scene(frame, stamp, pose):
        # Unrelated targets flicker while a committed push runs independently.
        return snapshot(frame, stamp, *(
            (observation(frame, stamp, GroundPoint(800, 600)),) if frame % 2 else ()
        ))

    plant = MotionPlant(seq, heading=math.pi/2, dt=dt, latency_s=latency,
        frame_interval_s=interval, perception=scene)
    released = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=3)
    push = [d for d in plant.records if d.state is MatchState.TRANSPORT_FORWARD]
    assert any(d.linear_velocity_m_s > 0.0 for d in push)
    assert all(d.linear_velocity_m_s == 0.0 or d.linear_velocity_m_s == pytest.approx(speed) for d in push)
    assert all("phase=fine" not in d.reason and "overshoot_correction" not in d.reason for d in push)
    expected_posture = GripperPosture.OPEN if phase == "forward_final_open" else GripperPosture.CLOSED
    assert all(d.gripper_posture is expected_posture for d in push)
    assert any("constant_speed_push_braking" in d.reason for d in push)
    assert plant.records[0].linear_velocity_m_s == pytest.approx(speed)
    assert "capture_age_s=None" in plant.records[0].reason
    assert abs(plant.linear) <= seq._motion_profile.stop_wheel_speed_m_s
    assert released.gripper_posture is GripperPosture.OPEN
    assert released.linear_velocity_m_s < 0.0
    assert seq._transport_count == 1
    assert .2 <= plant.distance <= .35
