"""October 3: delayed actuation must not turn once, overshoot, and turn again."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import math

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState
from rescue_vision.app.match import MatchState
from rescue_vision.perception.types import TargetClass
from rescue_vision.motion.relative_action import RelativeActionProfile
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample
from test_match_near_field import _sequence, _preparation
from test_near_field_grasp import selector, target


def run_alignment(poll_ms: int, frame_ms: int, delay_ms: int, direction: int,
                  failure: str | None = None):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    pickup = flow._near_field_pickup
    pickup.kp, pickup.max_angular = 5.0, 2.0
    pickup.alignment_motion_profile = RelativeActionProfile(
        angular_deceleration_rad_s2=1.5, fine_angular_velocity_rad_s=0.1,
        command_wait_s=0.04, execution_response_s=0.08)
    pickup.stationary_confirm_ns = 30_000_000
    pickup.motion_evidence.max_gyro_rad_s = 0.06
    pickup.motion_evidence.exit_gyro_rad_s = 0.12
    pickup.motion_evidence.encoder_tolerance_counts = 40
    flow._near_field_grasp_config = replace(flow._near_field_grasp_config,
                                            alignment_timeout_ms=1200)
    pickup.alignment_timeout_ns = 1_200_000_000
    planner = selector()
    fixed_x, fixed_y = 300.0, direction * 250.0
    plan = planner.select((target(x=fixed_x, y=fixed_y, timestamp=100_000_000),)).plan
    assert plan is not None and plan.alignment_angle_rad * direction > 0
    for ms in range(0, 201, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    latest = replace(_preparation(plan, timestamp_ns=100_000_000),
                     prepared_timestamp_ns=200_000_000)
    angle, omega, applied = 0.0, 0.0, 0.0
    actuator = deque()
    planning = deque()
    finished_angle = None
    stopped_angle = None
    minimum_seen = False
    for ms in range(200, 7000, poll_ms):
        now_ns = ms * 1_000_000
        dt = poll_ms / 1000
        while actuator and actuator[0][0] <= ms:
            _, applied = actuator.popleft()
        # The configured motor floor is 10 mm/s per wheel. Commands below
        # that floor do not create physical turn progress in this fixture.
        if abs(applied) * 0.235 / 2 < 0.01:
            applied = 0.0
        slope = 4.0 if abs(applied) < abs(omega) else 34.0
        omega += max(-slope * dt, min(slope * dt, applied - omega))
        angle += omega * dt
        flow._latest_heading_rad = angle
        if ms % 10 == 0:
            flags = (SensorFlags(0) if failure == 'invalid_telemetry'
                     and pickup._alignment_finished else None)
            count = round(abs(angle) * 7000)
            if failure == 'moving' and pickup._alignment_finished:
                count += ms * 20
            flow.observe_grasp_motion(motion_sample(now_ns,
                count=count, gyro=round(omega * 1e6), flags=flags))
        if (ms % frame_ms == 0 and pickup._alignment_finished
                and flow.near_field_observation_window_open(now_ns)):
            # Freeze physical target in the capture pose. An unrelated target
            # flickers and changes ID; it cannot clear the core's progress.
            x = math.cos(angle) * fixed_x + math.sin(angle) * fixed_y
            y = -math.sin(angle) * fixed_x + math.cos(angle) * fixed_y
            capture_ns = 100_000_000 if failure == 'old_frame' else now_ns
            members = (target(x=x, y=y, timestamp=capture_ns, frame=ms),)
            if failure == 'danger':
                members += (target(i=99, x=x - 60, y=y,
                    cls=TargetClass.BLUE_DANGER, timestamp=capture_ns, frame=ms),)
            selection = planner.select(members)
            if failure != 'danger':
                assert selection.plan is not None
            prepared = replace(_preparation(selection.plan, timestamp_ns=capture_ns),
                selection=selection, targets=members,
                checked_member_ids=pickup.locked_ids,
                prepared_timestamp_ns=(ms + delay_ms) * 1_000_000)
            if (ms // frame_ms) % 2:
                peripheral = replace(target(i=ms, x=700, y=-400,
                    timestamp=now_ns, frame=ms), selectable=False)
                prepared = replace(prepared, targets=prepared.targets + (peripheral,))
            planning.append((ms + delay_ms, prepared))
        while planning and planning[0][0] <= ms:
            _, latest = planning.popleft()
        decision = flow._step_near_field_grasp(now_ns, 0.0, latest, True)
        if failure:
            assert pickup.state is not GripperWidthPickupState.OPENING
            assert decision.linear_velocity_m_s == 0
            if decision.state is not MatchState.TRANSPORT_NEAR_FIELD_GRASP:
                assert ms < 4500, (ms, decision.reason)
                assert pickup.active_plan is None
                return flow, ms
        assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, (ms, decision.reason)
        requested = decision.angular_velocity_rad_s
        if requested:
            floor = decision.min_wheel_velocity_m_s or 0.0
            requested = math.copysign(max(abs(requested), 2 * floor / 0.235), requested)
            if floor == pickup.fine_alignment_min_wheel_velocity_m_s:
                minimum_seen = True
        actuator.append((ms + 120, requested))
        if pickup._alignment_finished and finished_angle is None:
            finished_angle = angle
        if (finished_angle is not None and stopped_angle is None
                and abs(omega) < 0.001):
            stopped_angle = angle
        if decision.linear_velocity_m_s > 0:
            assert ms < 3500, (ms, decision.reason)
            assert pickup._alignment_attempts == 1, (ms, decision.reason, angle)
            assert minimum_seen
            assert stopped_angle is not None
            assert abs(stopped_angle - plan.alignment_angle_rad) < 0.04
            assert pickup.active_plan is not None
            # Planning delivery is sufficient even with no camera tick.
            assert (ms - 100) % frame_ms != 0
            return flow, ms
    pytest.fail(f'No forward progress: {decision.reason}')


@pytest.mark.parametrize('poll_ms,frame_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
@pytest.mark.parametrize('direction', [-1, 1])
def test_remaining_angle_taper_advances_after_one_turn(poll_ms, frame_ms, delay_ms, direction):
    run_alignment(poll_ms, frame_ms, delay_ms, direction)


@pytest.mark.parametrize('poll_ms,frame_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
@pytest.mark.parametrize('failure', ['moving', 'invalid_telemetry', 'old_frame', 'danger'])
def test_tapered_turn_exits_without_committing_invalid_scene(poll_ms, frame_ms, delay_ms, failure):
    run_alignment(poll_ms, frame_ms, delay_ms, 1, failure)
