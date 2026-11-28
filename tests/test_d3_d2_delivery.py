"""D3 闭爪转向后交给 D2 推入流程，额外路线检查不得撤销已交接的动作。"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import math

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.d3_delivery import D3DeliverySession, d3_route_risk
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.config.runtime import SafeZoneD2RetryConfig
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import normalize_angle
from rescue_vision.mission import SafetySignals
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import SafeZoneColor, TargetClass, UndistortedBoundingBox
from rescue_vision.world import TeamColor
from test_d3_delivery import d3_sequence
from test_gripper_width_sequence import motion_sample
from test_match import observation, safe_zone_snapshot, snapshot
from test_near_gripper_control import near


GREEN, BLACK, ORANGE, BLUE = (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE,
                             TargetClass.ORANGE_INJURED, TargetClass.BLUE_DANGER)


def aligned_delivery(route, team=TeamColor.RED, classes=(ORANGE,)):
    seq = d3_sequence(team, classes)
    sign = -1 if team is TeamColor.BLUE else 1
    side = -1 if classes == (ORANGE,) else 1
    if route == "d3":
        point = FieldPoint(-sign * side * 630, sign * 1260)
        heading = 0.0 if sign * side > 0 else math.pi
        seq._d3_delivery = D3DeliverySession(point, heading, 1)
        seq._d3_attempted = True
    else:
        point = FieldPoint(-sign * side * 170, sign * 815)
        heading = sign * math.pi / 2
    seq._fallback_field_position = point
    seq._transport_opened = route == "d2"
    seq.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    seq._safe_zone_phase = "stopping_after_d2_heading"
    return seq, heading


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("leg", ["before_endpoint", "dogleg_midpoint", "final_endpoint"])
def test_d3_only_pauses_cargo_recovery_at_final_arrival(poll_ms, delay_ms, period_ms, leg):
    seq = d3_sequence(TeamColor.BLUE, (GREEN,))
    seq.config = replace(seq.config, suspend_near_cargo_recovery_en_route=False,
                         near_detection_max_wheel_speed_m_s=.5)
    seq._transport_count = 0
    seq._near_gripper_closed_floor_ns = 0
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = "forward_d2_line"
    endpoint = FieldPoint(630, -1260)
    midpoint = FieldPoint(630, -415) if leg == "dogleg_midpoint" else None
    seq._d3_delivery = D3DeliverySession(endpoint, math.pi, 1, approach_point=midpoint)
    target = seq._safe_zone_d2_target()
    seq._fallback_field_position = FieldPoint(target.x, target.y + 200)
    seq._transport_forward_base_distance_m = 0.0
    seq._transport_forward_distance_m = .2
    heading = seq._d2_line_heading_rad = -math.pi / 2
    tolerance_m = seq.config.transport_d2_tolerance_mm / 1000
    frame_ready_ms = 1000 + delay_ms
    near_frame = None
    for ms in range(1000, frame_ready_ms + 2000, poll_ms):
        now_ns = ms * 1_000_000
        if ms < frame_ready_ms:
            distance = (.2 - tolerance_m - .005) * (ms - 1000) / delay_ms
        elif leg == "before_endpoint":
            distance = .2 - tolerance_m - .005
        else:
            distance = .2 - tolerance_m + .001 if ms == frame_ready_ms else .2
        speed = .1 if ms <= frame_ready_ms else 0.0
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now_ns, count=round(distance * 10000)))
        if ms >= frame_ready_ms and (ms - frame_ready_ms) % period_ms == 0:
            near_frame = near(ms, (GREEN, ORANGE), capture_ms=ms - delay_ms)
        decision = seq.step(now_ns, perception=None, near_observation=near_frame,
                            heading_rad=heading, cumulative_distance_m=distance,
                            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        if ms == frame_ready_ms:
            assert seq._latest_near_observation is near_frame
            if leg != "final_endpoint":
                assert "near_cargo_" in decision.reason
                assert decision.state is MatchState.MISGRASP_OPEN
                return
            assert "check_phase=disabled_at_d3" in seq.near_cargo_diagnostic(now_ns)
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.NEAR_CARGO_ADJUST}
        assert seq.carried_target_classes == (GREEN,)
        if decision.angular_velocity_rad_s != 0 and seq._safe_zone_phase == "align_y_at_d2":
            assert decision.gripper_posture is GripperPosture.CLOSED
            return
    pytest.fail(f"D3 did not start the closed-claw delivery turn: {decision.reason}")


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize("classes", [(GREEN,), (BLACK,), (ORANGE,)])
@pytest.mark.parametrize("route", ["d2", "d3"])
def test_d3_arrival_and_final_turn_remain_closed_while_d2_opens(dt, delay, period, team, classes, route):
    seq, heading = aligned_delivery(route, team, classes)
    seq._transport_opened = False
    seq._safe_zone_phase = "stopping_before_d2_opening"
    seq.state = MatchState.TRANSPORT_RELEASE

    def scene(frame, stamp, pose):
        return snapshot(frame, stamp, *(
            (observation(frame, stamp, GroundPoint(1200, 1000), target_class=GREEN),)
            if frame % 2 else ()
        ))

    plant = MotionPlant(seq, heading=normalize_angle(heading + math.pi / 2), dt=dt,
                        latency_s=delay, frame_interval_s=period, perception=scene)
    plant.until(lambda d: d.angular_velocity_rad_s != 0, seconds=3)
    if route == "d3":
        assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
        assert not seq._transport_opened
        assert any(d.reason.startswith("d3_reached_start_closed_turn_to_") for d in plant.records)
    else:
        assert plant.records[-1].gripper_posture is GripperPosture.OPEN
        assert seq._transport_opened
        assert any(d.reason == "safe_zone_d2_reached_start_opening" for d in plant.records)

    # No new frames are needed to finish the turn or begin the shared push.
    plant.perception = None
    plant.pending.clear()
    plant.until(lambda d: seq._safe_zone_phase == "closing_before_final_forward", seconds=8)
    assert abs(normalize_angle(plant.heading - heading)) < .06
    turns = [d for d in plant.records if d.angular_velocity_rad_s != 0]
    assert turns
    expected = GripperPosture.CLOSED if route == "d3" else GripperPosture.OPEN
    assert all(d.gripper_posture is expected and d.gripper_angles_deg is None for d in turns)
    if route == "d3":
        assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
        assert not any("opening_at_d2" in d.reason or "gripper_opened_at_d2" in d.reason
                       for d in plant.records)
    push = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=3)
    assert push.gripper_posture is GripperPosture.TRANSPORT
    assert push.linear_velocity_m_s == .5
    if route == "d3":
        seq.config = replace(seq.config, safe_zone_d2_retry=SafeZoneD2RetryConfig(enabled=True))
        reverse = plant.until(lambda d: d.linear_velocity_m_s < 0, seconds=2.5)
        assert reverse.gripper_posture is GripperPosture.PARALLEL
        assert not any("safe_zone_d2_retry" in d.reason for d in plant.records)


@pytest.mark.parametrize("phase", ["stopping_before_d2_opening", "stopping_after_d2_heading"])
@pytest.mark.parametrize("invalid", ["moving", "invalid", "repeated", "gap"])
def test_d3_stopping_around_final_turn_keeps_closed_and_requires_real_stop(d3_camera_model, phase, invalid):
    seq, heading = aligned_delivery("d3")
    seq.set_d3_camera_model(d3_camera_model)
    seq._d3_delivery.centering_capture_floor_ns = 1_000_000_000
    seq._safe_zone_phase = phase
    seq.state = (MatchState.TRANSPORT_RELEASE if phase == "stopping_before_d2_opening"
                 else MatchState.TRANSPORT_ALIGN_RED_ZONE)
    box = UndistortedBoundingBox(100, 50, 400, 500)
    for now_ns in range(1_000_000_000, 1_400_000_000, 10_000_000):
        if invalid != "gap":
            seq.observe_grasp_motion(motion_sample(
                1_000_000_000 if invalid == "repeated" else now_ns,
                gyro=300000 if invalid == "moving" else 0,
                flags=SensorFlags(0) if invalid == "invalid" else None))
        scene = safe_zone_snapshot(now_ns, now_ns, None, None, None,
                                   box=box, image_size=d3_camera_model.image_size)
        decision = seq.step(now_ns, perception=scene, heading_rad=heading,
                            cumulative_distance_m=0.)
        assert seq._safe_zone_phase == phase
        assert seq._d3_delivery.centering_deadline_ns is None
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert decision.gripper_angles_deg is None
        assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.


@pytest.fixture(scope="module")
def d3_camera_model():
    return load_runtime_config("configs/runtime.match.yaml").build_camera_model()


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize("classes", [(GREEN,), (ORANGE,)])
@pytest.mark.parametrize("offset_px", [150., -270., 0., None])
def test_d3_centers_once_after_nominal_turn_and_pushes_with_delayed_frames(
    d3_camera_model, dt, delay, period, team, classes, offset_px,
):
    seq, nominal_heading = aligned_delivery("d3", team, classes)
    seq.set_d3_camera_model(d3_camera_model)
    seq._safe_zone_phase = "stopping_before_d2_opening"
    seq.state = MatchState.TRANSPORT_RELEASE
    session = seq._d3_delivery
    width, height = d3_camera_model.image_size
    chosen_view = None

    def scene(frame, stamp, pose):
        nonlocal chosen_view
        floor = session.centering_capture_floor_ns
        color = SafeZoneColor(team.value)
        max_v = height - 50
        if session.centering_deadline_ns is None and floor is None:
            # A displaced pre-turn box must not initiate the correction.
            offset = 350.
        elif floor is None:
            # Frames keep arriving with a different box error after the first decision.
            offset = -380.
        elif seq._stationary_motion.stationary_since(stamp - round(dt * 1e9)) is None or offset_px is None:
            if frame % 2:
                offset = -350.
                color = SafeZoneColor.BLUE if team is TeamColor.RED else SafeZoneColor.RED
            else:
                offset = width / 2 - 90.  # Own box clipped at the left edge.
        else:
            offset = offset_px
            if offset < 0:
                max_v = height  # Vertical clipping still leaves both horizontal edges.
            if chosen_view is None:
                chosen_view = stamp
        center = width / 2 - offset
        box = UndistortedBoundingBox(center - 90, 50, center + 90, max_v)
        result = safe_zone_snapshot(frame, stamp, None, None, None, box=box, image_size=(width, height))
        features = result.field_features
        targets = ((observation(frame, stamp, GroundPoint(1200, 1000), target_class=GREEN),)
                   if frame % 2 else ())
        return replace(result, observations=targets, field_features=replace(
            features, safe_zones=(replace(features.safe_zones[0], physical_color=color),)))

    plant = MotionPlant(seq, heading=normalize_angle(nominal_heading + .65), dt=dt,
                        latency_s=delay, frame_interval_s=period, perception=scene)
    plant.until(lambda d: "heading_d3_" in d.reason and "reached_stop" in d.reason, seconds=5)
    floor_ns = session.centering_capture_floor_ns
    assert floor_ns is not None
    assert normalize_angle(plant.heading - nominal_heading) == pytest.approx(0, abs=.04)
    if offset_px:
        start = plant.until(lambda d: "d3_centering_start_correction" in d.reason, seconds=2)
        assert chosen_view is not None and chosen_view >= floor_ns
        assert f"capture_ns={chosen_view}" in start.reason
        capture = seq._pose_at(chosen_view)
        assert capture is not None
        correction = math.atan2(offset_px, d3_camera_model.new_K[0, 0])
        assert session.push_heading_rad == pytest.approx(normalize_angle(capture.heading_rad + correction))
        if dt == .005:
            plant.perception = None
            plant.pending.clear()
    push = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=5)
    assert push.gripper_posture is GripperPosture.TRANSPORT
    assert push.timestamp_ns - floor_ns < 5e9
    assert len([d for d in plant.records if "d3_centering_start_correction" in d.reason]) == bool(offset_px)
    if offset_px is None:
        fallback, = [d for d in plant.records if "d3_centering_timeout" in d.reason]
        assert fallback.timestamp_ns == session.centering_deadline_ns
        assert session.push_heading_rad == nominal_heading
        plant.until(lambda _: plant.latest.capture_timestamp_ns > fallback.timestamp_ns, seconds=2)
        assert not any("d3_centering_start_correction" in d.reason for d in plant.records)
        assert session.push_heading_rad == nominal_heading
    elif offset_px == 0:
        assert any("d3_centering_box_already_centered" in d.reason for d in plant.records)
        assert session.push_heading_rad == nominal_heading
    else:
        assert abs(normalize_angle(session.push_heading_rad - nominal_heading)) > .05
        assert any(d.angular_velocity_rad_s * offset_px > 0 for d in plant.records
                   if d.reason.startswith("safe_zone_d2_turn_to_") and d.timestamp_ns > floor_ns)
    assert normalize_angle(plant.heading - session.push_heading_rad) == pytest.approx(0, abs=.04)
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records if d.angular_velocity_rad_s)


@pytest.mark.parametrize("offset_rad,blocked", [(.2, False), (-.2, True)])
def test_d3_oblique_reverse_checks_y_boundary_in_direction_of_motion(offset_rad, blocked):
    seq, _ = aligned_delivery("d3", classes=(GREEN,))
    seq.state = MatchState.RETURN_BACKUP
    seq._return_phase = "exit_reverse"
    seq._fallback_field_position = FieldPoint(0., 1349.85)
    seq._d3_delivery.push_heading_rad = offset_rad
    decision = d3_route_risk(seq, 1_000_000_000)
    if blocked:
        assert decision.reason.startswith("d3_reverse_aborted:d3_robot_out_of_field,")
        assert decision.linear_velocity_m_s == 0
    else:
        assert decision is None


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize("classes", [(GREEN,), (BLACK,), (ORANGE,)])
def test_aligned_d3_keeps_half_clamp_and_matches_d2_chassis_with_delayed_conflicting_evidence(
    dt, delay, period, team, classes,
):
    traces = []
    for route in ("d2", "d3"):
        seq, heading = aligned_delivery(route, team, classes)

        def scene(frame, stamp, pose):
            return snapshot(frame, stamp, *(
                (observation(frame, stamp, GroundPoint(300, 0), target_class=BLUE),)
                if frame % 2 else ()
            ))

        plant = MotionPlant(seq, heading=heading, dt=dt, latency_s=delay,
                            frame_interval_s=period, perception=scene)
        original_step = seq.step
        pending_near = deque()
        next_capture_ns = plant.time_ns
        near_frame = 0
        latest_near = None

        def poll(now_ns, **kwargs):
            nonlocal next_capture_ns, near_frame, latest_near
            if now_ns >= next_capture_ns:
                near_frame += 1
                colors = () if near_frame % 2 else (BLUE, GREEN, ORANGE)
                ready_ns = now_ns + round(delay * 1e9)
                pending_near.append(near(ready_ns // 1_000_000, colors,
                                         capture_ms=now_ns // 1_000_000))
                next_capture_ns += round(period * 1e9)
            if pending_near and pending_near[0].published_timestamp_ns <= now_ns:
                latest_near = pending_near.popleft()
            decision = original_step(now_ns, near_observation=latest_near, **kwargs)
            if decision.state is MatchState.RETURN_BACKUP:
                assert seq.carried_target_classes == ()
                assert sum(seq._delivered_supply_counts.values()) == len(classes)
            else:
                assert seq._transport_target_classes == classes
            assert seq._safe_zone_phase != "align_d1_line", decision.reason
            return decision

        seq.step = poll
        plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=4)
        # D2 and D3 share the push timing through braking. Their exits diverge.
        shared_start = next(i for i, d in enumerate(plant.records)
                            if d.state is MatchState.TRANSPORT_RELEASE)
        assert all(d.gripper_posture is (GripperPosture.CLOSED if route == "d3" else GripperPosture.OPEN)
                   for d in plant.records[:shared_start])
        traces.append([(d.timestamp_ns, d.state, d.linear_velocity_m_s,
                        d.angular_velocity_rad_s,
                        d.soft_brake, d.min_wheel_velocity_m_s)
                       for d in plant.records[shared_start:-1]])
        pushes = [d for d in plant.records if d.linear_velocity_m_s > 0]
        assert pushes[0].linear_velocity_m_s == .5
        assert 0 < pushes[-1].linear_velocity_m_s < .5
        first_push_ns = pushes[0].timestamp_ns
        if route == "d2":
            opened = next(d for d in pushes if d.gripper_posture is GripperPosture.PARALLEL)
            assert opened.timestamp_ns == first_push_ns + 200_000_000
        else:
            half_start = next(i for i, d in enumerate(plant.records)
                              if d.gripper_posture is GripperPosture.TRANSPORT)
            assert all(d.gripper_posture is GripperPosture.TRANSPORT and d.gripper_angles_deg is None
                       for d in plant.records[half_start:-1])
            assert all("open_at_ns=None" in d.reason and "gripper=transport" in d.reason for d in pushes)
            assert seq._safe_zone_phase == "idle"
        first_brake = next(d for d in plant.records if d.timestamp_ns > first_push_ns
                           and d.linear_velocity_m_s == 0)
        assert first_brake.timestamp_ns <= first_push_ns + 800_000_000
        assert seq._transport_count == 2
        assert any(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
        assert any(d.gripper_posture is GripperPosture.TRANSPORT for d in pushes)
        if route == "d2":
            assert plant.records[-1].linear_velocity_m_s == 0.
            assert plant.records[-1].gripper_posture is GripperPosture.CLOSED
        else:
            assert plant.records[-1].linear_velocity_m_s == -.5
            assert plant.records[-1].gripper_posture is GripperPosture.PARALLEL
        assert plant.records[-1].gripper_angles_deg is None
    assert traces[0] == traces[1]


@pytest.mark.parametrize("open_delay_s", [0.0, .2, 2.0])
@pytest.mark.parametrize("dt", [.005, .01])
def test_d3_push_never_fully_opens_for_any_d2_open_delay(open_delay_s, dt):
    seq, heading = aligned_delivery("d3")
    seq.config = replace(seq.config, safe_zone_d2_to_final_open_delay_s=open_delay_s)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = "forward_final_closed"
    plant = MotionPlant(seq, heading=heading, dt=dt)
    plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=3)
    assert all(d.gripper_posture is GripperPosture.TRANSPORT and d.gripper_angles_deg is None
               for d in plant.records[:-1])
    assert plant.records[-1].gripper_posture is GripperPosture.PARALLEL
    assert all("open_at_ns=None" in d.reason for d in plant.records
               if "safe_zone_final_forward_open_loop" in d.reason)
    assert seq._transport_count == 2


@pytest.mark.parametrize("phase", [
    "idle", "stopping_before_exit", "exit_reverse", "stopping_after_exit",
])
def test_d3_exit_motion_and_stop_waits_keep_parallel(phase):
    seq, heading = aligned_delivery("d3")
    seq.state = MatchState.RETURN_BACKUP
    seq._return_phase = phase
    seq._safe_zone_phase = "idle"
    seq._latest_heading_rad = heading
    seq._latest_cumulative_distance_m = 0.
    for now_ns in range(1_000_000_000, 1_200_000_000, 10_000_000):
        decision = seq._step_return_backup(now_ns, 0.)
        assert decision.gripper_posture is GripperPosture.PARALLEL
        assert decision.gripper_angles_deg is None
        if phase != "exit_reverse":
            assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.


@pytest.mark.parametrize("dt", [.005, .01])
@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize("classes", [(GREEN,), (ORANGE,)])
@pytest.mark.parametrize("start_heading_deg", [0., 180., 170., -170., -90.])
def test_d3_configured_exit_turns_shortest_way_toward_field_center_then_moves_forward(
    dt, team, classes, start_heading_deg,
):
    seq, _ = aligned_delivery("d3", team, classes)
    seq.config = replace(seq.config, d3_delivery=replace(
        seq.config.d3_delivery, exit_distance_m=.2, return_forward_distance_m=.35))
    sign = -1 if team is TeamColor.BLUE else 1
    return_heading_deg = -sign * 90
    return_heading = math.radians(return_heading_deg)
    start_heading = math.radians(sign * start_heading_deg)
    seq._fallback_field_position = FieldPoint(0., sign * 400.)
    seq._transport_count = 2
    seq.state = MatchState.RETURN_BACKUP
    seq._safe_zone_phase = "idle"
    seq._return_phase = "exit_reverse"
    plant = MotionPlant(seq, heading=start_heading, dt=dt)
    sampled_headings = [plant.heading]
    original_step = seq.step

    def record_heading(now_ns, **kwargs):
        sampled_headings.append(kwargs["heading_rad"])
        return original_step(now_ns, **kwargs)

    seq.step = record_heading
    # The device counter is non-negative even when this action starts by reversing.
    plant.distance = 1.
    reverse = plant.tick()
    assert reverse.reason == "safe_zone_exit_reverse_open_loop"
    assert seq._safe_zone_exit_open_loop_until_ns == reverse.timestamp_ns + 400_000_000
    aligned = plant.until(lambda d: d.reason.startswith("d3_return_turn_complete_start_forward,"), seconds=8)
    assert f"heading_deg={return_heading_deg},distance_m=0.35" in aligned.reason
    assert seq._d3_delivery.return_heading_rad == return_heading
    assert normalize_angle(plant.heading - return_heading) == pytest.approx(0., abs=.06)
    shortest_angle = normalize_angle(return_heading - start_heading)
    turns = [d for d in plant.records if d.angular_velocity_rad_s != 0.]
    if abs(shortest_angle) > .01:
        assert turns
        assert turns[0].angular_velocity_rad_s * shortest_angle > 0.
        actual_rotation = sum(normalize_angle(b - a) for a, b in zip(sampled_headings, sampled_headings[1:]))
        assert actual_rotation == pytest.approx(shortest_angle, abs=.06)
    else:
        assert not turns
    start_distance = plant.distance
    start_position = seq.estimated_field_position
    final = plant.until(lambda d: d.state is MatchState.SEARCH_CLUSTER, seconds=4)
    assert final.reason.startswith("d3_return_forward_complete,")
    assert plant.distance - start_distance == pytest.approx(.35, abs=.04)
    assert seq.estimated_field_position.x == pytest.approx(start_position.x, abs=30.)
    assert seq.estimated_field_position.y == pytest.approx(start_position.y - sign * 350., abs=40.)
    assert seq._transport_count == 2
    close_start = next(i for i, d in enumerate(plant.records)
                       if d.reason.startswith("d3_exit_stopped_start_closing,"))
    closing = plant.records[close_start]
    assert all(d.gripper_posture is GripperPosture.PARALLEL for d in plant.records[:close_start])
    assert all(d.gripper_posture is GripperPosture.CLOSED and d.gripper_angles_deg is None
               for d in plant.records[close_start:-1])
    first_return_motion = next(d for d in plant.records[close_start:]
                               if d.angular_velocity_rad_s != 0. or d.linear_velocity_m_s != 0.)
    assert first_return_motion.timestamp_ns >= closing.timestamp_ns + seq._gripper_full_travel_time_ns


@pytest.mark.parametrize("invalid", ["moving", "invalid", "repeated", "gap"])
def test_d3_post_exit_closing_requires_real_stop_before_turn(invalid):
    seq, heading = aligned_delivery("d3")
    seq.state = MatchState.RETURN_BACKUP
    seq._safe_zone_phase = "idle"
    seq._return_phase = "d3_closing_before_return_turn"
    seq._gripper_phase_started_ns = 1_000_000_000
    for now_ns in range(1_000_000_000, 1_400_000_000, 10_000_000):
        if invalid != "gap":
            seq.observe_grasp_motion(motion_sample(
                1_000_000_000 if invalid == "repeated" else now_ns,
                gyro=300000 if invalid == "moving" else 0,
                flags=SensorFlags(0) if invalid == "invalid" else None))
        decision = seq.step(now_ns, perception=None, heading_rad=heading, cumulative_distance_m=1.)
        assert seq._return_phase == "d3_closing_before_return_turn"
        assert seq._d3_delivery.return_heading_rad is None
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert decision.gripper_angles_deg is None
        assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.
        assert "deadline_ns=" in decision.reason
        assert "capture_age_ms=" in decision.reason
        assert "stationary_since_ns=" in decision.reason


@pytest.mark.parametrize("phase", [
    "stopping_before_d2_opening", "opening_at_d2", "align_y_at_d2",
    "stopping_after_d2_heading", "closing_before_final_forward",
    "opening_before_final_forward", "forward_final_closed", "forward_final_open",
])
def test_d3_at_delivery_point_does_not_run_extra_future_push_gate(monkeypatch, phase):
    seq, _ = aligned_delivery("d3")
    seq._safe_zone_phase = phase

    def unexpected_risk_check(*_):
        pytest.fail("D3 has handed delivery to the shared D2 state machine")

    monkeypatch.setattr(seq, "_physical_field_bounds", unexpected_risk_check)
    assert d3_route_risk(seq, 1_000_000_000) is None
    assert seq._d3_delivery is not None


@pytest.mark.parametrize("route", ["d2", "d3"])
@pytest.mark.parametrize("missing", ["heading", "odometry"])
def test_shared_push_still_requires_critical_control_state(route, missing):
    seq, heading = aligned_delivery(route)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = "forward_final_closed"
    decision = seq.step(1_000_000_000, perception=None,
        heading_rad=None if missing == "heading" else heading,
        cumulative_distance_m=None if missing == "odometry" else 0.)
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.
    assert seq._safe_zone_final_forward_until_ns is None
    assert seq._transport_count == 1


@pytest.mark.parametrize("invalid", ["moving", "invalid", "repeated", "gap"])
def test_d3_timed_push_requires_real_stop_before_counting_and_reversing(invalid):
    seq, heading = aligned_delivery("d3")
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = "forward_final_open"
    seq._safe_zone_final_forward_until_ns = 1_000_000_000
    for now_ns in range(1_000_000_000, 1_400_000_000, 10_000_000):
        if invalid != "gap":
            seq.observe_grasp_motion(motion_sample(
                1_000_000_000 if invalid == "repeated" else now_ns,
                gyro=300000 if invalid == "moving" else 0,
                flags=SensorFlags(0) if invalid == "invalid" else None))
        decision = seq.step(now_ns, perception=None, heading_rad=heading,
            cumulative_distance_m=0., left_speed_feedback_m_s=.2,
            right_speed_feedback_m_s=.2)
        assert decision.state is MatchState.TRANSPORT_FORWARD
        assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.
        assert seq._transport_count == 1
        assert seq._safe_zone_final_forward_until_ns == 1_000_000_000
        assert decision.gripper_posture is GripperPosture.TRANSPORT


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
def test_d3_feedback_gap_latches_stop_and_keeps_side_exit(dt, delay, period):
    seq, heading = aligned_delivery("d3")
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = "forward_final_closed"

    def scene(frame, stamp, pose):
        return snapshot(frame, stamp, *((observation(frame, stamp, GroundPoint(800, 600)),)
                                        if frame % 2 else ()))

    plant = MotionPlant(seq, heading=heading, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=scene)
    push = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=.1)
    # Give the chassis time to start moving before reporting the gap.
    while plant.time_ns < push.timestamp_ns + 100_000_000:
        plant.tick()
    assert plant.linear > 0
    gap_ns = plant.time_ns
    seq.observe_heading_gap(gap_ns)
    waiting = plant.tick()
    assert waiting.state is MatchState.TRANSPORT_FORWARD and waiting.soft_brake
    assert waiting.linear_velocity_m_s == waiting.angular_velocity_rad_s == 0
    assert seq._transport_count == 1
    reverse = plant.until(lambda d: d.state is MatchState.RETURN_BACKUP, seconds=.8)
    assert reverse.timestamp_ns < push.timestamp_ns + 1_100_000_000
    assert reverse.linear_velocity_m_s < 0
    assert reverse.gripper_posture is GripperPosture.PARALLEL
    assert seq._d3_delivery is not None
    assert seq._transport_count == 2
    assert seq.safe_zone_final_feedback_gap_ns is None
    assert all(d.state is MatchState.TRANSPORT_FORWARD and d.linear_velocity_m_s == 0
               for d in plant.records if gap_ns < d.timestamp_ns < reverse.timestamp_ns)


@pytest.mark.parametrize("phase", ["align_d3_visual_heading", "forward_final_open"])
def test_d3_correction_and_push_obey_explicit_emergency_stop(phase):
    seq, heading = aligned_delivery("d3")
    seq.state = (MatchState.TRANSPORT_ALIGN_RED_ZONE if phase == "align_d3_visual_heading"
                 else MatchState.TRANSPORT_FORWARD)
    seq._safe_zone_phase = phase
    now_ns = 1_000_000_000
    decision = seq.step(now_ns, perception=None, heading_rad=heading,
        cumulative_distance_m=0., safety=replace(SafetySignals.nominal(now_ns),
                                                external_stop_requested=True))
    assert decision.state is MatchState.TERMINAL_STOP
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
@pytest.mark.parametrize("classes", [(GREEN,), (ORANGE,)])
def test_d3_push_near_y_edge_completes_reverse_and_stops_before_closing(dt, delay, period, team, classes):
    seq, heading = aligned_delivery("d3", team, classes)
    sign = -1 if team is TeamColor.BLUE else 1
    # 19:42 log: y=1349.85 exceeds the 1340 mm inset limit; reverse is along x.
    seq._fallback_field_position = FieldPoint(0., sign * 1349.85)
    seq.config = replace(seq.config, robot_footprint_radius_mm=160.)
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = "forward_final_closed"

    def scene(frame, stamp, pose):
        return snapshot(frame, stamp, *(
            (observation(frame, stamp, GroundPoint(1200, 1000), target_class=GREEN),)
            if frame % 2 else ()
        ))

    plant = MotionPlant(seq, heading=heading, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=scene)
    plant.distance = 1.
    reverse = plant.until(lambda d: d.reason == "safe_zone_exit_reverse_open_loop", seconds=3)
    deadline_ns = seq._safe_zone_exit_open_loop_until_ns
    plant.perception = None
    plant.pending.clear()
    frozen = plant.latest
    closed = plant.until(lambda d: d.reason.startswith("d3_exit_stopped_start_closing,"), seconds=3)
    reversing = [d for d in plant.records if reverse.timestamp_ns <= d.timestamp_ns < deadline_ns]
    assert len(reversing) > 1
    assert all(d.linear_velocity_m_s == -seq.config.return_backup_speed_m_s
               and d.gripper_posture is GripperPosture.PARALLEL for d in reversing)
    assert not any("aborted" in d.reason for d in plant.records)
    assert closed.timestamp_ns >= deadline_ns
    assert abs(plant.linear) < .015
    assert closed.gripper_posture is GripperPosture.CLOSED
    assert seq._d3_delivery is not None
    assert plant.latest is frozen


@pytest.mark.parametrize("risk", ["x_edge", "blue"])
def test_d3_reverse_at_y_edge_uses_x_boundary_and_continues_past_blue(risk):
    seq, heading = aligned_delivery("d3", classes=(GREEN,))
    seq.state = MatchState.RETURN_BACKUP
    seq._safe_zone_phase = "idle"
    seq._return_phase = "exit_reverse"
    seq._fallback_field_position = FieldPoint(-1200. if risk == "x_edge" else 0., 1349.85)
    seq._latest_heading_rad = heading
    seq._latest_cumulative_distance_m = 1.
    if risk == "blue":
        plant = MotionPlant(seq, heading=heading)
        plant.distance = 1.0
        now = plant.time_ns + round(plant.dt * 1e9)
        plant.latest = snapshot(1, now, observation(
            1, now, GroundPoint(-150.0, 0.0), target_class=BLUE))
        decision = plant.tick()
        assert decision.reason == "safe_zone_exit_reverse_open_loop"
        assert decision.linear_velocity_m_s < 0
    else:
        decision = d3_route_risk(seq, 1_000_000_000)
        assert decision is not None
        assert decision.reason.startswith("d3_reverse_aborted:d3_robot_out_of_field,")
        assert decision.linear_velocity_m_s == 0.


def test_d3_approach_keeps_y_boundary_check():
    seq, _ = aligned_delivery("d3", classes=(GREEN,))
    seq._safe_zone_phase = "forward_d2_line"
    seq._d3_delivery.point = FieldPoint(-630., 1510.)
    decision = d3_route_risk(seq, 1_000_000_000)
    assert decision is not None
    assert decision.reason.startswith("d3_aborted_resume_transport:d3_robot_out_of_field,")
