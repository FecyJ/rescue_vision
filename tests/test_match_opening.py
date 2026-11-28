from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app import MatchPreflight, MatchSequence, MatchState
from rescue_vision.app.match import configure_match_team_color
from rescue_vision.config import (
    MatchOpeningStraight,
    MatchOpeningTurn,
    load_runtime_config,
)
from rescue_vision.localization import normalize_angle
from rescue_vision.world import TeamColor
from noncontact_support import MotionPlant
from test_gripper_width_sequence import motion_sample
from test_match import make_sequence, runtime_config, snapshot


def test_formal_opening_runs_its_configured_actions_in_order() -> None:
    sequence = make_sequence(
        config=runtime_config(
            opening_actions=(
                MatchOpeningTurn(-0.20, 0.50, 0.0),
                MatchOpeningStraight(0.10, 0.50, 0.0),
            ),
        )
    )
    assert sequence.preflight(
        0,
        MatchPreflight(True, True, True, True, True, True),
    ).state is MatchState.PREFLIGHT
    sequence.start(1)
    plant = MotionPlant(sequence, heading=-1.5707963267948966, dt=0.01)
    plant.until(lambda decision: decision.state is MatchState.SEARCH_CLUSTER, seconds=8)

    reasons = [decision.reason for decision in plant.records]
    assert any(reason.startswith("noncontact=opening_action_1") for reason in reasons)
    assert any(reason.startswith("noncontact=opening_action_2") for reason in reasons)
    assert "opening_sequence_complete" in reasons
    assert reasons.index("opening_sequence_complete") > next(
        index
        for index, reason in enumerate(reasons)
        if reason.startswith("noncontact=opening_action_2")
    )


@pytest.mark.parametrize("poll_ms, delay_ms", [(5, 300), (10, 600)])
def test_opening_straight_finishes_at_distance_with_residual_yaw(poll_ms, delay_ms):
    config = load_runtime_config("configs/runtime.match.yaml")
    sequence = MatchSequence.from_app_config(config, start_area=1)
    sequence.preflight(0, MatchPreflight(True, True, True, True, True, True))
    sequence.start(1)
    old_scene = replace(snapshot(1, (1000 - delay_ms) * 1_000_000),
                        result_timestamp_ns=1_000_000_000, timing=None)

    def tick(ms, distance, heading):
        stamp = ms * 1_000_000
        sequence.observe_grasp_motion(motion_sample(stamp, count=round(distance * 10000)))
        return sequence.step(stamp, perception=old_scene,
                             heading_rad=heading, cumulative_distance_m=distance,
                             left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)

    assert tick(1000, 3., 0.).linear_velocity_m_s > 0
    assert tick(1010, 3.46, .12).linear_velocity_m_s > 0
    for ms in range(1020, 1271, poll_ms):
        decision = tick(ms, 3.485, .30)
        assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.
        if decision.state is MatchState.OPENING_SETTLE:
            break
    assert decision.reason == "opening_straight_1_complete_wait"
    tick(ms + 20, 3.485, .30)
    correction = tick(ms + 30, 3.485, .30)
    assert sequence.opening_route_phase == "action_2_3_heading_correction"
    assert correction.linear_velocity_m_s == 0
    assert correction.angular_velocity_rad_s < 0


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_opening_timeout_exits_without_restarting_the_straight(poll_ms):
    config = load_runtime_config("configs/runtime.match.yaml")
    sequence = MatchSequence.from_app_config(config, start_area=1)
    sequence.preflight(0, MatchPreflight(True, True, True, True, True, True))
    sequence.start(1)
    first_command_ns = 1_000_000_000
    for ms in range(1000, 9101, poll_ms):
        stamp = ms * 1_000_000
        # A stopped car made partial progress before being blocked.
        distance = min((ms - 1000) / 1000, .3)
        counts = round(distance * 10000)
        sequence.observe_grasp_motion(replace(
            motion_sample(stamp, count=ms), left_encoder_count=counts, right_encoder_count=counts,
        ))
        decision = sequence.step(stamp, perception=None, heading_rad=0.,
                                 cumulative_distance_m=distance, left_speed_feedback_m_s=0.,
                                 right_speed_feedback_m_s=0.)
        assert sequence._noncontact_started_ns in {first_command_ns, None}
        if decision.state is MatchState.SEARCH_CLUSTER:
            break
    assert decision.soft_brake and decision.reason.startswith("opening_action_1_timed_out")
    stamp += poll_ms * 1_000_000
    sequence.observe_grasp_motion(replace(
        motion_sample(stamp, count=ms + poll_ms), left_encoder_count=3000, right_encoder_count=3000,
    ))
    search = sequence.step(stamp, perception=None, heading_rad=0., cumulative_distance_m=.3,
                           left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert search.angular_velocity_rad_s != 0. and search.linear_velocity_m_s == 0.


@pytest.mark.parametrize("poll_s, latency_s, frame_s", [(0.005, 0.30, 0.25), (0.01, 0.60, 0.40)])
@pytest.mark.parametrize("config_path", ["configs/runtime.match.yaml", "configs/runtime.jetson.match.yaml"])
@pytest.mark.parametrize("start_area, color, turn_direction", [
    (1, TeamColor.RED, 0), (1, TeamColor.BLUE, -1),
    (2, TeamColor.RED, 0), (2, TeamColor.BLUE, 1),
    (3, TeamColor.RED, 1), (3, TeamColor.BLUE, 0),
    (4, TeamColor.RED, -1), (4, TeamColor.BLUE, 0),
])
def test_formal_opening_reverses_along_the_original_field_route(
    poll_s: float, latency_s: float, frame_s: float, config_path: str,
    start_area: int, color: TeamColor, turn_direction: int,
) -> None:
    forward_config = configure_match_team_color(load_runtime_config(config_path), color)
    assert not forward_config.match.opening_reverse_enabled
    assert forward_config.match.opening_actions == (
        MatchOpeningStraight(0.5, 0.8, 0.01), MatchOpeningStraight(1.8, 1.5, 0.01),
    )
    config = replace(forward_config, match=replace(forward_config.match, opening_reverse_enabled=True))
    sequence = MatchSequence.from_app_config(config, start_area=start_area)
    start = config.match.start_pose(start_area).pose
    inward_heading = math.atan2(-start.position.y, -start.position.x)
    assert abs(normalize_angle(start.heading_rad - inward_heading)) == pytest.approx(math.pi)
    sequence.preflight(0, MatchPreflight(True, True, True, True, True, True))
    sequence.start(1)
    plant = MotionPlant(sequence, heading=start.heading_rad, dt=poll_s,
                        perception=lambda frame, timestamp, _: snapshot(frame, timestamp),
                        latency_s=latency_s, frame_interval_s=frame_s)

    plant.until(lambda decision: decision.reason == "opening_straight_1_complete_wait", seconds=4)
    assert plant.distance == pytest.approx(-0.5, abs=0.02)
    assert normalize_angle(plant.heading - start.heading_rad) == pytest.approx(0.0, abs=0.01)
    aligned = plant.until(
        lambda decision: decision.reason.startswith("opening_heading_correction_2_already_aligned"),
        seconds=1,
    )
    assert aligned.linear_velocity_m_s == aligned.angular_velocity_rad_s == 0
    if turn_direction:
        turn = plant.until(lambda decision: decision.angular_velocity_rad_s != 0, seconds=1)
        assert sequence.opening_route_phase == "action_3_4_turn"
        assert turn.linear_velocity_m_s == 0
        assert turn.angular_velocity_rad_s * turn_direction > 0
        plant.until(lambda decision: decision.reason.startswith("opening_turn_3_complete_wait"), seconds=3)
        assert plant.distance == pytest.approx(-0.5, abs=0.02)

    plant.until(lambda decision: decision.linear_velocity_m_s < 0, seconds=1)
    assert sequence.opening_route_phase == ("action_4_4_straight" if turn_direction else "action_3_3_straight")
    expected_yaw = math.radians(turn_direction * 8.0)
    assert normalize_angle(plant.heading - start.heading_rad) == pytest.approx(
        expected_yaw, abs=config.match.noncontact_heading_tolerance_rad,
    )
    finished = plant.until(lambda decision: decision.state is MatchState.SEARCH_CLUSTER, seconds=6)
    assert finished.reason == "opening_sequence_complete"
    assert plant.distance == pytest.approx(-2.3, abs=0.04)
    assert normalize_angle(plant.heading - start.heading_rad) == pytest.approx(
        expected_yaw, abs=config.match.noncontact_heading_tolerance_rad,
    )
    position = sequence.estimated_field_position
    assert position is not None
    # Compare with the previous forward entry using the same motion tolerances.
    assert forward_config.match.start_pose(start_area).pose.heading_rad == pytest.approx(inward_heading)
    forward = MatchSequence.from_app_config(forward_config, start_area=start_area)
    forward.preflight(0, MatchPreflight(True, True, True, True, True, True))
    forward.start(1)
    forward_plant = MotionPlant(
        forward, heading=inward_heading, dt=poll_s,
        perception=lambda frame, timestamp, _: snapshot(frame, timestamp),
        latency_s=latency_s, frame_interval_s=frame_s,
    )
    forward_plant.until(lambda decision: decision.linear_velocity_m_s > 0, seconds=1)
    if turn_direction:
        forward_turn = forward_plant.until(
            lambda decision: forward.opening_route_phase == "action_3_4_turn"
            and decision.angular_velocity_rad_s != 0,
            seconds=5,
        )
        assert forward_turn.linear_velocity_m_s == 0
        assert forward_turn.angular_velocity_rad_s * turn_direction > 0
    forward_finished = forward_plant.until(lambda decision: decision.state is MatchState.SEARCH_CLUSTER, seconds=10)
    assert forward_finished.reason == "opening_sequence_complete"
    assert forward_plant.distance == pytest.approx(2.3, abs=0.04)
    assert normalize_angle(forward_plant.heading - inward_heading) == pytest.approx(
        expected_yaw, abs=config.match.noncontact_heading_tolerance_rad,
    )
    original_position = forward.estimated_field_position
    assert original_position is not None
    assert position.x == pytest.approx(original_position.x, abs=1)
    assert position.y == pytest.approx(original_position.y, abs=1)
    if turn_direction:
        unturned_y = start.position.y + 2300 * math.sin(inward_heading)
        own_side = 1 if color is TeamColor.RED else -1
        assert own_side * (position.y - unturned_y) > 100


@pytest.mark.parametrize("poll_s, latency_s, frame_s", [(0.005, 0.30, 0.25), (0.01, 0.60, 0.40)])
@pytest.mark.parametrize("start_area, color, parked_offset_deg, turn_deg", [
    (4, TeamColor.RED, -19.3, -2),
    (3, TeamColor.RED, 22.2, 2),
    (4, TeamColor.RED, 12.0, -2),
    (4, TeamColor.BLUE, -13.9, 0),
    (4, TeamColor.BLUE, 14.0, 0),
])
def test_opening_corrects_first_straight_heading_before_next_action(
    poll_s: float, latency_s: float, frame_s: float,
    start_area: int, color: TeamColor, parked_offset_deg: float, turn_deg: int,
) -> None:
    config = configure_match_team_color(load_runtime_config("configs/runtime.match.yaml"), color)
    config = replace(config, match=replace(config.match, opening_reverse_enabled=True))
    if turn_deg:
        config = replace(config, match=replace(config.match, opening_turn_offset_deg=abs(turn_deg)))
    sequence = MatchSequence.from_app_config(config, start_area=start_area)
    start_heading = config.match.start_pose(start_area).pose.heading_rad
    sequence.preflight(0, MatchPreflight(True, True, True, True, True, True))
    sequence.start(1)
    plant = MotionPlant(sequence, heading=start_heading, dt=poll_s,
                        perception=lambda frame, timestamp, _: snapshot(frame, timestamp),
                        latency_s=latency_s, frame_interval_s=frame_s)

    plant.until(lambda decision: decision.linear_velocity_m_s < 0, seconds=0.25)
    plant.until(lambda decision: decision.linear_velocity_m_s == 0, seconds=4)
    plant.heading = normalize_angle(start_heading + math.radians(parked_offset_deg))
    plant.until(lambda decision: decision.reason == "opening_straight_1_complete_wait", seconds=2)
    first_stop_distance = plant.distance

    correction = plant.until(
        lambda decision: decision.linear_velocity_m_s != 0 or decision.angular_velocity_rad_s != 0,
        seconds=1,
    )
    assert correction.linear_velocity_m_s == 0
    assert correction.angular_velocity_rad_s * parked_offset_deg < 0
    expected_phase = "action_2_4_heading_correction" if turn_deg else "action_2_3_heading_correction"
    assert sequence.opening_route_phase == expected_phase
    corrected = plant.until(
        lambda decision: decision.reason.startswith("opening_heading_correction_2_complete_wait"),
        seconds=4,
    )
    assert corrected.linear_velocity_m_s == 0
    assert normalize_angle(plant.heading - start_heading) == pytest.approx(0, abs=math.radians(0.5))

    if turn_deg:
        offset = plant.until(lambda decision: decision.angular_velocity_rad_s != 0, seconds=1)
        assert offset.angular_velocity_rad_s * turn_deg > 0
        assert sequence.opening_route_phase == "action_3_4_turn"
    plant.until(lambda decision: decision.linear_velocity_m_s < 0, seconds=3)
    assert sequence.opening_route_phase == ("action_4_4_straight" if turn_deg else "action_3_3_straight")
    assert plant.distance == pytest.approx(first_stop_distance, abs=0.002)
    assert normalize_angle(plant.heading - start_heading) == pytest.approx(
        math.radians(turn_deg), abs=math.radians(0.5),
    )
    plant.until(lambda decision: decision.state is MatchState.SEARCH_CLUSTER, seconds=6)


@pytest.mark.parametrize("poll_s, latency_s, frame_s", [(0.005, 0.30, 0.25), (0.01, 0.60, 0.40)])
@pytest.mark.parametrize("yaw_sign", [1, -1])
def test_opening_second_straight_returns_to_launch_line_after_yaw_disturbance(
    poll_s: float, latency_s: float, frame_s: float, yaw_sign: int,
) -> None:
    config = load_runtime_config("configs/runtime.match.yaml")
    config = replace(config, match=replace(config.match, opening_reverse_enabled=True))
    sequence = MatchSequence.from_app_config(config, start_area=2)
    start = config.match.start_pose(2).pose
    sequence.preflight(0, MatchPreflight(True, True, True, True, True, True))
    sequence.start(1)
    plant = MotionPlant(sequence, heading=start.heading_rad, dt=poll_s,
                        perception=lambda frame, timestamp, _: snapshot(frame, timestamp),
                        latency_s=latency_s, frame_interval_s=frame_s)

    def cross_track_mm() -> float:
        position = sequence.estimated_field_position
        assert position is not None
        return (math.cos(start.heading_rad) * (position.y - start.position.y)
                - math.sin(start.heading_rad) * (position.x - start.position.x))

    # A first-segment yaw disturbance representative of the opening logs.
    # Stop injecting before arrival so heading can recover while offset remains.
    plant.until(lambda decision: decision.linear_velocity_m_s < 0, seconds=0.25)
    assert plant.latest is None
    plant.until(lambda _: plant.distance <= -0.30, seconds=2)
    for _ in range(round(2 / poll_s)):
        if plant.distance <= -0.46:
            break
        plant.heading += yaw_sign * 0.9 * poll_s
        plant.tick()
    assert plant.distance <= -0.46
    plant.until(lambda decision: decision.state is MatchState.OPENING_SETTLE, seconds=4)
    first_offset = cross_track_mm()
    assert yaw_sign * first_offset < -20
    assert plant.heading == pytest.approx(start.heading_rad, abs=0.03)

    correction = plant.until(lambda decision: decision.linear_velocity_m_s < 0, seconds=1)
    assert yaw_sign * correction.angular_velocity_rad_s < -0.05
    # By the time the car nears the nominal contact region it is already
    # returning to the diagonal while reversing and receiving delayed images.
    plant.until(lambda _: plant.distance <= -1.70, seconds=4)
    assert abs(cross_track_mm()) < abs(first_offset) / 2
    plant.until(lambda decision: decision.state is MatchState.SEARCH_CLUSTER, seconds=4)
    opening_distance = sum(action.distance_m for action in config.match.opening_actions)
    assert plant.distance == pytest.approx(-opening_distance, abs=0.04)
    assert plant.heading == pytest.approx(start.heading_rad, abs=0.03)
