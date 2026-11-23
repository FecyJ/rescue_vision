from __future__ import annotations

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
from test_match import make_sequence, runtime_config, snapshot


def test_formal_match_config_has_its_own_opening_actions() -> None:
    config = load_runtime_config("configs/runtime.match.yaml")

    assert config.match.opening_actions
    assert all(
        isinstance(action, MatchOpeningStraight) and action.distance_m > 0
        for action in config.match.opening_actions
    )
    assert config.match.opening_actions != config.match.nb_opening_actions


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


@pytest.mark.parametrize("poll_s, latency_s, frame_s", [(0.005, 0.30, 0.25), (0.01, 0.60, 0.40)])
@pytest.mark.parametrize("start_area, color, turn_deg", [
    (1, TeamColor.RED, 0), (1, TeamColor.BLUE, -10),
    (2, TeamColor.RED, 0), (2, TeamColor.BLUE, 10),
    (3, TeamColor.RED, 10), (3, TeamColor.BLUE, 0),
    (4, TeamColor.RED, -10), (4, TeamColor.BLUE, 0),
])
def test_formal_opening_turn_between_straights_for_selected_area_and_color(
    poll_s: float, latency_s: float, frame_s: float,
    start_area: int, color: TeamColor, turn_deg: int,
) -> None:
    config = configure_match_team_color(load_runtime_config("configs/runtime.match.yaml"), color)
    sequence = MatchSequence.from_app_config(config, start_area=start_area)
    start = config.match.start_pose(start_area).pose
    sequence.preflight(0, MatchPreflight(True, True, True, True, True, True))
    sequence.start(1)
    plant = MotionPlant(sequence, heading=start.heading_rad, dt=poll_s,
                        perception=lambda frame, timestamp, _: snapshot(frame, timestamp),
                        latency_s=latency_s, frame_interval_s=frame_s)

    plant.until(lambda decision: decision.reason == "opening_straight_1_complete_wait", seconds=4)
    assert plant.distance == pytest.approx(0.5, abs=0.02)
    assert normalize_angle(plant.heading - start.heading_rad) == pytest.approx(0.0, abs=0.01)
    if turn_deg:
        turn = plant.until(lambda decision: decision.angular_velocity_rad_s != 0, seconds=1)
        assert sequence.opening_route_phase == "action_2_3_turn"
        assert turn.linear_velocity_m_s == 0
        assert turn.angular_velocity_rad_s * turn_deg > 0
        plant.until(lambda decision: decision.reason == "opening_turn_2_complete_wait", seconds=3)
        assert plant.distance == pytest.approx(0.5, abs=0.02)

    plant.until(lambda decision: decision.linear_velocity_m_s > 0, seconds=1)
    assert sequence.opening_route_phase == ("action_3_3_straight" if turn_deg else "action_2_2_straight")
    expected_yaw = math.radians(turn_deg)
    assert normalize_angle(plant.heading - start.heading_rad) == pytest.approx(expected_yaw, abs=0.03)
    plant.until(lambda decision: decision.state is MatchState.SEARCH_CLUSTER, seconds=6)
    assert plant.distance == pytest.approx(2.0, abs=0.04)
    assert normalize_angle(plant.heading - start.heading_rad) == pytest.approx(expected_yaw, abs=0.03)


@pytest.mark.parametrize("poll_s, latency_s, frame_s", [(0.005, 0.30, 0.25), (0.01, 0.60, 0.40)])
@pytest.mark.parametrize("yaw_sign", [1, -1])
def test_opening_second_straight_returns_to_launch_line_after_yaw_disturbance(
    poll_s: float, latency_s: float, frame_s: float, yaw_sign: int,
) -> None:
    config = load_runtime_config("configs/runtime.match.yaml")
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
    plant.until(lambda decision: decision.linear_velocity_m_s > 0, seconds=0.25)
    assert plant.latest is None
    plant.until(lambda _: plant.distance >= 0.30, seconds=2)
    for _ in range(round(2 / poll_s)):
        if plant.distance >= 0.46:
            break
        plant.heading += yaw_sign * 0.9 * poll_s
        plant.tick()
    assert plant.distance >= 0.46
    plant.until(lambda decision: decision.state is MatchState.OPENING_SETTLE, seconds=4)
    first_offset = cross_track_mm()
    assert yaw_sign * first_offset > 20
    assert plant.heading == pytest.approx(start.heading_rad, abs=0.03)

    correction = plant.until(lambda decision: decision.linear_velocity_m_s > 0, seconds=1)
    assert yaw_sign * correction.angular_velocity_rad_s < -0.05
    # By the time the car nears the nominal contact region it is already
    # returning to the diagonal, with positive forward travel and old images.
    plant.until(lambda _: plant.distance >= 1.70, seconds=4)
    assert abs(cross_track_mm()) < abs(first_offset) / 2
    plant.until(lambda decision: decision.state is MatchState.SEARCH_CLUSTER, seconds=4)
    assert plant.distance == pytest.approx(2.0, abs=0.04)
    assert plant.heading == pytest.approx(start.heading_rad, abs=0.03)
