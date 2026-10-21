from __future__ import annotations

import pytest

from rescue_vision.app import MatchPreflight, MatchSequence, MatchState
from rescue_vision.config import MatchOpeningStraight, MatchOpeningTurn, load_runtime_config
from noncontact_support import MotionPlant
from test_match import make_sequence, runtime_config


@pytest.mark.parametrize("start_area, direction", [(1, 1), (2, -1), (3, -1), (4, 1)])
@pytest.mark.parametrize("poll_s", [0.005, 0.01])
def test_opening_turn_uses_start_area_sign_and_completes(
    start_area: int, direction: int, poll_s: float,
) -> None:
    action = MatchOpeningTurn(1.0, 2.0, 0.0)
    sequence = make_sequence(config=runtime_config(
        start_area=start_area,
        opening_actions=(action,),
    ))
    sequence.preflight(0, MatchPreflight(True, True, True, True, True, True))
    sequence.start(1)
    plant = MotionPlant(sequence, dt=poll_s)

    moving = plant.until(lambda decision: decision.angular_velocity_rad_s != 0.0, seconds=1)
    assert direction * moving.angular_velocity_rad_s > 0.0
    plant.until(lambda decision: decision.state is MatchState.OPENING_SETTLE, seconds=8)
    assert plant.heading == pytest.approx(
        direction * 1.0, abs=sequence.config.noncontact_heading_tolerance_rad,
    )
    assert max(abs(decision.angular_velocity_rad_s) for decision in plant.records) <= 2.0
    assert sequence.config.opening_actions == (action,)


@pytest.mark.parametrize("start_area, direction", [(1, 1), (2, -1), (3, -1), (4, 1)])
@pytest.mark.parametrize("poll_s", [0.005, 0.01])
def test_every_opening_turn_multiplies_its_original_signed_angle(
    start_area: int, direction: int, poll_s: float,
) -> None:
    actions = (
        MatchOpeningTurn(0.5, 2.0, 0.0),
        MatchOpeningStraight(0.1, 0.5, 0.0),
        MatchOpeningTurn(-0.8, 2.0, 0.0),
    )
    sequence = make_sequence(config=runtime_config(
        start_area=start_area, opening_actions=actions,
    ))
    sequence.preflight(0, MatchPreflight(True, True, True, True, True, True))
    sequence.start(1)
    plant = MotionPlant(sequence, dt=poll_s)
    expected_heading = 0.0

    for index, action in enumerate(actions, start=1):
        if isinstance(action, MatchOpeningTurn):
            moving = plant.until(
                lambda decision: decision.state is MatchState.OPENING_SEQUENCE
                and decision.angular_velocity_rad_s != 0.0,
                seconds=1,
            )
            assert direction * action.angle_rad * moving.angular_velocity_rad_s > 0.0
            expected_heading += direction * action.angle_rad
        plant.until(
            lambda decision: decision.state is MatchState.OPENING_SETTLE
            and sequence._opening_action_index == index,
            seconds=8,
        )
        assert plant.heading == pytest.approx(
            expected_heading, abs=sequence.config.noncontact_heading_tolerance_rad,
        )

    plant.until(lambda decision: decision.state is MatchState.SEARCH_CLUSTER, seconds=1)
    assert plant.distance == pytest.approx(0.1, abs=sequence.config.noncontact_distance_tolerance_m)
    assert sequence.config.opening_actions == actions


@pytest.mark.parametrize("start_area", [1, 2, 3, 4])
def test_cli_start_area_override_reaches_opening_sequence(start_area: int) -> None:
    config = load_runtime_config("configs/runtime.match.yaml")
    sequence = MatchSequence.from_app_config(config, start_area=start_area)

    assert sequence.config.start_area == start_area
    assert sequence.config.opening_actions == config.match.opening_actions
