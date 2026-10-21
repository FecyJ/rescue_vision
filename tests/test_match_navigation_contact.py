"""Navigation may contact blocks while staying outside zones and field edges."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot
from test_match_approach_continuity import approach_sequence


@pytest.mark.parametrize("blocker", list(TargetClass))
def test_orange_approach_seed_accepts_blocks_in_navigation_corridor(blocker):
    seq = approach_sequence()
    seq._transport_count = 1
    member = observation(2, 0, GroundPoint(900, 0), target_class=TargetClass.ORANGE_INJURED)
    seq._tracker.reset()
    seq._update_tracker(0, snapshot(2, 0, member,
        observation(2, 0, GroundPoint(300, 0), target_class=blocker, box_x=40)))
    seed = seq._find_approach_seed(0)
    assert seed is not None
    assert "track=1,orange_injured,accepted" in seq.approach_seed_diagnostic(0)
    assert "corridor_blocked" not in seq.approach_seed_diagnostic(0)


@pytest.mark.parametrize("poll_ms,frame_ms,delay_ms", [(5, 250, 300), (10, 400, 600)])
def test_delayed_approach_moves_and_hands_off_with_blinking_intruders(poll_ms, frame_ms, delay_ms):
    seq = approach_sequence()
    seq._started = True
    seq.config = replace(seq.config, green_approach_speed_m_s=.4, pickup_terminal_speed_gain_s_inv=4)
    seq._perception_interval_ns = frame_ms * 1_000_000
    seq._tracker._config = replace(seq._tracker._config, max_association_ground_mm=250)
    latest = snapshot(1, 0, observation(1, 0, GroundPoint(900, 0)))
    distances = {ms: 0.0 for ms in range(0, delay_ms, poll_ms)}
    distance = 0.0
    for ms in range(delay_ms, 5001, poll_ms):
        now = ms * 1_000_000
        distances[ms] = distance
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now, count=round(distance * 1e5)))
        if (ms - delay_ms) % frame_ms == 0:
            capture_ms = ms - delay_ms
            frame = capture_ms // frame_ms + 2
            items = [observation(frame, capture_ms * 1_000_000,
                                 GroundPoint(900 - distances[capture_ms] * 1000, 0))]
            if frame % 2:
                items.append(observation(frame, capture_ms * 1_000_000,
                    GroundPoint(300, 0), target_class=TargetClass.BLUE_DANGER, box_x=40))
            latest = replace(snapshot(frame, capture_ms * 1_000_000, *items),
                             result_timestamp_ns=now, timing=None)
        decision = seq.step(now, perception=latest, heading_rad=0,
            cumulative_distance_m=distance, left_speed_feedback_m_s=.4, right_speed_feedback_m_s=.4)
        if decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            assert ms < 4500
            break
        assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN, decision.reason
        assert decision.linear_velocity_m_s > 0, decision.reason
        distance += decision.linear_velocity_m_s * poll_ms / 1000
    else:
        pytest.fail("approach never advanced to pickup")


@pytest.mark.parametrize("blocker", list(TargetClass))
def test_reverse_and_center_navigation_do_not_require_obstacle_geometry(blocker):
    seq = load_runtime_config("configs/runtime.match.yaml").build_match_sequence()
    seq._fallback_field_position = FieldPoint(0, 0)
    seq._latest_heading_rad = 0.0
    # No capture pose exists for these blocks; navigation uses the field pose.
    seq._latest_perception = snapshot(1, 0,
        observation(1, 0, GroundPoint(-180, 0), target_class=blocker))
    assert seq._opening_retreat_path_clear(.1) is True
    assert seq._near_field_motion_clear(0, -.1) is True
    assert seq._relocation_path_clear(500_000_000, 0, .3) is True
    seq._near_adjust_distance_m = -.03
    seq._near_adjust_heading_rad = 0.0
    assert seq._near_adjust_path_clear(0) is True


@pytest.mark.parametrize("origin,heading,distance", [
    (FieldPoint(0, 0), 0.0, 2.0),
    (FieldPoint(-130, 600), 1.5707963267948966, .8),
    (FieldPoint(0, 0), 0.0, -2.0),
    (FieldPoint(-130, -600), 1.5707963267948966, -.8),
])
def test_navigation_still_rejects_field_exit_and_both_safe_zones(origin, heading, distance):
    seq = load_runtime_config("configs/runtime.match.yaml").build_match_sequence()
    seq._fallback_field_position = origin
    seq._latest_heading_rad = heading
    assert seq._near_field_motion_clear(heading, distance) is False


def test_reverse_navigation_requires_real_field_pose():
    seq = load_runtime_config("configs/runtime.match.yaml").build_match_sequence()
    seq._fallback_field_position = None
    seq._latest_heading_rad = 0.0
    assert seq._opening_retreat_path_clear(.1) is None
