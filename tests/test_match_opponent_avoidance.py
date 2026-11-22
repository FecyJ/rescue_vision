from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.match import MatchSequence, MatchState
from rescue_vision.app.opponent_avoidance import OpponentTrack
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint, RobotPoint3D
from rescue_vision.perception import TargetClass, UndistortedBoundingBox
from rescue_vision.perception.opponent_remote import OpponentCandidate, OpponentObservation
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot


@pytest.fixture
def seq():
    config = load_runtime_config("configs/runtime.match.yaml")
    config = replace(config, opponent_remote=replace(config.opponent_remote, enabled=True,
                                                     switch_empty_target=True, detour_to_d1=True))
    sequence = MatchSequence.from_app_config(config)
    sequence._started = True
    sequence._fallback_field_position = FieldPoint(0., -1100.)
    sequence.state = MatchState.SEARCH_CLUSTER
    return sequence


def remote(capture_ms, delay_ms, *, empty=False):
    candidates = () if empty else (OpponentCandidate(UndistortedBoundingBox(50, 10, 150, 100), .8, {}),)
    return OpponentObservation("test", capture_ms, capture_ms, capture_ms*10**6,
                               (capture_ms+delay_ms)*10**6, (200, 150), candidates, {})


class Projector:
    def pixel_to_horizontal_plane(self, pixel, *, z_mm):
        assert (pixel.u, pixel.v, z_mm) == (200., 199., 0)
        return RobotPoint3D(640., 0., 0.)


@pytest.mark.parametrize("poll_ms,delay_ms,interval_ms", [(5, 300, 250), (10, 600, 400)])
def test_old_frames_track_at_capture_and_ignore_repeated_polls(seq, poll_ms, delay_ms, interval_ms):
    first = remote(100, delay_ms)
    second = remote(100+interval_ms, delay_ms)
    held = None
    for ms in range(0, 1100+delay_ms, poll_ms):
        ns = ms * 10**6
        # Forward motion followed by a turn: capture poses differ from the receive poses.
        position = FieldPoint(min(ms, 600)*.4, -500.)
        heading = max(ms-600, 0)*.001
        seq._fallback_field_position = position
        seq._record_pose_history(ns, heading, position.x/1000)
        if ns == first.published_timestamp_ns:
            held = first
        if ns == second.published_timestamp_ns:
            held = second
        if held:
            seq.observe_opponent(held, Projector(), (400, 300))
    track = seq._opponent
    assert track.captured_ns == second.captured_timestamp_ns
    assert track.center == FieldPoint(800+(100+interval_ms)*.4, -500)
    assert track.vx_mm_s == pytest.approx(200.)
    seq.observe_opponent(remote(900, delay_ms, empty=True), Projector(), (400, 300))
    seq.observe_opponent(first, Projector(), (400, 300))
    assert seq._opponent is track
    assert track.active(track.captured_ns + 1_200_000_000)
    assert not track.active(track.captured_ns + 1_700_000_000)


def test_empty_search_selects_other_target_and_releases_expired_area(seq):
    seq._fallback_field_position = FieldPoint(0., 0.)
    seq._opponent = OpponentTrack(0, FieldPoint(550., 0.))
    for frame in range(1, 5):
        ns = frame*100_000_000
        seq._record_pose_history(ns, 0., 0.)
        scene = snapshot(frame, ns, observation(frame, ns, GroundPoint(550., 0.)),
                         observation(frame, ns, GroundPoint(650., 450.), box_x=60))
        seq._latest_heading_rad = 0.
        seq._latest_perception = scene
        seq._update_tracker(ns, scene)
    preferred = seq._find_approach_seed(ns)
    assert preferred is not None and preferred.ground_point.y == 450.
    decision = seq.step(ns, perception=scene, heading_rad=0., cumulative_distance_m=0.)
    assert decision.selected_track_id == preferred.track_id
    seq._opponent_config = replace(seq._opponent_config, switch_empty_target=False)
    assert seq._find_approach_seed(ns).ground_point.y == 0.
    seq._opponent_config = replace(seq._opponent_config, switch_empty_target=True)
    assert not seq._opponent_at_target(FieldPoint(550., 0.), 2_000_000_000)


@pytest.mark.parametrize("enabled", [True, False])
def test_d1_keeps_cargo_and_finishes_actual_d1_after_waypoint(seq, enabled):
    seq._opponent_config = replace(seq._opponent_config, detour_to_d1=enabled)
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    seq._safe_zone_phase = "align_d1_line"
    seq.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    goal = seq._safe_zone_d1_target()
    blocker = FieldPoint(goal.x*.5, (goal.y-1100)*.5)
    heading, distance, linear, angular = math.pi/2, 0., 0., 0.
    waypoint = None
    reached = False
    for ms in range(400, 18_000, 10):
        ns = ms*10**6
        if ms % 400 == 0:
            seq._opponent = OpponentTrack(ns - 400_000_000, blocker)
        seq.observe_grasp_motion(motion_sample(ns, count=round(distance*10000), gyro=round(angular*seq._motion_gyro_z_sign*1e6)))
        previous_state = seq.state
        decision = seq.step(ns, perception=None, heading_rad=heading, cumulative_distance_m=distance,
                            left_speed_feedback_m_s=linear-angular*.1,
                            right_speed_feedback_m_s=linear+angular*.1)
        heading += decision.angular_velocity_rad_s * .01
        distance += decision.linear_velocity_m_s * .01
        linear, angular = decision.linear_velocity_m_s, decision.angular_velocity_rad_s
        if seq._d1_waypoint:
            if waypoint:
                assert waypoint == seq._d1_waypoint
            waypoint = seq._d1_waypoint
        if decision.reason == "opponent_waypoint_reached_resume_d1":
            assert previous_state is MatchState.TRANSPORT_FORWARD
            assert seq._safe_zone_d1_target() == goal
            reached = True
        if seq._safe_zone_phase == "stopping_before_calibration":
            break
    assert bool(waypoint) == reached == enabled
    assert seq._safe_zone_phase == "stopping_before_calibration", (decision, seq.estimated_field_position)
    assert seq._transport_target_classes == (TargetClass.GREEN_SUPPLY,)
    assert math.hypot(seq.estimated_field_position.x-goal.x, seq.estimated_field_position.y-goal.y) < 110


def test_new_danger_on_waypoint_leg_forces_other_side(seq):
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    seq._safe_zone_phase = "forward_d1_line"
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._transport_forward_distance_m = 1.5
    seq._opponent = OpponentTrack(0, FieldPoint(50., -342.5))
    kwargs = dict(heading_rad=math.pi/2, cumulative_distance_m=0.)
    first = seq.step(400_000_000, perception=None, **kwargs)
    waypoint = seq._d1_waypoint
    assert first.soft_brake and waypoint is not None

    ns = 800_000_000
    # Blue appears halfway along the chosen leg, in current robot coordinates.
    danger = GroundPoint((waypoint.y + 1100)*.5, -waypoint.x*.5)
    scene = snapshot(1, ns, observation(1, ns, danger, target_class=TargetClass.BLUE_DANGER))
    second = seq.step(ns, perception=scene, **kwargs)
    assert second.soft_brake
    assert seq._d1_waypoint is not None and waypoint.x * seq._d1_waypoint.x < 0.


def test_stationary_opponent_at_d1_yields_then_resumes_on_expiry(seq):
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    seq._safe_zone_phase = "align_d1_line"
    seq.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    seq._opponent = OpponentTrack(0, seq._safe_zone_d1_target())
    for ms in range(400, 1700, 5):
        ns = ms*10**6
        seq.observe_grasp_motion(motion_sample(ns))
        decision = seq.step(ns, perception=None, heading_rad=0., cumulative_distance_m=0.,
                            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        if ms <= 1600:
            assert decision.soft_brake and "opponent_d1_no_clear_path" in decision.reason
        elif abs(decision.angular_velocity_rad_s) > 0:
            break
    assert 1600 < ms < 1695
    # Same region can block again once a fresh observation supports it.
    seq._opponent = OpponentTrack(ns, seq._safe_zone_d1_target())
    assert seq.step(ns+5_000_000, perception=None, heading_rad=0., cumulative_distance_m=0.).soft_brake


def test_real_turn_does_not_move_a_stationary_opponent(seq):
    config = load_runtime_config("configs/runtime.match.yaml")
    projector = config.build_geometry().ground_projector
    seq._fallback_field_position = FieldPoint(0., 0.)
    # Project an actual fixed ground point through the calibrated camera at both headings.
    for ms, heading in [(100, 0.), (450, .23)]:
        ns = ms*10**6
        seq._record_pose_history(ns, heading, 0.)
        pixel = projector.ground_to_pixel(GroundPoint(700*math.cos(heading), -700*math.sin(heading)))
        u, v = pixel.u/1.8, pixel.v/1.8+.5
        box = UndistortedBoundingBox(u-30, v-30, u+30, v)
        result = replace(remote(ms, 400), image_size=(1280,720), candidates=(OpponentCandidate(box,.9,{}),))
        seq.observe_opponent(result, projector, config.camera.image_size)
    assert seq._opponent.center.x == pytest.approx(860., abs=1.)
    assert seq._opponent.center.y == pytest.approx(0., abs=1.)
    assert math.hypot(seq._opponent.vx_mm_s, seq._opponent.vy_mm_s) < 1.


def test_opponent_arriving_during_approach_reselects_without_another_camera_frame(seq):
    seq._fallback_field_position = FieldPoint(0., 0.)
    for ms in (100, 200, 300):
        ns = ms*10**6
        seq._record_pose_history(ns, 0., 0.)
        scene = snapshot(ms, ns, observation(ms, ns, GroundPoint(550., 0.)),
                         observation(ms, ns, GroundPoint(650., 450.), box_x=60))
        seq._latest_heading_rad = 0.
        seq._latest_perception = scene
        seq._update_tracker(ns, scene)
    kwargs = dict(perception=scene, heading_rad=0., cumulative_distance_m=0.)
    initial = seq.step(ns, **kwargs)
    assert seq._green_target_field_point == FieldPoint(550., 0.)
    seq._opponent = OpponentTrack(0, FieldPoint(550., 0.))
    leave = seq.step(ns+5_000_000, **kwargs)
    assert leave.state is MatchState.SEARCH_CLUSTER and leave.reason == "opponent_at_target_reselect"
    chosen = seq.step(ns+10_000_000, **kwargs)
    assert chosen.selected_track_id != initial.selected_track_id
    assert seq._green_target_field_point == FieldPoint(650., 450.)


def test_service_loss_releases_loaded_d1_without_waiting_for_track_expiry(seq):
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    seq.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    seq._safe_zone_phase = "align_d1_line"
    seq._opponent = OpponentTrack(0, seq._safe_zone_d1_target())
    feedback = dict(heading_rad=0., cumulative_distance_m=0., perception=None,
                    left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    seq.observe_grasp_motion(motion_sample(400_000_000))
    assert seq.step(400_000_000, **feedback).reason.startswith("opponent_d1_no_clear_path")
    seq.forget_opponent()
    for ns in range(405_000_000, 500_000_000, 5_000_000):
        seq.observe_grasp_motion(motion_sample(ns))
        decision = seq.step(ns, **feedback)
        if decision.angular_velocity_rad_s:
            break
    assert decision.angular_velocity_rad_s and seq._safe_zone_phase == "align_d1_line"
    assert seq._transport_target_classes == (TargetClass.GREEN_SUPPLY,)
