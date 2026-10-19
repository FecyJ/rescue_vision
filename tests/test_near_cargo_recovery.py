from __future__ import annotations
from dataclasses import replace
import math
import numpy as np
import pytest
from rescue_vision.app.match import MatchState, GripperPosture
from rescue_vision.geometry.types import FieldPoint, GroundPoint, UndistortedPixel, RawPixel
from rescue_vision.perception import TargetClass, UndistortedBoundingBox
from rescue_vision.perception.near_camera import NearTargetEvidence, NearCameraObservation
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.localization import FieldPose2D
from test_match import observation, snapshot, make_sequence, start_sequence, safe_zone_snapshot_for_pose
from test_match_near_field import _sequence, _complete_supply_pickup
from test_near_field_grasp import target
from test_gripper_width_sequence import motion_sample
G, K, O, B = TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE, TargetClass.ORANGE_INJURED, TargetClass.BLUE_DANGER


SINGLE_SUPPLY_AREA_PX = (192858.0, 40792.0)


def cargo_observation(frame, capture, result, colors):
    # Each synthetic object contributes just over one 80% remainder boundary.
    # Raw pixel replay tests separately exercise measured reference areas.
    targets = tuple(NearTargetEvidence(c, RawPixel(400, 450), (), (),
                    SINGLE_SUPPLY_AREA_PX[0 if c is G else 1] * .85 if c in {G,K} else 1000, .9, True, (),
                    inside_gripper=True, inside_closed_gripper=True, inside_closure=True,
                    gripper_overlap_fraction=1.0, closed_overlap_fraction=1.0)
                    for c in colors)
    return NearCameraObservation("near", frame, capture, result, (820,616), targets, None, None, (), 50, SINGLE_SUPPLY_AREA_PX)


def orange_detection(frame, capture, box, *, k0=None):
    detected = observation(frame, capture, GroundPoint(200, 0), target_class=O)
    roi_box = UndistortedBoundingBox(
        math.floor(box.x_min), math.floor(box.y_min),
        math.ceil(box.x_max), math.ceil(box.y_max),
    )
    return replace(
        detected,
        box=box,
        k0=(
            UndistortedPixel((box.x_min + box.x_max) / 2, box.y_max)
            if k0 is None
            else k0
        ),
        color_segmentation=replace(
            detected.color_segmentation,
            roi_box=roi_box,
            mask=np.full(
                (
                    int(roi_box.y_max - roi_box.y_min),
                    int(roi_box.x_max - roi_box.x_min),
                ),
                255,
                dtype=np.uint8,
            ),
        ),
    )



@pytest.mark.parametrize('count', [2, 3])
def test_two_leaves_one_slot_and_three_skips_supplement(count):
    seq = _sequence(transports=1)
    seq._latest_heading_rad = 0.0
    members = tuple(target(i=i+1, x=300, y=(i-(count-1)/2)*30) for i in range(count))
    decision = _complete_supply_pickup(seq, members)
    assert seq.carried_target_count == count
    if count == 3:
        assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
        assert not seq._can_greedy_pickup()
    else:
        assert decision.state is MatchState.TRANSPORT_GREEDY_SCAN
        assert seq.near_field_policy.max_targets == 1
        seq._begin_near_field_grasp(400_000_000)
        decision = _complete_supply_pickup(seq, (target(i=9, x=300, timestamp=400_000_000),), now=400_000_000)
        assert seq.carried_target_count == 3
        assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE



@pytest.mark.parametrize('transports', [0, 1])
@pytest.mark.parametrize('blue_bbox_only', [False, True])
@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_delayed_near_conflict_opens_reverses_250mm_then_tries_locked_breakup(poll_ms, delay_ms, period_ms, blue_bbox_only, transports):
    seq = _sequence(transports=transports)
    seq._started = True
    seq.config = replace(seq.config, green_max_age_ms=1200)
    seq._transport_target_classes = (G,) if transports == 0 else (G, K)
    seq._cargo_capture_floor_ns = 0
    seq.state = MatchState.TRANSPORT_GREEDY_SCAN
    seq._greedy_started_ns = 0
    latest = latest_near = None
    distance = 0.0
    velocity = 0.0
    opened = reversed_at = None
    for ms in range(poll_ms, 8000, poll_ms):
        now = ms * 1_000_000
        distance += velocity * poll_ms / 1000
        if ms % 10 == 0:
            seq.observe_grasp_motion(replace(motion_sample(now), left_encoder_count=round(distance * 10000), right_encoder_count=round(distance * 10000)))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            frame = (ms-delay_ms)//period_ms + 1
            latest_near = cargo_observation(frame, now-delay_ms*1_000_000, now, {G, B})
            latest = replace(snapshot(frame, now-delay_ms*1_000_000), result_timestamp_ns=now, timing=None)
            if blue_bbox_only:
                capture = now - delay_ms * 1_000_000
                blue = replace(orange_detection(frame, capture, UndistortedBoundingBox(30, 60, 40, 70)),
                               model_target_class=B, target_class=B, ground_point=None)
                latest_near = cargo_observation(frame, capture, now, {G})
                latest = replace(snapshot(frame, capture), observations=(blue,))
        decision = seq.step(now, perception=latest, near_observation=latest_near, heading_rad=0.0, cumulative_distance_m=distance,
                            left_speed_feedback_m_s=velocity, right_speed_feedback_m_s=velocity)
        velocity = decision.linear_velocity_m_s
        if blue_bbox_only:
            assert decision.gripper_posture is GripperPosture.CLOSED
            assert decision.state is MatchState.TRANSPORT_GREEDY_SCAN
            assert decision.angular_velocity_rad_s != 0
            if ms >= delay_ms + 2 * period_ms:
                return
            continue
        if decision.state is MatchState.MISGRASP_OPEN:
            opened = opened or ms
            assert decision.gripper_posture is GripperPosture.OPEN
        if velocity < 0:
            reversed_at = reversed_at or ms
            assert decision.gripper_posture is GripperPosture.OPEN
        if decision.reason == 'misgrasp_released_backed_breakup_locked_group':
            assert -distance == pytest.approx(seq.config.misgrasp_backup_distance_m + seq.config.misgrasp_recheck_distance_m, abs=0.004)
            assert seq.carried_target_count == 0
            assert decision.angular_velocity_rad_s == 0
            assert decision.state is MatchState.BREAKUP_SETTLE
            assert seq._misgrasp_release_pose.position.x == pytest.approx(-seq.config.misgrasp_recheck_distance_m * 1000, abs=4)
            assert seq._misgrasp_release_pose.position.y == 0
            break
    else:
        pytest.fail(f'No recovery progress: {decision}')
    assert opened <= delay_ms + period_ms
    assert reversed_at - opened < 400
    # 旧冲突帧仍在，也不能重新启动开爪/后退；同区域须重新检测选组。
    decision = seq.step(now+poll_ms*1_000_000, perception=latest, near_observation=latest_near, heading_rad=0.0,
                        cumulative_distance_m=distance, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert decision.state is MatchState.BREAKUP_SETTLE
    assert decision.angular_velocity_rad_s == 0
    # 没有物块几何时，短窗口内退出；旧颜色帧不能重新启动同一次误夹。
    exit_started_ms = ms
    for ms in range(ms + 2 * poll_ms, ms + 2000, poll_ms):
        now = ms * 1_000_000
        seq.observe_grasp_motion(replace(motion_sample(now), left_encoder_count=round(distance * 10000), right_encoder_count=round(distance * 10000)))
        decision = seq.step(now, perception=latest, near_observation=latest_near, heading_rad=0.0,
                            cumulative_distance_m=distance, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
        if decision.state is MatchState.SEARCH_CLUSTER and decision.angular_velocity_rad_s != 0:
            break
    else:
        pytest.fail(f'No bounded no-plan exit: {decision}')
    # 本次窗口容纳已测得的处理延迟与两帧间隔，不能随轮询重新延长。
    assert ms - exit_started_ms <= (seq._breakup_no_plan_budget_ms
                                   + seq.config.safe_zone_calibration_stop_confirm_time_s * 1000
                                   + 2 * poll_ms)
    assert seq._breakup_no_plan_budget_ms <= max(
        seq.config.breakup_no_plan_reobserve_ms, delay_ms + 2 * period_ms)
    assert not seq._misgrasp_breakup_active



@pytest.mark.parametrize('transports', [0, 1])
@pytest.mark.parametrize('confirmation_frames', [1, 3])
@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_misgrasp_directly_breaks_up_front_group(poll_ms, delay_ms, period_ms, transports, confirmation_frames, monkeypatch):
    seq = _sequence(transports=transports)
    seq._started = True
    seq.config = replace(seq.config, green_max_age_ms=1200,
                         breakup_confirmation_frames=confirmation_frames)
    seq._transport_target_classes = (G,) if transports == 0 else (G, K)
    seq._cargo_capture_floor_ns = 0
    seq.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    seq._safe_zone_phase = 'align_d1_line'
    latest = latest_near = None
    distance = velocity = 0.0
    for ms in range(poll_ms, 8000, poll_ms):
        now = ms * 1_000_000
        distance += velocity * poll_ms / 1000
        if ms % 10 == 0:
            count = round(distance * 10000)
            seq.observe_grasp_motion(replace(motion_sample(now), left_encoder_count=count,
                                             right_encoder_count=count))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            frame = (ms-delay_ms)//period_ms + 1
            latest_near = cargo_observation(frame, now-delay_ms*1_000_000, now, {G, B})
            latest = replace(snapshot(frame, now-delay_ms*1_000_000), result_timestamp_ns=now, timing=None)
        decision = seq.step(now, perception=latest, near_observation=latest_near, heading_rad=0.0,
                            cumulative_distance_m=distance,
                            left_speed_feedback_m_s=velocity, right_speed_feedback_m_s=velocity)
        velocity = decision.linear_velocity_m_s
        if decision.reason == 'misgrasp_released_backed_breakup_locked_group':
            break
    else:
        pytest.fail(f'Did not exit misgrasp: {decision}')
    assert -distance == pytest.approx(seq.config.misgrasp_backup_distance_m + seq.config.misgrasp_recheck_distance_m, abs=0.004)
    assert seq.carried_target_count == 0
    assert decision.state is MatchState.BREAKUP_SETTLE
    assert decision.angular_velocity_rad_s == 0
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert seq._misgrasp_breakup_active
    assert not seq._near_field_failures
    if transports == 0:
        assert seq.near_field_policy.allowed_classes == frozenset({G})
        assert seq.near_field_policy.max_targets == 1

    def unexpected_decision(*args, **kwargs):
        pytest.fail("Misgrasp exit must not search, regrasp, or compare other targets")

    monkeypatch.setattr(seq, '_step_dynamic_cluster_search', unexpected_decision)
    monkeypatch.setattr(seq, '_try_dynamic_grasp', unexpected_decision)
    monkeypatch.setattr(seq, '_begin_near_field_grasp', unexpected_decision)
    exit_ms = ms
    for elapsed_ms in range(poll_ms, 3500, poll_ms):
        now = (exit_ms + elapsed_ms) * 1_000_000
        if (exit_ms + elapsed_ms) % 10 == 0:
            count = round(distance * 10000)
            seq.observe_grasp_motion(replace(motion_sample(now), left_encoder_count=count,
                                             right_encoder_count=count))
        if elapsed_ms >= delay_ms and (elapsed_ms - delay_ms) % period_ms == 0:
            frame = 100 + (elapsed_ms - delay_ms) // period_ms
            capture_ns = now - delay_ms * 1_000_000
            # A tempting alternative and flickering peripheral block must not
            # divert the released core. IDs can also change without restarting.
            seq._tracker._tracks = {
                t.track_id + 100: replace(t, track_id=t.track_id + 100)
                for t in seq._tracker.tracks
            }
            seq._tracker._next_track_id += 100
            members = [observation(frame, capture_ns, GroundPoint(120 - distance * 1000, 0)),
                       observation(frame, capture_ns, GroundPoint(450, 230), box_x=60)]
            if frame % 2 == 0:
                members.append(observation(frame, capture_ns,
                    GroundPoint(115 - distance * 1000, 70), target_class=K, box_x=40))
            latest = replace(snapshot(frame, capture_ns, *members),
                             result_timestamp_ns=now, timing=None)
        decision = seq.step(now, perception=latest, near_observation=latest_near, heading_rad=0.0,
                            cumulative_distance_m=distance,
                            left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
        assert decision.state in {MatchState.BREAKUP_SETTLE, MatchState.BREAKUP_FORWARD}
        assert decision.angular_velocity_rad_s == 0
        assert decision.gripper_posture is GripperPosture.CLOSED
        if decision.linear_velocity_m_s > 0:
            break
    else:
        pytest.fail(f'No bounded forward breakup: {decision}; {seq.cluster_diagnostic(now)}')
    assert elapsed_ms < 2500
    assert seq._breakup_plan.aim_field.x == pytest.approx(120)
    assert seq._breakup_plan.aim_field.y == pytest.approx(0)
    assert len(seq._breakup_reference_frames) == confirmation_frames
    assert seq._breakup_plan.approach_distance_mm == 0



@pytest.mark.parametrize('mode', ['motion', 'invalid', 'stale', 'duplicate'])
def test_recovery_does_not_reverse_without_real_stationary_telemetry(mode):
    seq = _sequence(transports=1)
    seq._latest_heading_rad = 0.0
    seq._begin_misgrasp_recovery(0, 'blue')
    seq.observe_grasp_motion(motion_sample(10_000_000))
    seq.observe_grasp_motion(motion_sample(20_000_000))
    now = 200_000_000
    if mode == 'motion':
        seq.observe_grasp_motion(motion_sample(now, count=1))
    elif mode == 'invalid':
        seq.observe_grasp_motion(motion_sample(now, flags=SensorFlags(0)))
    elif mode == 'duplicate':
        seq.observe_grasp_motion(replace(motion_sample(now), sample_timestamp_us=20_000))
    else:
        now = 5_000_000_000
    decision = seq._step_misgrasp_recovery(now, 0.0)
    assert decision.linear_velocity_m_s == 0
    assert decision.state is MatchState.MISGRASP_OPEN



@pytest.mark.parametrize('side,missing', [(-1, 1), (1, 2)])
def test_safe_zone_calibrates_with_only_opposite_pair_and_full_bbox(side, missing):
    seq = make_sequence(initial_field_position=FieldPoint(side*165, 700))
    seq.config = replace(seq.config, safe_zone_fallback_target_field=FieldPoint(side*165, 1137))
    start_sequence(seq)
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi/2
    pose = FieldPose2D(FieldPoint(side*165, 700), math.pi/2)
    from rescue_vision.perception import UndistortedBoundingBox
    seq._safe_zone_stop_since_ns = 1
    for frame in range(1, 3):
        snap = safe_zone_snapshot_for_pose(frame, frame*100, pose)
        zone = snap.field_features.safe_zones[0]
        name = 'image_left_landmark' if missing == 1 else 'image_right_landmark'
        zone = replace(zone, box=UndistortedBoundingBox(10 if side < 0 else 30, 10, 70 if side < 0 else 90, 90),
                       **{name: replace(getattr(zone, name), ground=None, undistorted=None, confidence=0.0)})
        seq._latest_perception = replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))
        assert seq._safe_zone_has_required_ground_keypoints(zone)
        assert seq._safe_zone_required_points_visible(zone)
        assert seq._collect_safe_zone_key_sample(frame*100)
        assert not seq._collect_safe_zone_key_sample(frame*100)
    assert seq._lock_safe_zone_calibration_plan(500)
    assert seq.safe_zone_calibration_pose.position.x == pytest.approx(pose.position.x)
    assert seq.safe_zone_calibration_pose.heading_rad == pytest.approx(pose.heading_rad)
    assert len(seq._safe_zone_calibration_pose.used_roles) == 2
