from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import FieldPoint
from test_gripper_width_sequence import motion_sample, prep, sequence, start
from test_match_near_field import _sequence
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('classes', [(O,), (G, K)])
def test_checked_endpoint_closes_before_delayed_entry_then_advances_on_actual_cargo(
    poll_ms, delay_ms, period_ms, classes,
):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow._started = True
    flow.near_camera_control = True
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select(tuple(target(i + 1, cls=cls, y=i * 40 - 20)
                                   for i, cls in enumerate(classes))).plan
    start(pickup, plan)
    latest = preparation = None
    close_ms = advanced_ms = None
    endpoint_ms = 300
    physical_stop_ms = 350
    for ms in range(poll_ms, 3500, poll_ms):
        now = ms * 1_000_000
        distance = plan.forward_distance_mm / 1000 * min(ms / endpoint_ms, 1)
        if ms % 10 == 0:
            # Braking retains real encoder travel until 350 ms. A zero command
            # at 300 ms must not allow closure before that travel ends.
            flow.observe_grasp_motion(motion_sample(now, count=min(ms, physical_stop_ms) * 10))
        if ms == 320:
            # A background preparation returns between captures, after the
            # already checked action started. It cannot restart this action.
            preparation = replace(prep(plan), prepared_timestamp_ns=now,
                                  result_timestamp_ns=now)
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture_ms = ms - delay_ms
            actual = classes if close_ms is not None and capture_ms >= close_ms + 100 else ()
            latest = near(ms, actual, capture_ms=capture_ms)
            if capture_ms // period_ms % 2:
                latest = replace(latest, targets=latest.targets + near(
                    ms, (G, O, B), inside=False, enclosed=False, capture_ms=capture_ms).targets)
        decision = flow.step(now, perception=None, near_observation=latest,
            near_field_preparation=preparation, cumulative_distance_m=distance,
            heading_rad=0.0, left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
        if pickup.state is State.STOPPING:
            assert decision.linear_velocity_m_s == 0 and pickup.result is None
            diagnostic = pickup.near_entry_diagnostic(now, latest)
            assert all(key in diagnostic for key in (
                'capture_age_ms=', 'ready_age_ms=', 'entry_confirmed=0/1',
                'stationary_since_ms=', 'deadline_ns='))
        if pickup.state is State.VERIFY_CARGO:
            close_ms = close_ms or ms
            assert pickup.result is None and flow.carried_target_count == 0
            assert physical_stop_ms <= close_ms <= physical_stop_ms + 100
            assert pickup.active_plan is plan
        if decision.state is not MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            advanced_ms = ms
            assert pickup.result.capture_confirmed
            assert flow._transport_target_classes == classes
            assert latest.captured_timestamp_ns >= pickup._near_capture_floor_ns
            break
    assert close_ms is not None and advanced_ms is not None
    assert advanced_ms <= close_ms + 100 + delay_ms + 2 * period_ms
    moving = flow.step((advanced_ms + poll_ms) * 1_000_000, perception=None,
        cumulative_distance_m=distance, heading_rad=0.0,
        left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
    assert moving.linear_velocity_m_s != 0 or moving.angular_velocity_rad_s != 0


def test_late_entry_result_does_not_restart_stop_deadline_or_require_another_capture():
    pickup = sequence(near_camera_control=True)
    plan = selector().select((target(cls=O),)).plan
    start(pickup, plan)
    distance = plan.forward_distance_mm / 1000
    pickup.step(200_000_000, None, cumulative_distance_m=distance)
    deadline = pickup._near_wait_deadline_ns
    result = near(300, (O,), enclosed=False, capture_ms=250)
    waiting = pickup.step(300_000_000, None, cumulative_distance_m=distance, near_observation=result)
    assert waiting.state is State.STOPPING
    assert pickup._phase_ns == 200_000_000 and pickup._near_wait_deadline_ns == deadline
    pickup.observe_motion(motion_sample(310_000_000))
    pickup.observe_motion(motion_sample(320_000_000))
    closed = pickup.step(325_000_000, None, cumulative_distance_m=distance, near_observation=result)
    assert closed.gripper_angles_deg == pickup.closed_angles
    assert pickup.result is not None and not pickup.result.capture_confirmed


def test_checked_endpoint_rejects_danger_from_post_close_frame():
    pickup = sequence(near_camera_control=True)
    plan = selector().select((target(),)).plan
    start(pickup, plan)
    distance = plan.forward_distance_mm / 1000
    pickup.step(200_000_000, None, cumulative_distance_m=distance)
    pickup.observe_motion(motion_sample(210_000_000))
    pickup.observe_motion(motion_sample(220_000_000))
    pickup.step(225_000_000, None, cumulative_distance_m=distance)
    assert pickup.result is None
    old = pickup.step(350_000_000, None, cumulative_distance_m=distance,
                      near_observation=near(350, (G, B), capture_ms=224))
    assert old.state is State.VERIFY_CARGO and pickup.result is None
    danger = pickup.step(400_000_000, None, cumulative_distance_m=distance,
                         near_observation=near(400, (G, B), capture_ms=350))
    assert danger.state is State.ABORTED and 'blue_danger' in danger.reason
    assert pickup.result is None


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_empty_endpoint_times_out_and_does_not_restart_same_region_with_new_id(
    poll_ms, delay_ms, period_ms,
):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._started = True
    flow.near_camera_control = True
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select((target(cls=O),)).plan
    point = plan.members[0].observation.ground_point
    flow._latest_heading_rad = 0.0
    flow._adopt_grasp_task(0, track_id=1, target_class=O, point=point,
                          field=FieldPoint(point.x, point.y))
    flow.grasp_task.core = plan.members
    start(pickup, plan)
    latest = None
    for ms in range(poll_ms, 3000, poll_ms):
        now = ms * 1_000_000
        distance = plan.forward_distance_mm / 1000 * min(ms / 300, 1)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now, count=min(ms, 350) * 10))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            latest = near(ms, (), capture_ms=ms - delay_ms)
        decision = flow.step(now, perception=None, near_observation=latest,
                             cumulative_distance_m=distance, heading_rad=0.0)
        if decision.state is MatchState.SEARCH_CLUSTER:
            assert pickup.result is None and flow.carried_target_count == 0
            assert decision.angular_velocity_rad_s != 0
            break
    else:
        pytest.fail('empty checked endpoint did not exit to an actual search action')
    failure = flow._near_field_failures[-1]
    assert failure.field_point is not None
    position = flow.estimated_field_position
    for retry_ms in range(ms + period_ms, ms + 4 * period_ms, period_ms):
        now = retry_ms * 1_000_000
        flow._record_pose_history(now, 0.0, distance)
        flow._tracker.reset()
        observation = target(retry_ms, cls=O, x=failure.field_point.x - position.x,
            y=failure.field_point.y - position.y, frame=retry_ms,
            timestamp=now - delay_ms * 1_000_000).observation
        flow._tracker.update(observation.capture_timestamp_ns, (observation,))
        assert flow._target_attempt_blocked(flow._tracker.tracks[0], now)
        assert flow._find_approach_seed(now) is None
