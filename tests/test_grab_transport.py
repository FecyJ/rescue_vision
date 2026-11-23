from __future__ import annotations

import math

import numpy as np
import pytest

from rescue_vision.app import (
    GripperPosture,
    GrabTransportSequence,
    MatchState,
    MatchPreflight,
)
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import GroundPoint, UndistortedPixel
from rescue_vision.perception import (
    ClassProbabilities,
    ColorSegmentationStatus,
    PerceptionSnapshot,
    RoiColorSegmentation,
    TargetClass,
    TargetObservation,
    UndistortedBoundingBox,
)
from test_gripper_width_sequence import motion_sample


CONFIG_PATH = "configs/runtime.match.yaml"


def green_observation(
    frame_sequence: int,
    timestamp_ns: int,
    ground: GroundPoint,
    *,
    box_x: float = 10.0,
) -> TargetObservation:
    box = UndistortedBoundingBox(box_x, 10.0, box_x + 10.0, 20.0)
    segmentation = RoiColorSegmentation(
        candidate_class=TargetClass.GREEN_SUPPLY,
        status=ColorSegmentationStatus.ACCEPTED,
        roi_box=box,
        mask=np.full((10, 10), 255, dtype=np.uint8),
        color_fraction=1.0,
    )
    return TargetObservation(
        frame_sequence=frame_sequence,
        capture_timestamp_ns=timestamp_ns,
        result_timestamp_ns=timestamp_ns,
        image_size=(100, 100),
        model_target_class=TargetClass.GREEN_SUPPLY,
        target_class=TargetClass.GREEN_SUPPLY,
        class_probabilities=ClassProbabilities.from_top_class(
            TargetClass.GREEN_SUPPLY,
            1.0,
        ),
        detection_confidence=0.95,
        box=box,
        color_segmentation=segmentation,
        k0=UndistortedPixel(box_x + 5.0, 15.0),
        k0_confidence=0.95,
        ground_point=ground,
        quality=frozenset(),
    )


def snapshot(
    frame_sequence: int,
    timestamp_ns: int,
    *observations: TargetObservation,
) -> PerceptionSnapshot:
    return PerceptionSnapshot(
        frame_sequence=frame_sequence,
        capture_timestamp_ns=timestamp_ns,
        result_timestamp_ns=timestamp_ns,
        observations=tuple(observations),
        field_features=None,
    )


def make_flow() -> GrabTransportSequence:
    config = load_runtime_config(CONFIG_PATH)
    return config.build_grab_transport_sequence()


def start_flow(
    flow: GrabTransportSequence,
) -> None:
    flow.preflight(
        0,
        MatchPreflight(True, True, True, True, True, True),
    )
    flow.start(1)


def test_direct_flow_starts_at_origin_and_skips_startup_motion() -> None:
    flow = make_flow()

    assert flow.estimated_field_position is not None
    assert flow.estimated_field_position.x == 0.0
    assert flow.estimated_field_position.y == 0.0
    assert flow.INITIAL_HEADING_RAD == math.pi / 2.0
    start_flow(flow)

    assert flow.state is MatchState.SEARCH_CLUSTER
    first_search = flow.step(
        2,
        perception=None,
        heading_rad=math.pi / 2.0,
        cumulative_distance_m=0.0,
    )

    assert first_search.state is MatchState.SEARCH_CLUSTER
    assert first_search.linear_velocity_m_s == 0.0
    assert first_search.angular_velocity_rad_s < 0.0
    assert first_search.gripper_posture is GripperPosture.CLOSED


def test_direct_flow_remains_single_green_after_first_transport() -> None:
    flow = make_flow()
    flow._transport_count = 1

    assert flow.near_field_policy.allowed_classes == frozenset(
        (TargetClass.GREEN_SUPPLY,)
    )
    assert flow.near_field_policy.max_targets == 1


def test_direct_flow_sends_a_confirmed_single_green_to_transport() -> None:
    flow = make_flow()
    start_flow(flow)

    for frame_sequence in (1, 2):
        decision = flow.step(
            frame_sequence + 1,
            perception=snapshot(
                frame_sequence,
                frame_sequence + 1,
                green_observation(
                    frame_sequence,
                    frame_sequence + 1,
                    GroundPoint(600.0, 0.0),
                ),
            ),
            heading_rad=math.pi / 2.0,
            cumulative_distance_m=0.0,
        )

    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert decision.selected_track_id is not None
    assert decision.gripper_posture is GripperPosture.CLOSED


def test_only_final_push_keeps_gripper_open_after_normal_transport_close() -> None:
    from test_gripper_width_sequence import motion_sample

    flow = make_flow()
    start_flow(flow)
    flow.state = MatchState.TRANSPORT_RELEASE
    flow._safe_zone_phase = "closing_before_final_forward"
    flow._transport_forward_distance_m = 0.2
    for ms in range(0, 101, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    started = flow.step(
        100_000_000, perception=None, heading_rad=math.pi / 2.0,
        cumulative_distance_m=0.0, left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.,
    )
    assert started.state is MatchState.TRANSPORT_FORWARD
    assert started.gripper_posture is GripperPosture.OPEN
    assert started.linear_velocity_m_s > 0.0
    assert flow._safe_zone_phase == "forward_final_open"
    assert flow._action_settle_phase is None
    assert flow.safe_zone_motion_acceleration_limits is not None

    flow.observe_grasp_motion(motion_sample(110_000_000, count=10))
    pushing = flow.step(
        110_000_000, perception=None, heading_rad=math.pi / 2.0,
        cumulative_distance_m=.001, left_speed_feedback_m_s=.03, right_speed_feedback_m_s=.03,
    )
    assert pushing.state is MatchState.TRANSPORT_FORWARD
    assert pushing.linear_velocity_m_s > 0.0
    assert pushing.gripper_posture is GripperPosture.OPEN

    for ms in range(120, 1401, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000, count=2000))
        reached_endpoint = flow.step(
            ms * 1_000_000, perception=None, heading_rad=math.pi / 2.0,
            cumulative_distance_m=.2, left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.,
        )
        if ms < 1200:
            assert reached_endpoint.state is MatchState.TRANSPORT_FORWARD
            assert reached_endpoint.linear_velocity_m_s > 0.
        if reached_endpoint.state is MatchState.RETURN_BACKUP:
            break
    assert ms >= 1200
    assert reached_endpoint.state is MatchState.RETURN_BACKUP
    assert flow._safe_zone_phase == "idle"
    assert reached_endpoint.linear_velocity_m_s < 0.0
    assert reached_endpoint.gripper_posture is GripperPosture.PARALLEL


@pytest.mark.parametrize(
    ("phase", "expected_state", "expected_posture"),
    (
        ("opening_at_d2", MatchState.TRANSPORT_ALIGN_RED_ZONE, GripperPosture.OPEN),
        ("opening_after_transport", MatchState.RETURN_BACKUP, GripperPosture.PARALLEL),
    ),
)
def test_grab_transport_does_not_wait_for_servo_travel(
    phase: str,
    expected_state: MatchState,
    expected_posture: GripperPosture,
) -> None:
    flow = make_flow()
    start_flow(flow)
    flow._gripper_phase_started_ns = 2
    flow.state = MatchState.TRANSPORT_RELEASE
    flow._safe_zone_phase = phase

    decision = flow.step(
        3,
        perception=None,
        heading_rad=math.pi / 2.0,
        cumulative_distance_m=0.0,
    )

    assert decision.state is expected_state
    assert decision.gripper_posture is expected_posture


def test_grab_transport_does_not_wait_after_normal_transport_close() -> None:
    flow = make_flow()
    start_flow(flow)
    flow.state = MatchState.TRANSPORT_CLOSE_GRIPPER
    flow._gripper_phase_started_ns = 2
    flow.observe_grasp_motion(motion_sample(3))

    decision = flow.step(
        3,
        perception=None,
        heading_rad=math.pi / 2.0,
        cumulative_distance_m=0.0,
        left_speed_feedback_m_s=0.0,
        right_speed_feedback_m_s=0.0,
    )

    assert decision.state is MatchState.GRASP_RETREAT
    assert decision.linear_velocity_m_s == -load_runtime_config(CONFIG_PATH).motion.max_linear_velocity_m_s
    assert decision.gripper_posture is GripperPosture.CLOSED


def test_direct_flow_does_not_fall_back_to_breakup_for_a_cluster() -> None:
    flow = make_flow()
    start_flow(flow)

    for frame_sequence in (1, 2):
        decision = flow.step(
            frame_sequence + 1,
            perception=snapshot(
                frame_sequence,
                frame_sequence + 1,
                green_observation(
                    frame_sequence,
                    frame_sequence + 1,
                    GroundPoint(600.0, 0.0),
                    box_x=10.0,
                ),
                green_observation(
                    frame_sequence,
                    frame_sequence + 1,
                    GroundPoint(620.0, 0.0),
                    box_x=30.0,
                ),
            ),
            heading_rad=math.pi / 2.0,
            cumulative_distance_m=0.0,
        )

    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.linear_velocity_m_s == 0.0
    assert decision.reason.startswith("search_cluster_")
