from __future__ import annotations

import math
import sys
from dataclasses import replace
from enum import Enum

import numpy as np
import pytest

from rescue_vision.app.breakup_planner import BreakupPlan

from rescue_vision.app import (
    GripperPosture,
    MatchSequence,
    MatchState,
    MatchPreflight,
    MatchStartArea,
    configure_match_start_area,
)
from rescue_vision.config import MatchRuntimeConfig, load_runtime_config
from rescue_vision.config.near_field_grasp import NearFieldGraspConfig
from rescue_vision.geometry.types import FieldPoint, GroundPoint, UndistortedPixel
from rescue_vision.localization import (
    FieldPose2D,
    SafeZoneCornerLocalizer,
    normalize_angle,
)
from rescue_vision.perception import (
    ClassProbabilities,
    ColorSegmentationStatus,
    FieldFeatureDetectionResult,
    FieldPoseKeypoint,
    PerceptionSnapshot,
    RoiColorSegmentation,
    SafeZoneColor,
    SafeZoneObservation,
    TargetClass,
    TargetObservation,
    UndistortedBoundingBox,
)
from rescue_vision.tracking import MultiTargetTracker, TrackingConfig
from rescue_vision.world import (
    PhysicalRegionKind,
    PhysicalStaticRegion,
    StaticFieldMap,
    StaticSafeZoneLandmarks,
    TeamColor,
    default_static_field_map,
)


def observation(
    frame_sequence: int,
    timestamp_ns: int,
    ground: GroundPoint,
    *,
    target_class: TargetClass = TargetClass.GREEN_SUPPLY,
    box_x: float = 10.0,
) -> TargetObservation:
    box = UndistortedBoundingBox(box_x, 10.0, box_x + 10.0, 20.0)
    segmentation = RoiColorSegmentation(
        candidate_class=target_class,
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
        model_target_class=target_class,
        target_class=target_class,
        class_probabilities=ClassProbabilities.from_top_class(target_class, 1.0),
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
    *observations_: TargetObservation,
) -> PerceptionSnapshot:
    return PerceptionSnapshot(
        frame_sequence=frame_sequence,
        capture_timestamp_ns=timestamp_ns,
        result_timestamp_ns=timestamp_ns,
        observations=tuple(observations_),
        field_features=None,
    )


def safe_zone_snapshot(
    frame_sequence: int,
    timestamp_ns: int,
    k0: GroundPoint | None,
    k1: GroundPoint | None,
    k2: GroundPoint | None,
    *,
    box: UndistortedBoundingBox | None = None,
    image_size: tuple[int, int] = (100, 100),
) -> PerceptionSnapshot:
    box = box or UndistortedBoundingBox(10.0, 10.0, 90.0, 90.0)

    def keypoint(ground: GroundPoint | None) -> FieldPoseKeypoint:
        if ground is None:
            return FieldPoseKeypoint(None, None, 0.0)
        return FieldPoseKeypoint(UndistortedPixel((box.x_min + box.x_max) / 2, 50.0), ground, 0.9)

    zone = SafeZoneObservation(
        box,
        keypoint(k0),
        keypoint(k1),
        keypoint(k2),
        SafeZoneColor.RED,
        0.9,
        frozenset(),
    )
    features = FieldFeatureDetectionResult(
        frame_sequence,
        timestamp_ns,
        timestamp_ns,
        image_size,
        (zone,),
        None,
    )
    return PerceptionSnapshot(
        frame_sequence,
        timestamp_ns,
        timestamp_ns,
        (),
        features,
    )


def field_to_ground(pose: FieldPose2D, point: FieldPoint) -> GroundPoint:
    delta_x = point.x - pose.position.x
    delta_y = point.y - pose.position.y
    cosine = math.cos(pose.heading_rad)
    sine = math.sin(pose.heading_rad)
    return GroundPoint(
        cosine * delta_x + sine * delta_y,
        -sine * delta_x + cosine * delta_y,
    )


def safe_zone_snapshot_for_pose(
    frame_sequence: int,
    timestamp_ns: int,
    pose: FieldPose2D,
) -> PerceptionSnapshot:
    return safe_zone_snapshot(
        frame_sequence,
        timestamp_ns,
        field_to_ground(pose, FieldPoint(0.0, 1137.0)),
        field_to_ground(pose, FieldPoint(-330.0, 1137.0)),
        field_to_ground(pose, FieldPoint(330.0, 1137.0)),
    )


def make_static_map() -> StaticFieldMap:
    return StaticFieldMap(
        default_static_field_map().center_cross,
        (
            PhysicalStaticRegion(
                "field",
                PhysicalRegionKind.FIELD,
                (
                    FieldPoint(-1500.0, -1500.0),
                    FieldPoint(1500.0, -1500.0),
                    FieldPoint(1500.0, 1500.0),
                    FieldPoint(-1500.0, 1500.0),
                ),
            ),
        ),
        (
            StaticSafeZoneLandmarks(
                TeamColor.RED,
                FieldPoint(0.0, 1137.0),
                FieldPoint(-330.0, 1137.0),
                FieldPoint(330.0, 1137.0),
                True,
                True,
            ),
            StaticSafeZoneLandmarks(
                TeamColor.BLUE,
                FieldPoint(0.0, -1137.0),
                FieldPoint(330.0, -1137.0),
                FieldPoint(-330.0, -1137.0),
                True,
                True,
            ),
        ),
    )


def runtime_config(**overrides: object) -> MatchRuntimeConfig:
    values: dict[str, object] = {
        "enabled": True,
        # Explicit multi-frame mode retains coverage of bounded confirmation.
        "safe_zone_calibration_confirmation_frames": 2,
        "opportunistic_single_green_enabled": True,
        "green_grab_offset_mm": 150.0,
        "safe_zone_fallback_target_field": FieldPoint(-165.0, 1137.0),
        # Most state-transition tests focus on the following action. The
        # dataclass default still gates on three frames, so pin the production
        # single-frame value explicitly here.
        "green_alignment_stable_frames": 1,
    }
    values.update(overrides)
    return MatchRuntimeConfig(**values)  # type: ignore[arg-type]


def make_sequence(
    *, config: MatchRuntimeConfig | None = None,
    initial_field_position: FieldPoint | None = FieldPoint(0.0, 0.0),
    team_color: TeamColor = TeamColor.RED,
    near_field_grasp_config: NearFieldGraspConfig | None = None,
) -> MatchSequence:
    runtime = config or runtime_config()
    return MatchSequence(
        runtime,
        tracker=MultiTargetTracker(
            TrackingConfig(
                confirmation_hits=2,
                max_association_ground_mm=250.0,
                min_association_iou=0.1,
                max_coast_ms=600.0,
                confidence_decay_per_second=0.8,
                min_confidence=0.15,
            )
        ),
        gripper_full_travel_time_s=1.0,
        team_color=team_color,
        safe_zone_corner_localizer=SafeZoneCornerLocalizer(make_static_map()),
        static_map=make_static_map(),
        near_field_grasp_config=near_field_grasp_config,
        breakup_target_geometry=load_runtime_config("configs/runtime.match.yaml").perception.target_ground_geometry,
        initial_field_position=initial_field_position,
    )



def inject_breakup_plan(sequence, *, heading=0.0, approach=100.0):
    sequence._breakup_plan = BreakupPlan((1, 2), (1, 2), 1, GroundPoint(450,0), heading,
        approach, sequence.config.breakup_forward_distance_m*1000,
        0.0, 80., 0, 1,
        (FieldPoint(450,0), FieldPoint(480,0)), FieldPoint(450,0), 160.)
    sequence._breakup_forward_base_distance_m = sequence._breakup_backward_base_distance_m = 0.
    sequence._cluster_approach_base_distance_m = 0.
    sequence._breakup_retreat_mm = 0.0

def start_sequence(sequence: MatchSequence) -> None:
    ready = sequence.preflight(
        0,
        MatchPreflight(True, True, True, True, True, True),
    )
    assert ready.state is MatchState.PREFLIGHT
    sequence.start(1)
    sequence._started = True
    sequence.state = MatchState.SEARCH_CLUSTER


def test_all_start_areas_use_yaml_poses_without_changing_team_route() -> None:
    base = load_runtime_config("configs/runtime.match.yaml")
    expected = {
        MatchStartArea.AREA_1: (FieldPoint(-1350.0, 1350.0), -math.pi / 4.0),
        MatchStartArea.AREA_2: (FieldPoint(1350.0, 1350.0), -3.0 * math.pi / 4.0),
        MatchStartArea.AREA_3: (FieldPoint(-1350.0, -1350.0), math.pi / 4.0),
        MatchStartArea.AREA_4: (FieldPoint(1350.0, -1350.0), 3.0 * math.pi / 4.0),
    }

    for area, (position, heading_rad) in expected.items():
        configured = configure_match_start_area(base, area)
        assert configured.match.start_area == int(area.value)
        assert configured.localization.fusion.initial_pose.position == position
        assert configured.localization.fusion.initial_pose.heading_rad == pytest.approx(
            heading_rad
        )
        assert configured.world.team_color is base.world.team_color
        assert (
            configured.match.safe_zone_fallback_target_field
            == base.match.safe_zone_fallback_target_field
        )
        assert (
            configured.match.safe_zone_injured_target_field
            == base.match.safe_zone_injured_target_field
        )
        assert configured.world.static_map is base.world.static_map

    area_4_sequence = MatchSequence.from_app_config(base, start_area=4)
    assert area_4_sequence._team_color is TeamColor.RED
    assert area_4_sequence.estimated_field_position == FieldPoint(1350.0, -1350.0)
    assert area_4_sequence._safe_zone_transport_endpoint() == FieldPoint(-130.0, 1115.0)


def test_start_area_pose_has_no_python_coordinate_or_heading_authority() -> None:
    base = load_runtime_config("configs/runtime.match.yaml")
    custom_area_4 = replace(
        base.match.start_pose(4),
        pose=FieldPose2D(FieldPoint(1201.0, -1299.0), math.radians(123.0)),
    )
    custom = replace(
        base,
        match=replace(
            base.match,
            start_poses=tuple(
                custom_area_4 if item.area == 4 else item
                for item in base.match.start_poses
            ),
        ),
    )

    configured = configure_match_start_area(custom, MatchStartArea.AREA_4)

    assert configured.localization.fusion.initial_pose == custom_area_4.pose
    sequence = MatchSequence.from_app_config(configured)
    assert sequence.estimated_field_position == custom_area_4.pose.position

    same_area = configure_match_start_area(
        replace(configured, localization=base.localization), MatchStartArea.AREA_4
    )
    assert same_area.localization.fusion.initial_pose == custom_area_4.pose


@pytest.mark.parametrize(
    ("team_color", "endpoint", "position"),
    [
        (TeamColor.RED, FieldPoint(-165.0, 1137.0), FieldPoint(80.0, 700.0)),
        (TeamColor.BLUE, FieldPoint(165.0, -1137.0), FieldPoint(-80.0, -700.0)),
    ],
)
def test_transport_already_beyond_d1_calibrates_in_place(
    team_color: TeamColor,
    endpoint: FieldPoint,
    position: FieldPoint,
) -> None:
    sequence = make_sequence(
        config=runtime_config(
            safe_zone_fallback_target_field=endpoint,
            safe_zone_calibration_min_offset_mm=300.0,
            safe_zone_calibration_start_offset_mm=500.0,
        ),
        initial_field_position=position,
        team_color=team_color,
    )
    start_sequence(sequence)

    decision = sequence._start_safe_zone_transport(
        10,
        transport_opened=False,
        posture=GripperPosture.CLOSED,
        reason="would_start_d1_line",
    )

    assert decision.reason == "gripper_closed_already_beyond_d1_start_calibration"
    assert decision.state is MatchState.TRANSPORT_RELEASE
    assert decision.linear_velocity_m_s == 0.0
    assert sequence.safe_zone_route_phase == "stopping_before_calibration"


@pytest.mark.parametrize(
    ("team_color", "endpoint", "position"),
    [
        (TeamColor.RED, FieldPoint(-165.0, 1137.0), FieldPoint(80.0, 837.0)),
        (TeamColor.BLUE, FieldPoint(165.0, -1137.0), FieldPoint(-80.0, -837.0)),
    ],
)
def test_transport_at_minimum_d1_offset_calibrates_in_place(
    team_color: TeamColor,
    endpoint: FieldPoint,
    position: FieldPoint,
) -> None:
    sequence = make_sequence(
        config=runtime_config(
            safe_zone_fallback_target_field=endpoint,
            safe_zone_calibration_min_offset_mm=300.0,
            safe_zone_calibration_start_offset_mm=500.0,
        ),
        initial_field_position=position,
        team_color=team_color,
    )
    start_sequence(sequence)

    decision = sequence._start_safe_zone_transport(
        10,
        transport_opened=False,
        posture=GripperPosture.CLOSED,
        reason="would_start_d1_line",
    )

    assert decision.reason == "gripper_closed_already_beyond_d1_start_calibration"
    assert decision.state is MatchState.TRANSPORT_RELEASE
    assert sequence.safe_zone_route_phase == "stopping_before_calibration"


@pytest.mark.parametrize(
    "overrides",
    [
        {
            "safe_zone_calibration_min_offset_mm": 600.0,
            "safe_zone_calibration_start_offset_mm": 500.0,
        },
        {
            "safe_zone_open_offset_mm": 350.0,
            "safe_zone_calibration_min_offset_mm": 300.0,
        },
    ],
)
def test_safe_zone_d1_offset_bounds_are_ordered(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="safe-zone offsets must satisfy"):
        runtime_config(**overrides)


def test_cluster_search_uses_fast_speed_until_collectible_information_appears() -> None:
    sequence = make_sequence(
        config=runtime_config(
            cluster_search_angular_velocity_rad_s=-0.2,
            cluster_search_empty_angular_velocity_rad_s=-0.6,
            cluster_min_detections=2,
        )
    )
    start_sequence(sequence)
    sequence.state = MatchState.SEARCH_CLUSTER
    sequence._breakup_only = True

    empty = sequence.step(
        10,
        perception=snapshot(1, 10),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    blue_only = sequence.step(
        20,
        perception=snapshot(
            2,
            20,
            observation(
                2,
                20,
                GroundPoint(500.0, 0.0),
                target_class=TargetClass.BLUE_DANGER,
            ),
        ),
        heading_rad=-0.01,
        cumulative_distance_m=0.0,
    )
    orange_seen = sequence.step(
        30,
        perception=snapshot(
            3,
            30,
            observation(
                3,
                30,
                GroundPoint(500.0, 0.0),
                target_class=TargetClass.ORANGE_INJURED,
            ),
        ),
        heading_rad=-0.02,
        cumulative_distance_m=0.0,
    )

    assert empty.angular_velocity_rad_s == pytest.approx(-0.6)
    assert blue_only.angular_velocity_rad_s == pytest.approx(-0.6)
    assert orange_seen.angular_velocity_rad_s == pytest.approx(-0.2)
    assert (
        empty.reason
        == blue_only.reason
        == orange_seen.reason
        == "search_cluster_right"
    )


def test_cluster_search_uses_fast_speed_when_targets_are_inside_safe_zone_bbox() -> None:
    sequence = make_sequence(
        config=runtime_config(
            cluster_search_angular_velocity_rad_s=-0.2,
            cluster_search_empty_angular_velocity_rad_s=-0.6,
            cluster_min_detections=2,
        )
    )
    start_sequence(sequence)
    sequence.state = MatchState.SEARCH_CLUSTER
    sequence._breakup_only = True

    safe_zone = safe_zone_snapshot(
        1,
        10,
        None,
        None,
        None,
        box=UndistortedBoundingBox(10.0, 10.0, 90.0, 90.0),
    )
    perception = replace(
        safe_zone,
        observations=(
            replace(observation(
                1,
                10,
                GroundPoint(500.0, 0.0),
                target_class=TargetClass.ORANGE_INJURED,
                box_x=40.0,
            ), near_side_purple_fence_checked=True, near_side_purple_fence_visible=True),
        ),
    )

    decision = sequence.step(
        10,
        perception=perception,
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )

    assert decision.angular_velocity_rad_s == pytest.approx(-0.6)
    assert decision.reason == "search_cluster_right"


def test_match_cli_passes_selected_start_area(monkeypatch) -> None:
    from rescue_vision.app import match as match_module
    import rescue_vision.app.match_runtime as match_runtime

    received: dict[str, object] = {}
    monkeypatch.setattr(
        match_runtime,
        "_run_hardware",
        lambda *args, **kwargs: received.update(kwargs),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rescue-vision-match",
            "--config",
            "configs/runtime.match.yaml",
            "--start-area",
            "4",
        ],
    )

    match_module.main()

    assert received["start_area"] is MatchStartArea.AREA_4


def test_start_area_parser_accepts_equivalent_enum_instance() -> None:
    class OtherModuleStartArea(Enum):
        AREA_3 = "3"

    assert MatchStartArea.parse(OtherModuleStartArea.AREA_3) is MatchStartArea.AREA_3


@pytest.mark.parametrize(
    "phase",
    [
        "stopping_before_d2_opening",
        "opening_at_d2",
        "align_y_at_d2",
        "stopping_after_d2_heading",
        "closing_before_final_forward",
        "opening_before_final_forward",
        "forward_final_closed",
        "stopping_before_exit_opening",
        "opening_after_transport",
    ],
)
def test_d2_acceleration_limit_is_active_only_for_d2_route(
    phase: str,
) -> None:
    sequence = make_sequence(
        config=runtime_config(
            safe_zone_d2_to_final_max_linear_acceleration_m_s2=0.12,
            safe_zone_d2_to_final_max_linear_deceleration_m_s2=0.23,
            safe_zone_d2_to_final_max_angular_acceleration_rad_s2=1.2,
            safe_zone_d2_to_final_max_angular_deceleration_rad_s2=2.3,
        )
    )
    start_sequence(sequence)
    sequence._safe_zone_phase = phase
    sequence.state = (
        MatchState.TRANSPORT_FORWARD
        if phase == "forward_final_closed"
        else MatchState.TRANSPORT_RELEASE
    )

    limits = sequence.safe_zone_motion_acceleration_limits
    assert limits is not None
    assert limits.linear_acceleration_m_s2 == pytest.approx(0.12)
    assert limits.linear_deceleration_m_s2 == pytest.approx(0.23)
    assert limits.angular_acceleration_rad_s2 == pytest.approx(1.2)
    assert limits.angular_deceleration_rad_s2 == pytest.approx(2.3)

    sequence._safe_zone_phase = "forward_d2_line"
    assert sequence.safe_zone_motion_acceleration_limits is None


@pytest.mark.parametrize(
    "state",
    [
        MatchState.ALIGN_CLUSTER_ONCE,
        MatchState.APPROACH_CLUSTER,
        MatchState.BREAKUP_SETTLE,
        MatchState.BREAKUP_FORWARD,
        MatchState.OPEN_GRIPPER_SETTLE,
        MatchState.BREAKUP_BACKWARD,
        MatchState.CLOSE_GRIPPER_SETTLE,
        MatchState.CLOSE_GRIPPER_SPIN,
        MatchState.CHECK_ISOLATED_GREEN,
        MatchState.RELOCATE_FORWARD,
    ],
)
def test_breakup_acceleration_limit_is_active_for_breakup_states(
    state: MatchState,
) -> None:
    sequence = make_sequence(
        config=runtime_config(
            breakup_max_linear_acceleration_m_s2=0.12,
            breakup_max_linear_deceleration_m_s2=0.23,
            breakup_max_angular_acceleration_rad_s2=1.2,
            breakup_max_angular_deceleration_rad_s2=2.3,
        )
    )
    sequence.state = state

    limits = sequence.breakup_motion_acceleration_limits
    assert limits is not None
    assert limits.linear_acceleration_m_s2 == pytest.approx(0.12)
    assert limits.linear_deceleration_m_s2 == pytest.approx(0.23)
    assert limits.angular_acceleration_rad_s2 == pytest.approx(1.2)
    assert limits.angular_deceleration_rad_s2 == pytest.approx(2.3)
    assert sequence.motion_acceleration_limits == limits

    sequence.state = MatchState.SEARCH_CLUSTER
    assert sequence.breakup_motion_acceleration_limits is None
    assert sequence.motion_acceleration_limits is None


def test_uses_configured_transport_endpoint_for_d1_and_d2() -> None:
    endpoint = FieldPoint(-210.0, 1200.0)
    sequence = make_sequence(config=runtime_config(
        safe_zone_fallback_target_field=endpoint,
        safe_zone_d1_fallback_x_mm=210.0,
        safe_zone_calibration_min_offset_mm=200.0,
        safe_zone_calibration_start_offset_mm=250.0,
        safe_zone_open_offset_mm=100.0,
    ))
    assert sequence._safe_zone_transport_endpoint() == endpoint
    assert sequence._safe_zone_d1_target() == FieldPoint(210.0, 950.0)
    assert sequence._safe_zone_d2_target() == FieldPoint(-210.0, 1100.0)
    assert sequence._safe_zone_final_target_y_mm() == 1200.0


@pytest.mark.parametrize('box,pair', [
    (UndistortedBoundingBox(10, 10, 70, 90), (0, 2)),
    (UndistortedBoundingBox(30, 10, 90, 90), (0, 1)),
])
def test_safe_zone_visible_opposite_pair_needs_no_centering(box, pair):
    seq = make_sequence()
    start_sequence(seq)
    seq._safe_zone_phase = 'searching_safe_zone_keypoints'
    snap = safe_zone_snapshot(1, 10, GroundPoint(400, 0),
        GroundPoint(400, 330) if pair[1] == 1 else None,
        GroundPoint(400, -330) if pair[1] == 2 else None, box=box)
    seq._latest_perception = snap
    assert seq._safe_zone_required_indices() == pair
    decision = seq._step_safe_zone_bbox_key_search(10)
    assert decision.angular_velocity_rad_s == decision.linear_velocity_m_s == 0
    assert seq._safe_zone_phase == 'stopping_after_bbox_keypoints'


def test_safe_zone_unclipped_missing_points_waits_once_without_scanning():
    from noncontact_support import MotionPlant

    seq = make_sequence(initial_field_position=FieldPoint(0, 700))
    start_sequence(seq)
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = 'searching_safe_zone_keypoints'
    plant = MotionPlant(seq, heading=math.pi / 2,
        perception=lambda frame, capture, pose: safe_zone_snapshot(frame, capture, None, None, None))
    plant.latest = safe_zone_snapshot(1, plant.time_ns, None, None, None)
    assert plant.tick().soft_brake
    plant.until(lambda d: seq._safe_zone_phase == 'reversing_for_safe_zone_keypoints', seconds=3)
    assert all(d.angular_velocity_rad_s == 0 for d in plant.records)
    assert seq._safe_zone_phase == 'reversing_for_safe_zone_keypoints'
    assert seq._safe_zone_keypoint_reverse_attempted
    assert seq.safe_zone_calibration_pose is None


def test_safe_zone_one_edge_precision_scan_until_bbox_is_fully_visible():
    from noncontact_support import MotionPlant

    seq = make_sequence()
    start_sequence(seq)
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = 'searching_safe_zone_keypoints'
    plant = MotionPlant(seq, heading=math.pi/2)
    plant.latest = safe_zone_snapshot(1, plant.time_ns, None, None, None,
        box=UndistortedBoundingBox(0, 10, 40, 90))
    assert plant.tick().angular_velocity_rad_s > 0
    plant.latest = safe_zone_snapshot(2, plant.time_ns, None, None, None,
        box=UndistortedBoundingBox(60, 10, 100, 90))
    assert plant.tick().angular_velocity_rad_s > 0
    plant.latest = safe_zone_snapshot(3, plant.time_ns, None, None, None,
        box=UndistortedBoundingBox(10, 10, 90, 90))
    assert plant.tick().angular_velocity_rad_s == 0
    assert seq._safe_zone_phase == 'stopping_after_bbox_keypoints'


def test_safe_zone_missing_pair_requires_new_frame_and_does_not_extend_deadline():
    seq = make_sequence()
    start_sequence(seq)
    seq._latest_perception = safe_zone_snapshot(1, 10, None, None, None)
    seq._begin_safe_zone_keypoint_reobserve(10)
    deadline = seq._safe_zone_observation_deadline_ns
    for now in range(20, 800_000_000, 5_000_000):
        decision = seq._step_safe_zone_keypoint_reobserve(now)
        assert decision.angular_velocity_rad_s == 0
        assert seq._safe_zone_observation_deadline_ns == deadline
    seq._step_safe_zone_keypoint_reobserve(deadline)
    assert seq._safe_zone_phase == 'reversing_for_safe_zone_keypoints'
    assert seq.safe_zone_calibration_pose is None


def test_safe_zone_reobserve_recovers_pair_without_turning():
    seq = make_sequence()
    start_sequence(seq)
    seq._latest_perception = safe_zone_snapshot(1, 10, None, None, None)
    seq._begin_safe_zone_keypoint_reobserve(10)
    seq._latest_perception = safe_zone_snapshot_for_pose(2, 400_000_000,
        FieldPose2D(FieldPoint(0, 700), math.pi/2))
    decision = seq._step_safe_zone_keypoint_reobserve(400_000_000)
    assert decision.angular_velocity_rad_s == 0
    assert seq._safe_zone_phase == 'stopping_after_bbox_keypoints'


def test_safe_zone_bad_geometry_is_rejected_without_restarting_rotation():
    seq = make_sequence()
    start_sequence(seq)
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = 'collecting_safe_zone_keys_closed'
    seq._safe_zone_stop_since_ns = 1
    seq._latest_speed_feedback = (0., 0.)
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi/2
    for frame in (1, 2):
        now = 400_000_000 + frame
        seq._latest_perception = safe_zone_snapshot(frame, now, GroundPoint(400, 0),
            GroundPoint(400, 900), None)
        decision = seq._step_transport_release(now)
    assert decision.reason.startswith('safe_zone_calibration_rejected:')
    assert decision.angular_velocity_rad_s == 0
    assert seq.safe_zone_calibration_pose is None
    assert seq._safe_zone_phase == 'reobserving_safe_zone_keypoints'


@pytest.mark.parametrize("heading", [0.0, math.pi])
def test_d1_without_bbox_finishes_measured_turn_before_reobserving(heading) -> None:
    from noncontact_support import MotionPlant

    sequence = make_sequence(
        initial_field_position=FieldPoint(0.0, 0.0),
        config=runtime_config(safe_zone_fallback_max_angular_velocity_rad_s=3),
    )
    start_sequence(sequence)
    sequence.state = MatchState.TRANSPORT_RELEASE
    sequence._safe_zone_phase = "stopping_before_calibration"
    sequence._transport_count = 1
    sequence._transport_target_classes = (TargetClass.ORANGE_INJURED,)
    plant = MotionPlant(sequence, heading=heading)
    plant.until(lambda d: d.reason == "safe_zone_viewpoint_changed_stop_before_calibration",
                seconds=4)
    assert abs(plant.heading - math.pi/2) < .08
    assert abs(plant.angular) < .06
    assert sequence._safe_zone_phase == "stopping_after_bbox_keypoints"
    assert sequence.safe_zone_calibration_pose is None
    assert all(d.linear_velocity_m_s == 0 for d in plant.records)
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)


def test_directly_aligns_without_confirm_reverse_scan() -> None:
    sequence = make_sequence(
        config=runtime_config(
            green_grab_offset_mm=150.0,
        )
    )
    start_sequence(sequence)

    first = sequence.step(
        10,
        perception=snapshot(1, 10, observation(1, 10, GroundPoint(500.0, 0.0))),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    assert first.state is MatchState.SEARCH_CLUSTER
    sequence.state = MatchState.SEARCH_CLUSTER
    found = sequence.step(
        20,
        perception=snapshot(2, 20, observation(2, 20, GroundPoint(500.0, 0.0))),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )

    assert found.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert "transport_confirm_green" not in {state.value for state in MatchState}
    assert found.gripper_posture is GripperPosture.TRANSPORT


def test_search_preempts_breakup_for_confirmed_single_green() -> None:
    sequence = make_sequence(
        config=runtime_config(
            opportunistic_single_green_enabled=True,
            opportunistic_single_green_clearance_mm=120.0,
        )
    )
    start_sequence(sequence)
    sequence.state = MatchState.SEARCH_CLUSTER

    first = sequence.step(
        10,
        perception=snapshot(
            1,
            10,
            observation(1, 10, GroundPoint(500.0, 0.0)),
        ),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    assert first.state is MatchState.SEARCH_CLUSTER

    found = sequence.step(
        20,
        perception=snapshot(
            2,
            20,
            observation(2, 20, GroundPoint(500.0, 0.0)),
        ),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )

    assert found.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert found.reason == "green_path_clear_opportunistic_single:1"
    assert found.linear_velocity_m_s == 0.0
    assert found.angular_velocity_rad_s == 0.0
    assert found.gripper_posture is GripperPosture.TRANSPORT


def test_first_search_enters_common_cluster_search() -> None:
    sequence = make_sequence(
        config=runtime_config(
            opportunistic_single_green_enabled=True,
        )
    )
    ready = sequence.preflight(
        0,
        MatchPreflight(True, True, True, True, True, True),
    )
    assert ready.state is MatchState.PREFLIGHT
    sequence.start(1)
    sequence.state = MatchState.STARTUP_FORWARD_SETTLE
    sequence._settle_until_ns = 1

    started_search = sequence.step(
        2,
        perception=None,
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )

    assert started_search.state is MatchState.SEARCH_CLUSTER
    assert started_search.reason == "startup_forward_settled_search_cluster"
    assert started_search.angular_velocity_rad_s == pytest.approx(-0.30)


def test_first_search_does_not_break_black_only_group() -> None:
    sequence = make_sequence(
        config=runtime_config(opportunistic_single_green_enabled=True)
    )
    start_sequence(sequence)
    sequence.state = MatchState.SEARCH_CLUSTER
    first = snapshot(
        1,
        10,
        observation(
            1,
            10,
            GroundPoint(600.0, -60.0),
            target_class=TargetClass.BLACK_CORE,
            box_x=10.0,
        ),
        observation(
            1,
            10,
            GroundPoint(600.0, 60.0),
            target_class=TargetClass.BLACK_CORE,
            box_x=30.0,
        ),
    )
    second = snapshot(
        2,
        20,
        observation(
            2,
            20,
            GroundPoint(600.0, -60.0),
            target_class=TargetClass.BLACK_CORE,
            box_x=10.0,
        ),
        observation(
            2,
            20,
            GroundPoint(600.0, 60.0),
            target_class=TargetClass.BLACK_CORE,
            box_x=30.0,
        ),
    )

    sequence.step(
        10,
        perception=first,
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    found = sequence.step(
        20,
        perception=second,
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )

    assert found.state is MatchState.SEARCH_CLUSTER
    assert found.reason == "search_cluster_right"


def test_green_cluster_preference_only_applies_to_required_first_delivery() -> None:
    sequence = make_sequence()
    green_point = GroundPoint(500.0, 0.0)
    sequence._tracker.update(10, [observation(1, 10, green_point)])
    sequence._tracker.update(20, [observation(2, 20, green_point)])

    assert sequence._preferred_cluster_ground_points(20) == frozenset(
        {green_point}
    )
    sequence._transport_count = 1
    assert sequence._preferred_cluster_ground_points(20) == frozenset()


def test_green_alignment_carries_fine_wheel_velocity_floor() -> None:
    sequence = make_sequence(
        config=runtime_config(opportunistic_single_green_enabled=False)
    )
    start_sequence(sequence)
    sequence.state = MatchState.TRANSPORT_ALIGN_GREEN
    sequence._selected_track_id = 1

    decision = None
    for frame in range(1, 13):
        timestamp_ns = frame * 10
        decision = sequence.step(
            timestamp_ns,
            perception=snapshot(
                frame,
                timestamp_ns,
                observation(frame, timestamp_ns, GroundPoint(300.0, 100.0)),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.0,
        )

    assert decision is not None
    assert decision.reason == "align_green_relative_y_to_zero"
    assert decision.min_wheel_velocity_m_s == pytest.approx(0.01)


def _seed_green_alignment(sequence: MatchSequence) -> None:
    sequence.state = MatchState.TRANSPORT_ALIGN_GREEN
    sequence._selected_track_id = 1
    sequence._green_reference = GroundPoint(300.0, 0.0)
    sequence._green_reference_heading_rad = 0.0
    sequence._green_reference_distance_m = 0.15


def test_green_alignment_requires_stable_frames_before_forward() -> None:
    sequence = make_sequence(
        config=runtime_config(green_alignment_stable_frames=3)
    )
    start_sequence(sequence)
    _seed_green_alignment(sequence)

    decisions = []
    for frame in range(1, 4):
        timestamp_ns = frame + 1
        decisions.append(
            sequence.step(
                timestamp_ns,
                perception=snapshot(
                    frame,
                    timestamp_ns,
                    observation(frame, timestamp_ns, GroundPoint(300.0, 0.0)),
                ),
                heading_rad=0.0,
                cumulative_distance_m=0.0,
            )
        )

    assert [item.state for item in decisions[:2]] == [
        MatchState.TRANSPORT_ALIGN_GREEN,
        MatchState.TRANSPORT_ALIGN_GREEN,
    ]
    assert decisions[0].reason == "green_alignment_stabilizing"
    assert decisions[1].reason == "green_alignment_stabilizing"
    assert decisions[2].state is MatchState.TRANSPORT_APPROACH_GREEN


def test_green_alignment_timeout_restarts_search() -> None:
    sequence = make_sequence(
        config=runtime_config(
            green_alignment_stable_frames=3,
            green_alignment_timeout_ms=0.1,
        )
    )
    start_sequence(sequence)
    _seed_green_alignment(sequence)

    first = sequence.step(
        2,
        perception=snapshot(
            1,
            2,
            observation(1, 2, GroundPoint(300.0, 0.0)),
        ),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    timed_out = sequence.step(
        100_003,
        perception=snapshot(
            2,
            100_003,
            observation(2, 100_003, GroundPoint(300.0, 0.0)),
        ),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )

    assert first.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert timed_out.state is MatchState.SEARCH_CLUSTER
    assert timed_out.reason == "green_alignment_timeout_restart_search"
    assert timed_out.soft_brake is False


def test_far_opportunistic_green_realigns_at_near_standoff() -> None:
    sequence = make_sequence(
        config=runtime_config(
            opportunistic_single_green_enabled=True,
            opportunistic_single_green_clearance_mm=120.0,
            opportunistic_single_green_realign_standoff_mm=350.0,
        )
    )
    start_sequence(sequence)
    sequence.state = MatchState.SEARCH_CLUSTER

    for frame, timestamp_ns in ((1, 10), (2, 20)):
        decision = sequence.step(
            timestamp_ns,
            perception=snapshot(
                frame,
                timestamp_ns,
                observation(frame, timestamp_ns, GroundPoint(500.0, 0.0)),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.0,
        )
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN

    for frame in range(3, 13):
        decision = sequence.step(
            frame * 10,
            perception=snapshot(
                frame,
                frame * 10,
                observation(frame, frame * 10, GroundPoint(500.0, 0.0)),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.0,
        )
    assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert sequence._green_approach_distance_m == pytest.approx(0.15)

    moving = sequence.step(
        130,
        perception=snapshot(13, 130, observation(13, 130, GroundPoint(500.0, 0.0))),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    assert moving.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert moving.linear_velocity_m_s > 0.0
    assert moving.reason == "approach_green_to_near_standoff_before_realign"

    near_standoff = sequence.step(
        140,
        perception=snapshot(14, 140, observation(14, 140, GroundPoint(350.0, 0.0))),
        heading_rad=0.0,
        cumulative_distance_m=0.15,
    )
    assert near_standoff.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert near_standoff.reason == "green_near_standoff_reached_start_realign"
    assert near_standoff.linear_velocity_m_s == 0.0
    assert sequence._green_realign_pending is False
    assert sequence._green_realign_done is True

    for frame in range(15, 25):
        decision = sequence.step(
            frame * 10,
            perception=snapshot(
                frame,
                frame * 10,
                # The second reference can still be slightly farther than the
                # configured standoff; it must not trigger a third alignment.
                observation(frame, frame * 10, GroundPoint(360.0, 0.0)),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.15,
        )

    assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert sequence._green_approach_distance_m == pytest.approx(0.21)


def test_far_direct_green_realigns_at_near_standoff() -> None:
    sequence = make_sequence(
        config=runtime_config(
            green_grab_offset_mm=150.0,
            opportunistic_single_green_enabled=True,
            opportunistic_single_green_realign_standoff_mm=350.0,
        )
    )
    start_sequence(sequence)

    first = sequence.step(
        10,
        perception=snapshot(1, 10, observation(1, 10, GroundPoint(500.0, 0.0))),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    assert first.state is MatchState.SEARCH_CLUSTER
    sequence.state = MatchState.SEARCH_CLUSTER

    sequence._update_tracker(20, snapshot(2, 20, observation(2, 20, GroundPoint(500.0, 0.0))))
    # Exercise the direct handoff API; common search now uses grasp-priority entry.
    found = sequence._begin_green_transport(20, sequence._tracker.tracks[0])
    assert found.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert found.reason == "green_path_clear_align_direct:1"
    assert sequence._opportunistic_single_green is False

    for frame in range(3, 13):
        decision = sequence.step(
            frame * 10,
            perception=snapshot(
                frame,
                frame * 10,
                observation(frame, frame * 10, GroundPoint(500.0, 0.0)),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.0,
        )
    assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert sequence._green_approach_distance_m == pytest.approx(0.15)

    moving = sequence.step(
        130,
        perception=snapshot(13, 130, observation(13, 130, GroundPoint(500.0, 0.0))),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    assert moving.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert moving.reason == "approach_green_to_near_standoff_before_realign"

    near_standoff = sequence.step(
        140,
        perception=snapshot(14, 140, observation(14, 140, GroundPoint(350.0, 0.0))),
        heading_rad=0.0,
        cumulative_distance_m=0.15,
    )
    assert near_standoff.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert near_standoff.reason == "green_near_standoff_reached_start_realign"
    assert sequence._green_realign_done is True

    for frame in range(15, 25):
        decision = sequence.step(
            frame * 10,
            perception=snapshot(
                frame,
                frame * 10,
                observation(frame, frame * 10, GroundPoint(360.0, 0.0)),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.15,
        )

    assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert sequence._green_approach_distance_m == pytest.approx(0.21)


def test_green_alignment_waits_before_forward_when_settle_enabled() -> None:
    sequence = make_sequence(
        config=runtime_config(
            action_settle_time_s=0.5,
            green_grab_offset_mm=150.0,
            opportunistic_single_green_enabled=True,
        )
    )
    start_sequence(sequence)

    sequence.step(
        10,
        perception=snapshot(1, 10, observation(1, 10, GroundPoint(300.0, 0.0))),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    sequence.state = MatchState.SEARCH_CLUSTER
    sequence.step(
        20,
        perception=snapshot(2, 20, observation(2, 20, GroundPoint(300.0, 0.0))),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    for frame in range(3, 13):
        timestamp_ns = 500_000_030 + (frame - 3) * 10
        decision = sequence.step(
            timestamp_ns,
            perception=snapshot(
                frame,
                timestamp_ns,
                observation(frame, timestamp_ns, GroundPoint(300.0, 0.0)),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.0,
        )

    assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert decision.linear_velocity_m_s == 0.0
    assert decision.reason == "green_aligned_y_zero_start_approach"

    waiting = sequence.step(
        600_000_120,
        perception=None,
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    assert waiting.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert waiting.linear_velocity_m_s == 0.0
    assert waiting.reason == "green_waiting_after_alignment"

    moving = sequence.step(
        1_100_000_120,
        perception=None,
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    assert moving.linear_velocity_m_s > 0.0
    assert moving.reason == "approach_green_x_minus_150_no_realign"


def test_green_approach_holds_aligned_heading() -> None:
    sequence = make_sequence(config=runtime_config(green_grab_offset_mm=150.0))
    start_sequence(sequence)
    sequence.state = MatchState.TRANSPORT_APPROACH_GREEN
    sequence._green_approach_distance_m = 1.0
    sequence._green_reference = GroundPoint(500.0, 0.0)
    sequence._green_reference_heading_rad = 0.0

    decision = sequence.step(
        10,
        perception=None,
        heading_rad=0.1,
        cumulative_distance_m=0.0,
    )

    assert decision.linear_velocity_m_s == pytest.approx(0.08)
    assert decision.angular_velocity_rad_s < 0.0


def test_d1_to_d2_speed_ignores_pickup_cruise_scale() -> None:
    from test_gripper_width_sequence import motion_sample
    sequence = make_sequence(config=runtime_config(
        pickup_cruise_speed_scale=1.5,
        safe_zone_d1_to_d2_speed_m_s=0.5,
    ), initial_field_position=FieldPoint(-165.0, 0.0))
    start_sequence(sequence)
    sequence.state = MatchState.TRANSPORT_FORWARD
    sequence._safe_zone_phase = "forward_d2_line"
    sequence._transport_forward_base_distance_m = 0.0
    sequence._transport_forward_distance_m = 1.0
    sequence._d2_line_heading_rad = math.pi / 2.0
    sequence.observe_grasp_motion(motion_sample(100_000_000))
    decision = sequence.step(100_000_000, perception=None, heading_rad=math.pi / 2.0,
        cumulative_distance_m=0.0, left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0)
    assert decision.reason.startswith("noncontact=safe_zone_d2_forward")
    assert decision.linear_velocity_m_s == pytest.approx(0.5)
    assert decision.angular_velocity_rad_s == 0.0


def test_final_target_keeps_nominal_endpoint_with_legacy_overrun() -> None:
    sequence = make_sequence(config=runtime_config(
        safe_zone_fallback_target_field=FieldPoint(-165.0, 1137.0),
        safe_zone_d2_to_final_braking_overrun_mm=25.0,
    ))
    # Dynamic feedback braking owns the stop point. The retained diagnostic
    # parameter must not subtract a second fixed offset from the goal.
    assert sequence._safe_zone_final_target_y_mm() == 1137.0
    assert sequence._safe_zone_d2_target() == FieldPoint(-165.0, 1000.0)


def test_search_keeps_breakup_only_behavior_when_opportunity_disabled() -> None:
    sequence = make_sequence(
        config=runtime_config(opportunistic_single_green_enabled=False)
    )
    start_sequence(sequence)
    sequence.state = MatchState.SEARCH_CLUSTER

    for frame, timestamp_ns in ((1, 10), (2, 20)):
        decision = sequence.step(
            timestamp_ns,
            perception=snapshot(
                frame,
                timestamp_ns,
                observation(frame, timestamp_ns, GroundPoint(500.0, 0.0)),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.0,
        )

    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason == "search_cluster_right"


def test_search_does_not_direct_grab_non_green_target() -> None:
    sequence = make_sequence(
        config=runtime_config(opportunistic_single_green_enabled=True)
    )
    start_sequence(sequence)
    sequence.state = MatchState.SEARCH_CLUSTER

    for frame, timestamp_ns in ((1, 10), (2, 20)):
        decision = sequence.step(
            timestamp_ns,
            perception=snapshot(
                frame,
                timestamp_ns,
                observation(
                    frame,
                    timestamp_ns,
                    GroundPoint(500.0, 0.0),
                    target_class=TargetClass.BLACK_CORE,
                ),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.0,
        )

    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason == "search_cluster_right"


def test_search_prefers_safe_single_over_unnecessary_breakup() -> None:
    sequence = make_sequence(
        config=runtime_config(
            opportunistic_single_green_enabled=True,
            opportunistic_single_green_clearance_mm=120.0,
        )
    )
    start_sequence(sequence)
    sequence.state = MatchState.SEARCH_CLUSTER

    for frame, timestamp_ns in ((1, 10), (2, 20)):
        decision = sequence.step(
            timestamp_ns,
            perception=snapshot(
                frame,
                timestamp_ns,
                observation(
                    frame,
                    timestamp_ns,
                    GroundPoint(500.0, 0.0),
                ),
                observation(
                    frame,
                    timestamp_ns,
                    GroundPoint(500.0, 100.0),
                    target_class=TargetClass.BLACK_CORE,
                    box_x=30.0,
                ),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.0,
        )

    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert decision.selected_track_id == 1


def test_lost_green_target_restarts_search_after_bounded_wait() -> None:
    sequence = make_sequence(
        config=runtime_config(
            green_grab_offset_mm=150.0,
            green_align_hold_ms=500.0,
        )
    )
    start_sequence(sequence)
    sequence._selected_track_id = 1
    sequence._selected_green_ground = GroundPoint(500.0, 0.0)
    sequence.state = MatchState.TRANSPORT_ALIGN_GREEN

    waiting = sequence.step(
        10,
        perception=None,
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    assert waiting.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert waiting.linear_velocity_m_s == 0.0

    restarted = sequence.step(
        510_000_011,
        perception=None,
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    assert restarted.state is MatchState.SEARCH_CLUSTER
    assert restarted.reason == "near_field_route:reselect:target_geometry_lost"


def test_cluster_alignment_aims_at_actual_member() -> None:
    sequence = make_sequence()
    start_sequence(sequence)
    sequence.state = MatchState.SEARCH_CLUSTER

    def cluster_snapshot(frame: int, timestamp_ns: int) -> PerceptionSnapshot:
        return snapshot(
            frame,
            timestamp_ns,
            observation(frame, timestamp_ns, GroundPoint(400.0, 100.0)),
            observation(
                frame,
                timestamp_ns,
                GroundPoint(500.0, -50.0),
                target_class=TargetClass.BLACK_CORE,
                box_x=30.0,
            ),
            observation(
                frame,
                timestamp_ns,
                GroundPoint(450.0, 0.0),
                target_class=TargetClass.ORANGE_INJURED,
                box_x=50.0,
            ),
        )

    sequence.step(
        10,
        perception=cluster_snapshot(1, 10),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    sequence.state = MatchState.SEARCH_CLUSTER
    sequence.step(
        20,
        perception=cluster_snapshot(2, 20),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )

    measurement = sequence._cluster_ground_measurement(20)
    assert measurement is not None
    assert measurement.center in (GroundPoint(400,100), GroundPoint(500,-50), GroundPoint(450,0))
    assert measurement.nearest_forward_x_mm == pytest.approx(math.hypot(measurement.center.x, measurement.center.y))
    assert sequence._breakup_proposal.aim_id in sequence._breakup_proposal.contact_ids


def test_all_blue_cluster_is_ignored_for_breakup() -> None:
    sequence = make_sequence()
    sequence._latest_heading_rad = 0.0
    observations = [
        observation(
            1,
            10,
            GroundPoint(400.0, -20.0),
            target_class=TargetClass.BLUE_DANGER,
            box_x=10.0,
        ),
        observation(
            1,
            10,
            GroundPoint(400.0, 20.0),
            target_class=TargetClass.BLUE_DANGER,
            box_x=30.0,
        ),
    ]
    sequence._tracker.update(10, observations)
    sequence._tracker.update(
        20,
        [
            replace(
                item,
                frame_sequence=2,
                capture_timestamp_ns=20,
                result_timestamp_ns=20,
            )
            for item in observations
        ],
    )

    assert sequence._cluster_ground_measurement(20) is None
    assert sequence._last_cluster_rejection_reason == "breakup_no_contact_plan_or_retry_exhausted"


def test_mixed_cluster_with_blue_is_still_available_for_breakup() -> None:
    sequence = make_sequence()
    sequence._latest_heading_rad = 0.0
    observations = [
        observation(1, 10, GroundPoint(400.0, -20.0)),
        observation(
            1,
            10,
            GroundPoint(400.0, 20.0),
            target_class=TargetClass.BLUE_DANGER,
            box_x=30.0,
        ),
    ]
    sequence._tracker.update(10, observations)
    sequence._tracker.update(
        20,
        [
            replace(
                item,
                frame_sequence=2,
                capture_timestamp_ns=20,
                result_timestamp_ns=20,
            )
            for item in observations
        ],
    )

    sequence._latest_perception = snapshot(2, 20, *(replace(item, frame_sequence=2,
        capture_timestamp_ns=20, result_timestamp_ns=20) for item in observations))
    assert sequence._cluster_ground_measurement(20) is not None


def test_cluster_reference_locks_real_contact_after_three_stopped_frames() -> None:
    sequence = make_sequence(config=runtime_config(opportunistic_single_green_enabled=False,
        cluster_align_hold_ms=3000, safe_zone_calibration_stop_confirm_time_s=0.01,
        breakup_confirmation_frames=3))
    start_sequence(sequence)
    sequence._breakup_only = True
    for frame in range(1, 10):
        now = frame * 20_000_000
        result = sequence.step(now, perception=snapshot(frame, now,
            observation(frame, now, GroundPoint(400, 0)),
            observation(frame, now, GroundPoint(450, 0), target_class=TargetClass.BLUE_DANGER, box_x=30)),
            heading_rad=0., cumulative_distance_m=0., left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        if result.reason == "breakup_plan_frozen":
            break
    assert result.state is MatchState.BREAKUP_FORWARD
    assert result.reason == "breakup_plan_frozen"
    assert len(sequence._breakup_reference_frames) == sequence.config.breakup_confirmation_frames
    locked = sequence._breakup_plan
    assert locked is not None and locked.aim in (GroundPoint(400,0), GroundPoint(450,0))
    assert sequence._breakup_plan is locked


def test_relative_forward_corridor_allows_blue_contact_and_logs_details() -> None:
    sequence = make_sequence(config=runtime_config(
        green_path_half_width_mm=50.0,
    ))
    start_sequence(sequence)
    green_point = GroundPoint(500.0, 200.0)
    blue_point = GroundPoint(300.0, 120.0)
    for frame, timestamp_ns in ((1, 10), (2, 20)):
        decision = sequence.step(
            timestamp_ns,
            perception=snapshot(
                frame,
                timestamp_ns,
                observation(frame, timestamp_ns, green_point),
                observation(
                    frame,
                    timestamp_ns,
                    blue_point,
                    target_class=TargetClass.BLUE_DANGER,
                    box_x=30.0,
                ),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.0,
        )
        if frame == 1:
            sequence.state = MatchState.SEARCH_CLUSTER

    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    diagnostic = sequence.green_isolation_diagnostic(20)
    assert "class=blue_danger" in diagnostic
    assert "aligned_forward=" in diagnostic
    assert "aligned_lateral=" in diagnostic
    assert "navigation_contact_allowed=true" in diagnostic
    assert "blocked=true" not in diagnostic
    assert "path=path_clear" in diagnostic


def _corridor_decision(green_point: GroundPoint, blue_point: GroundPoint, **sequence_kwargs):
    """在搜索态用同一帧绿/蓝布局推进一步，返回该帧决策。"""

    sequence = make_sequence(
        config=runtime_config(),
        **sequence_kwargs,
    )
    start_sequence(sequence)
    for frame, timestamp_ns in ((1, 10), (2, 20)):
        decision = sequence.step(
            timestamp_ns,
            perception=snapshot(
                frame,
                timestamp_ns,
                observation(frame, timestamp_ns, green_point),
                observation(
                    frame,
                    timestamp_ns,
                    blue_point,
                    target_class=TargetClass.BLUE_DANGER,
                    box_x=30.0,
                ),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.0,
        )
        if frame == 1:
            sequence.state = MatchState.SEARCH_CLUSTER
    return decision


def test_navigation_allows_contact_inside_and_outside_physical_threshold() -> None:
    # 参考绿块 (500,200)，航向 0。蓝块横向偏置 40 mm 时两块实体仍可能接触，
    # 偏置 46 mm 时已经不在夹取路径上。
    green_point = GroundPoint(500.0, 200.0)
    on_path_blue = GroundPoint(263.6, 148.5)
    off_path_blue = GroundPoint(261.4, 154.1)
    near_config = NearFieldGraspConfig(
        clearance_mm=4.0,
        corridor_lateral_margin_mm=1.0,
    )
    # 内切半径 20+20 加实际夹爪余量 3，正是图中 43 mm 的门限；固定 50 mm
    # 会把 46 mm 的蓝块也算成阻挡并提前进入解团。
    assert 43.0 < 46.0 < 50.0

    blocked = _corridor_decision(
        green_point,
        on_path_blue,
        near_field_grasp_config=near_config,
    )
    assert blocked.state is MatchState.TRANSPORT_ALIGN_GREEN

    clear = _corridor_decision(
        green_point,
        off_path_blue,
        near_field_grasp_config=near_config,
    )
    assert clear.state is MatchState.TRANSPORT_ALIGN_GREEN


def test_path_blocking_falls_back_to_configured_half_width_without_geometry() -> None:
    sequence = make_sequence(
        config=runtime_config(green_path_half_width_mm=40.0),
        near_field_grasp_config=NearFieldGraspConfig(),
    )
    sequence._breakup_target_geometry = None
    threshold = sequence._path_block_half_width_mm(
        TargetClass.GREEN_SUPPLY,
        TargetClass.BLUE_DANGER,
    )
    assert threshold == pytest.approx(40.0)

    sequence._breakup_target_geometry = load_runtime_config(
        "configs/runtime.match.yaml"
    ).perception.target_ground_geometry
    # 有物理尺寸时按两块实体内切半径加近场夹爪余量计算，与固定半宽无关。
    assert sequence._path_block_half_width_mm(
        TargetClass.GREEN_SUPPLY,
        TargetClass.BLUE_DANGER,
    ) == pytest.approx(
        20.0 + 20.0 + 4.0 / 2.0 + 10.0
    )


def test_navigation_contact_keeps_target_and_non_green_does_not_recheck() -> None:
    sequence = make_sequence(config=runtime_config(
        green_grab_offset_mm=150.0,
    ))
    start_sequence(sequence)
    for frame, timestamp_ns in ((1, 10), (2, 20)):
        blocker = observation(
            frame,
            timestamp_ns,
            GroundPoint(300.0, 20.0),
            target_class=TargetClass.BLACK_CORE,
            box_x=30.0,
        )
        decision = sequence.step(
            timestamp_ns,
            perception=snapshot(
                frame,
                timestamp_ns,
                observation(frame, timestamp_ns, GroundPoint(500.0, 0.0)),
                blocker,
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.0,
        )
        if frame == 1:
            sequence.state = MatchState.SEARCH_CLUSTER
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN

    # 另起一轮验证近目标的 x-150 定距，以及非绿色近目标不触发复核。
    sequence = make_sequence(
        config=runtime_config(
            green_grab_offset_mm=150.0,
            green_preclose_recheck_hold_ms=50.0,
        )
    )
    start_sequence(sequence)
    sequence.step(
        10,
        perception=snapshot(1, 10, observation(1, 10, GroundPoint(300.0, 0.0))),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    sequence.state = MatchState.SEARCH_CLUSTER
    found = sequence.step(
        20,
        perception=snapshot(2, 20, observation(2, 20, GroundPoint(300.0, 0.0))),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    assert found.state is MatchState.TRANSPORT_ALIGN_GREEN
    aligned = None
    for frame in range(3, 13):
        aligned = sequence.step(
            frame * 10,
            perception=snapshot(
                frame,
                frame * 10,
                observation(frame, frame * 10, GroundPoint(300.0, 0.0)),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.0,
        )
    assert aligned is not None
    assert aligned.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert sequence._green_approach_distance_m == 0.15

    moving = sequence.step(
        135,
        perception=None,
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )
    assert moving.linear_velocity_m_s > 0.0
    assert moving.angular_velocity_rad_s == 0.0

    # 途中出现非绿色物块不会触发新的绿色预闭爪复核；到位后先进入
    # 停车复核窗口，窗口结束后才合爪。
    recheck = sequence.step(
        140,
        perception=snapshot(
            14,
            140,
            observation(14, 140, GroundPoint(300.0, 0.0)),
            observation(
                14,
                140,
                GroundPoint(100.0, 0.0),
                target_class=TargetClass.BLACK_CORE,
                box_x=30.0,
            ),
        ),
        heading_rad=0.0,
        cumulative_distance_m=0.15,
    )
    assert recheck.state is MatchState.TRANSPORT_PRE_CLOSE_RECHECK
    assert recheck.gripper_posture is GripperPosture.TRANSPORT

    waiting = sequence.step(
        100_000_140,
        perception=None,
        heading_rad=0.0,
        cumulative_distance_m=0.15,
    )
    assert waiting.state is MatchState.TRANSPORT_PRE_CLOSE_RECHECK
    assert waiting.reason == "green_preclose_rechecking_neighbor"
    assert waiting.linear_velocity_m_s == 0.0
    assert waiting.angular_velocity_rad_s == 0.0

    close = sequence.step(
        200_000_140,
        perception=None,
        heading_rad=0.0,
        cumulative_distance_m=0.15,
    )
    assert close.state is MatchState.TRANSPORT_CLOSE_GRIPPER
    assert close.reason == "green_preclose_recheck_complete_close_gripper"
    assert close.gripper_posture is GripperPosture.CLOSED


def test_preclose_rechecks_next_green_and_then_closes() -> None:
    sequence = make_sequence(
        config=runtime_config(
            green_grab_offset_mm=150.0,
            green_preclose_recheck_range_mm=200.0,
            green_preclose_recheck_hold_ms=50.0,
            green_preclose_max_carried_blocks=2,
            opportunistic_single_green_enabled=False,
        )
    )
    start_sequence(sequence)
    sequence._transport_count = 1  # 补夹只在已完成首次单绿后允许

    # Seed the already selected block and a second green block that will be
    # inside the 200 mm vehicle-origin range after the first approach.
    sequence._tracker.update(
        10,
        [
            observation(1, 10, GroundPoint(300.0, 0.0), box_x=10.0),
            observation(1, 10, GroundPoint(210.0, 0.0), box_x=30.0),
        ],
    )
    sequence._selected_track_id = 1
    sequence._selected_green_ground = GroundPoint(300.0, 0.0)
    sequence._green_preclose_carried_count = 1
    sequence.state = MatchState.TRANSPORT_APPROACH_GREEN
    sequence._green_approach_base_distance_m = 0.0
    sequence._green_approach_distance_m = 0.15
    sequence._green_reference = GroundPoint(300.0, 0.0)
    sequence._green_reference_heading_rad = 0.0

    started_recheck = sequence.step(
        20,
        perception=snapshot(
            2,
            20,
            observation(2, 20, GroundPoint(150.0, 0.0), box_x=10.0),
            observation(2, 20, GroundPoint(190.0, 0.0), box_x=30.0),
        ),
        heading_rad=0.0,
        cumulative_distance_m=0.15,
    )
    assert started_recheck.state is MatchState.TRANSPORT_PRE_CLOSE_RECHECK
    assert started_recheck.reason == (
        "green_grab_offset_reached_start_preclose_recheck"
    )

    recheck = sequence.step(
        30,
        perception=snapshot(
            3,
            30,
            observation(3, 30, GroundPoint(150.0, 0.0), box_x=10.0),
            observation(3, 30, GroundPoint(190.0, 0.0), box_x=30.0),
        ),
        heading_rad=0.0,
        cumulative_distance_m=0.15,
    )
    assert recheck.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert recheck.reason == "green_preclose_green_found_realign:2"
    assert recheck.selected_track_id == 2
    assert sequence._green_preclose_carried_count == 2
    assert sequence._green_preclose_consumed_track_ids == {1}

    # The second block is re-sampled and aligned before the final approach.
    for frame in range(3, 13):
        timestamp_ns = frame * 10
        decision = sequence.step(
            timestamp_ns,
            perception=snapshot(
                frame,
                timestamp_ns,
                observation(frame, timestamp_ns, GroundPoint(190.0, 0.0), box_x=30.0),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.15,
        )
    assert decision.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert sequence._green_approach_distance_m == pytest.approx(0.04)

    moving = sequence.step(
        130,
        perception=None,
        heading_rad=0.0,
        cumulative_distance_m=0.15,
    )
    assert moving.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert moving.linear_velocity_m_s > 0.0

    closed = sequence.step(
        140,
        perception=None,
        heading_rad=0.0,
        cumulative_distance_m=0.19,
    )
    assert closed.state is MatchState.TRANSPORT_CLOSE_GRIPPER
    assert closed.gripper_posture is GripperPosture.CLOSED


def test_preclose_recheck_waits_for_new_neighbor_confirmation() -> None:
    sequence = make_sequence(
        config=runtime_config(
            green_grab_offset_mm=175.0,
            green_preclose_recheck_range_mm=240.0,
            green_preclose_recheck_hold_ms=500.0,
            green_preclose_max_carried_blocks=2,
        )
    )
    start_sequence(sequence)
    sequence._transport_count = 1  # 补夹只在已完成首次单绿后允许

    # The first block is already confirmed.  The second block is only exposed
    # after the vehicle reaches the grab offset, so its first post-stop frame
    # must not be enough to trigger a realign.
    sequence._tracker.update(
        10,
        [observation(1, 10, GroundPoint(300.0, 0.0), box_x=10.0)],
    )
    sequence._tracker.update(
        20,
        [observation(2, 20, GroundPoint(300.0, 0.0), box_x=10.0)],
    )
    sequence._selected_track_id = 1
    sequence._selected_green_ground = GroundPoint(300.0, 0.0)
    sequence._green_preclose_carried_count = 1
    sequence.state = MatchState.TRANSPORT_APPROACH_GREEN
    sequence._green_approach_base_distance_m = 0.0
    sequence._green_approach_distance_m = 0.125
    sequence._green_reference = GroundPoint(300.0, 0.0)
    sequence._green_reference_heading_rad = 0.0

    started = sequence.step(
        30,
        perception=snapshot(
            3,
            30,
            observation(3, 30, GroundPoint(175.0, 0.0), box_x=10.0),
            # This is outside the old forward-only interpretation, but inside
            # the vehicle-origin recheck radius and intentionally lies to the
            # side of the vehicle.
            observation(3, 30, GroundPoint(0.0, 220.0), box_x=30.0),
        ),
        heading_rad=0.0,
        cumulative_distance_m=0.125,
    )
    assert started.state is MatchState.TRANSPORT_PRE_CLOSE_RECHECK
    assert started.gripper_posture is GripperPosture.TRANSPORT
    assert started.linear_velocity_m_s == 0.0
    assert started.angular_velocity_rad_s == 0.0

    confirmed = sequence.step(
        40,
        perception=snapshot(
            4,
            40,
            observation(4, 40, GroundPoint(175.0, 0.0), box_x=10.0),
            observation(4, 40, GroundPoint(0.0, 220.0), box_x=30.0),
        ),
        heading_rad=0.0,
        cumulative_distance_m=0.125,
    )
    assert confirmed.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert confirmed.reason == "green_preclose_green_found_realign:2"
    assert confirmed.selected_track_id == 2
    assert sequence._green_preclose_carried_count == 2

    for frame in range(5, 15):
        decision = sequence.step(
            frame * 10,
            perception=snapshot(
                frame,
                frame * 10,
                observation(frame, frame * 10, GroundPoint(0.0, 220.0), box_x=30.0),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.125,
        )
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN

    turned = sequence.step(
        150,
        perception=snapshot(
            15,
            150,
            observation(15, 150, GroundPoint(0.0, 220.0), box_x=30.0),
        ),
        heading_rad=math.pi / 2.0,
        cumulative_distance_m=0.125,
    )
    assert turned.state is MatchState.TRANSPORT_APPROACH_GREEN
    assert sequence._green_approach_distance_m == pytest.approx(0.045)


def test_preclose_recheck_respects_max_carried_blocks() -> None:
    sequence = make_sequence(
        config=runtime_config(
            green_preclose_recheck_range_mm=200.0,
            green_preclose_max_carried_blocks=2,
        )
    )
    start_sequence(sequence)
    for timestamp_ns in (10, 20):
        sequence.step(
            timestamp_ns,
            perception=snapshot(
                timestamp_ns // 10,
                timestamp_ns,
                observation(timestamp_ns // 10, timestamp_ns, GroundPoint(150.0, 0.0)),
                observation(
                    timestamp_ns // 10,
                    timestamp_ns,
                    GroundPoint(100.0, 0.0),
                    box_x=30.0,
                ),
            ),
            heading_rad=0.0,
            cumulative_distance_m=0.0,
        )
    sequence._selected_track_id = 1
    sequence._green_preclose_carried_count = 2
    sequence.state = MatchState.TRANSPORT_APPROACH_GREEN
    sequence._green_approach_base_distance_m = 0.0
    sequence._green_approach_distance_m = 0.0

    decision = sequence.step(
        30,
        perception=snapshot(
            3,
            30,
            observation(3, 30, GroundPoint(150.0, 0.0)),
            observation(3, 30, GroundPoint(100.0, 0.0), box_x=30.0),
        ),
        heading_rad=0.0,
        cumulative_distance_m=0.0,
    )

    assert decision.state is MatchState.TRANSPORT_CLOSE_GRIPPER
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert sequence.selected_track_id == 1


@pytest.mark.parametrize("team,heading", [(TeamColor.RED, math.pi / 2), (TeamColor.BLUE, -math.pi / 2)])
@pytest.mark.parametrize("phase", [MatchState.APPROACH_CLUSTER,
                                   MatchState.BREAKUP_FORWARD,
                                   MatchState.BREAKUP_BACKWARD])
def test_breakup_blocks_entire_route_to_own_safe_zone(team, heading, phase) -> None:
    # 合成航位只验证路径门禁，不代表实车定位精度。
    sequence = make_sequence(config=runtime_config(
        breakup_forward_distance_m=3.0, cluster_relocate_distance_m=3.0,
    ), initial_field_position=FieldPoint(0.0, 0.0))
    sequence._breakup_static_map = load_runtime_config("configs/runtime.match.yaml").world.static_map
    sequence._team_color = team
    start_sequence(sequence)
    sequence.state = phase
    sequence._cluster_reference_distance_mm = 1000.0
    if phase is MatchState.BREAKUP_BACKWARD:
        sequence._misgrasp_breakup_active = True
        heading = normalize_angle(heading + math.pi)
    inject_breakup_plan(sequence, heading=heading)
    if phase is MatchState.BREAKUP_BACKWARD:
        sequence._breakup_plan = replace(sequence._breakup_plan, backward_distance_mm=3000.0)
        sequence._breakup_retreat_mm = 3000.0
    decision = sequence.step(10, perception=None, heading_rad=heading, cumulative_distance_m=0.0)
    # 路线终点已在安全区外，仍必须识别中途穿越；后退按负位移检查。
    assert decision.reason == "target_path_intersects_safe_zone_stop_and_reselect"
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.0
    stopped = sequence.step(20, perception=None, heading_rad=0.0, cumulative_distance_m=0.0)
    assert stopped.reason == "safe_zone_reselect_waiting_for_stop"
    assert stopped.linear_velocity_m_s == 0.0


@pytest.mark.parametrize("missing", ["map", "position", "heading"])
def test_breakup_missing_guard_inputs_holds(missing) -> None:
    sequence = make_sequence(initial_field_position=None if missing == "position" else FieldPoint(0.0, 0.0))
    sequence._breakup_static_map = None if missing == "map" else load_runtime_config("configs/runtime.match.yaml").world.static_map
    start_sequence(sequence)
    sequence.state = MatchState.BREAKUP_FORWARD
    inject_breakup_plan(sequence)
    decision = sequence.step(10, perception=None, heading_rad=None if missing == "heading" else 0.0,
                             cumulative_distance_m=0.0)
    assert decision.reason == "breakup_safe_zone_guard_missing_pose_or_map"
    assert decision.linear_velocity_m_s == 0.0


def test_breakup_opponent_zone_also_stops_and_reselects() -> None:
    sequence = make_sequence(config=runtime_config(breakup_forward_distance_m=3.0),
                             initial_field_position=FieldPoint(0.0, 0.0))
    sequence._breakup_static_map = load_runtime_config("configs/runtime.match.yaml").world.static_map
    start_sequence(sequence)
    sequence.state = MatchState.BREAKUP_FORWARD
    inject_breakup_plan(sequence)
    decision = sequence.step(10, perception=None, heading_rad=-math.pi / 2, cumulative_distance_m=0.0)
    assert decision.linear_velocity_m_s == 0.0
    assert decision.state is MatchState.SEARCH_CLUSTER


def test_breakup_clearance_and_tangent_are_blocked() -> None:
    static_map = load_runtime_config("configs/runtime.match.yaml").world.static_map
    polygon = static_map.safe_zone_polygon_field(TeamColor.RED)
    assert polygon is not None
    sequence = make_sequence(config=runtime_config(breakup_forward_distance_m=3.0),
                             initial_field_position=FieldPoint(max(p.x for p in polygon) + 240.0, 0.0))
    sequence._breakup_static_map = static_map
    start_sequence(sequence)
    sequence.state = MatchState.BREAKUP_FORWARD
    inject_breakup_plan(sequence)
    decision = sequence.step(10, perception=None, heading_rad=math.pi / 2, cumulative_distance_m=0.0)
    assert decision.reason == "target_path_intersects_safe_zone_stop_and_reselect"


def test_breakup_guard_does_not_block_authorized_delivery() -> None:
    sequence = make_sequence(initial_field_position=FieldPoint(0.0, 1100.0))
    sequence._breakup_static_map = load_runtime_config("configs/runtime.match.yaml").world.static_map
    sequence._latest_heading_rad = math.pi / 2
    sequence.state = MatchState.TRANSPORT_FORWARD
    decision = sequence._decision(10, 0.15, 0.0, "delivery")
    assert sequence._guard_breakup_motion(decision, 0.0) is decision


def test_factory_wires_configured_guard_geometry() -> None:
    config = load_runtime_config("configs/runtime.match.yaml")
    sequence = MatchSequence.from_app_config(config)
    assert sequence._near_field_pickup is not None
    assert sequence._near_field_pickup.commit_age_ns == 150_000_000
    assert config.near_field_grasp.confirmation_frames == 1
    assert sequence._near_field_pickup.fine_alignment_zone_rad == pytest.approx(
        0.08
    )
    assert sequence._near_field_pickup.fine_alignment_min_wheel_velocity_m_s == 0.0
    assert sequence._near_field_pickup.terminal_speed_gain_s_inv == pytest.approx(
        config.match.pickup_terminal_speed_gain_s_inv
    )
    assert sequence._breakup_static_map is config.world.static_map
    assert sequence._breakup_clearance_mm == pytest.approx(
        config.match.robot_footprint_radius_mm
        + config.match.safety_margin_mm
    )
    assert config.world.static_map.safe_zone_polygon_field(config.world.team_color) is not None


def test_approach_checks_following_push_before_moving() -> None:
    sequence = make_sequence(config=runtime_config(breakup_forward_distance_m=0.7),
                             initial_field_position=FieldPoint(0.0, 500.0))
    sequence._breakup_static_map = load_runtime_config(
        "configs/runtime.match.yaml"
    ).world.static_map
    start_sequence(sequence)
    sequence.state = MatchState.APPROACH_CLUSTER
    # 接近本身仅 100 mm 安全，但随后前推将越界。
    sequence._cluster_reference_distance_mm = sequence.config.cluster_breakup_standoff_mm + 100.0
    sequence._cluster_reference_field_point = FieldPoint(0.0, 500.0)
    inject_breakup_plan(sequence)
    decision = sequence.step(10, perception=None, heading_rad=math.pi / 2, cumulative_distance_m=0.0)
    assert decision.reason == "target_path_intersects_safe_zone_stop_and_reselect"
    assert decision.linear_velocity_m_s == 0.0


def test_breakup_safe_parallel_route_continues() -> None:
    sequence = make_sequence(initial_field_position=FieldPoint(0.0, 0.0))
    sequence._breakup_static_map = load_runtime_config(
        "configs/runtime.match.yaml"
    ).world.static_map
    start_sequence(sequence)
    sequence.state = MatchState.BREAKUP_FORWARD
    inject_breakup_plan(sequence)
    decision = sequence.step(10, perception=None, heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is MatchState.BREAKUP_FORWARD
    assert decision.linear_velocity_m_s == sequence.config.breakup_forward_speed_m_s


def test_reselect_waits_for_stop_and_new_frame_then_grabs_next_green() -> None:
    sequence = make_sequence(config=runtime_config(
        opportunistic_single_green_enabled=True,
        safe_zone_calibration_stop_confirm_time_s=0.01,
    ), initial_field_position=FieldPoint(0.0, 500.0))
    start_sequence(sequence)
    sequence.state = MatchState.BREAKUP_FORWARD
    inject_breakup_plan(sequence)
    blocked = sequence.step(10, perception=None, heading_rad=math.pi / 2,
                            cumulative_distance_m=0.0)
    assert blocked.state is MatchState.SEARCH_CLUSTER
    assert blocked.linear_velocity_m_s == 0.0

    def tick(time: int, frame=None, speed=0.0):
        return sequence.step(time, perception=frame, heading_rad=0.0,
                             cumulative_distance_m=0.0,
                             left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)

    rolling = tick(20, snapshot(1, 20), speed=0.1)
    assert rolling.reason == "safe_zone_reselect_waiting_for_stop"
    assert rolling.angular_velocity_rad_s == 0.0
    tick(30)
    old_frame = snapshot(2, 40)
    stopped = tick(10_000_030, old_frame)
    assert stopped.reason == "safe_zone_reselect_waiting_for_new_frame"
    assert tick(10_000_040, old_frame).linear_velocity_m_s == 0.0
    assert sequence._tracker.tracks == ()
    for frame, time in ((3, 10_000_050), (4, 10_000_060)):
        decision = tick(time, snapshot(frame, time, observation(frame, time, GroundPoint(500.0, 0.0))))
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert decision.selected_track_id is not None
    assert not sequence._path_recovery


def test_selection_skips_unsafe_largest_group_for_next_cluster() -> None:
    sequence = make_sequence()
    sequence._latest_heading_rad = math.pi / 2
    unsafe = [GroundPoint(1400.0, y) for y in (-20.0, 0.0, 20.0, 40.0)]
    safe = [GroundPoint(100.0, y) for y in (-1200.0, -1220.0, -1240.0)]
    assert sequence._largest_ground_group(unsafe + safe) == safe
    # 持续看到同一危险团不会再次选中，不依赖 tracker ID 黑名单。
    assert sequence._largest_ground_group(unsafe) is None
    assert sequence._largest_ground_group(unsafe) is None


def test_selection_prefers_green_group_before_larger_non_green_group() -> None:
    sequence = make_sequence()
    sequence._latest_heading_rad = 0.0

    observations = [
        observation(1, 10, GroundPoint(600.0, -20.0), box_x=10.0),
        observation(1, 10, GroundPoint(600.0, 20.0), box_x=30.0),
        observation(
            1,
            10,
            GroundPoint(300.0, -30.0),
            target_class=TargetClass.BLACK_CORE,
            box_x=50.0,
        ),
        observation(
            1,
            10,
            GroundPoint(300.0, 0.0),
            target_class=TargetClass.BLACK_CORE,
            box_x=70.0,
        ),
        observation(
            1,
            10,
            GroundPoint(300.0, 30.0),
            target_class=TargetClass.BLACK_CORE,
            box_x=90.0,
        ),
    ]
    sequence._tracker.update(10, observations)
    sequence._tracker.update(
        20,
        [
            replace(
                item,
                frame_sequence=2,
                capture_timestamp_ns=20,
                result_timestamp_ns=20,
            )
            for item in observations
        ],
    )

    sequence._latest_perception = snapshot(2, 20, *(replace(item, frame_sequence=2,
        capture_timestamp_ns=20, result_timestamp_ns=20) for item in observations))
    measurement = sequence._cluster_ground_measurement(20)

    assert measurement is not None
    assert measurement.center in (GroundPoint(600.0, -20.0), GroundPoint(600.0, 20.0))


def test_breakup_center_uses_field_boundary_minus_gripper_offset() -> None:
    sequence = make_sequence()
    start_sequence(sequence)
    sequence._latest_heading_rad = 0.0

    outside = [
        GroundPoint(1400.0, -20.0),
        GroundPoint(1400.0, 20.0),
    ]
    inside = [
        GroundPoint(600.0, -20.0),
        GroundPoint(600.0, 20.0),
    ]

    assert sequence._largest_ground_group(outside) is None
    assert "breakup_center_out_of_field_boundary" in (
        sequence._last_cluster_rejection_reason or ""
    )
    assert sequence._largest_ground_group(inside) == inside
    assert sequence._breakup_center_within_field_boundary(
        FieldPoint(1300.0, -1300.0)
    )
    assert not sequence._breakup_center_within_field_boundary(
        FieldPoint(1301.0, 0.0)
    )

    # 中点仍在 ±1300 mm 内，但完成接近和配置的前推距离会越界，也必须放弃。
    endpoint_outside = [
        GroundPoint(1200.0, -20.0),
        GroundPoint(1200.0, 20.0),
    ]
    assert sequence._largest_ground_group(endpoint_outside) is None
    assert "breakup_end_out_of_field_boundary" in (
        sequence._last_cluster_rejection_reason or ""
    )


@pytest.mark.parametrize("heading", [math.pi / 2, -math.pi / 2])
def test_green_selection_skips_both_safe_zones(heading) -> None:
    sequence = make_sequence(config=runtime_config(opportunistic_single_green_enabled=True))
    start_sequence(sequence)
    sequence.state = MatchState.SEARCH_CLUSTER
    for frame, time in ((1, 10), (2, 20)):
        decision = sequence.step(time, perception=snapshot(
            frame, time, observation(frame, time, GroundPoint(1400.0, 0.0)),
            observation(frame, time, GroundPoint(300.0, -900.0), box_x=30.0),
        ), heading_rad=heading, cumulative_distance_m=0.0)
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert sequence._selected_green_ground == GroundPoint(300.0, -900.0)


def test_grasp_exclusions_mark_delivered_supplies_but_not_danger() -> None:
    sequence = make_sequence()
    start_sequence(sequence)
    sequence._latest_heading_rad = 0.0

    # 初始位姿在场地原点、航向 0，机器人系坐标与场地坐标一致。
    delivered = observation(1, 10, GroundPoint(0.0, 1400.0))
    outside = observation(1, 10, GroundPoint(300.0, -900.0))
    danger_inside = observation(
        1, 10, GroundPoint(100.0, 1300.0), target_class=TargetClass.BLUE_DANGER,
    )

    filtered = sequence.grasp_excluded_observation_indices(
        snapshot(1, 10, delivered, outside, danger_inside)
    )

    assert filtered == frozenset({0})


@pytest.mark.parametrize("greedy_active", [False, True])
def test_grasp_exclusions_do_not_use_ground_distance(greedy_active) -> None:
    sequence = make_sequence()
    start_sequence(sequence)
    sequence._latest_heading_rad = 0.0
    sequence._near_field_grasp_config = NearFieldGraspConfig()
    sequence._greedy_active = greedy_active
    # Main-camera jaw masking occurs before observations reach match. Nearby
    # objects outside that image region must remain candidates at any K0.x.
    frame = snapshot(1, 10,
        observation(1, 10, GroundPoint(100.0, 10.0)),
        observation(1, 10, GroundPoint(174.4, -40.0)),
        observation(1, 10, GroundPoint(177.3, 20.0)),
        observation(1, 10, GroundPoint(100.0, -20.0), target_class=TargetClass.BLUE_DANGER),
    )
    assert sequence.grasp_excluded_observation_indices(frame) == frozenset()


def test_near_field_plan_with_delivered_member_is_not_committed() -> None:
    from test_near_field_grasp import selector as near_selector, target as near_target

    near_selector_ = near_selector()
    plan = near_selector_.select((near_target(1, x=300.0, y=0.0),)).plan
    assert plan is not None

    # 航向 0 时场地坐标 = 起点 + 机器人系坐标，用起点把同一个计划移到安全区内。
    outside = make_sequence(initial_field_position=FieldPoint(0.0, 0.0))
    start_sequence(outside)
    outside._latest_heading_rad = 0.0
    assert outside._near_field_plan_has_delivered_member(plan) is False
    assert outside._near_field_plan_has_delivered_member(None) is False

    inside = make_sequence(initial_field_position=FieldPoint(-100.0, 1400.0))
    start_sequence(inside)
    inside._latest_heading_rad = 0.0
    assert inside._near_field_plan_has_delivered_member(plan) is True


def test_green_approach_rechecks_route_and_clears_selection() -> None:
    sequence = make_sequence(initial_field_position=FieldPoint(0.0, 500.0))
    start_sequence(sequence)
    sequence.state = MatchState.TRANSPORT_APPROACH_GREEN
    sequence._selected_track_id = 42
    sequence._green_approach_distance_m = 0.8
    sequence._green_reference_heading_rad = math.pi / 2.0
    blocked = sequence.step(10, perception=None, heading_rad=math.pi / 2,
                            cumulative_distance_m=0.0)
    assert blocked.state is MatchState.SEARCH_CLUSTER
    assert blocked.selected_track_id is None
    assert blocked.linear_velocity_m_s == 0.0
    assert blocked.gripper_posture is GripperPosture.TRANSPORT


def test_green_reference_safe_zone_route_reselects_after_stop() -> None:
    sequence = make_sequence(
        config=runtime_config(opportunistic_single_green_enabled=True),
        initial_field_position=FieldPoint(0.0, 0.0),
    )
    start_sequence(sequence)
    sequence.state = MatchState.TRANSPORT_ALIGN_GREEN
    sequence._selected_track_id = 1
    for frame in range(1, 12):
        decision = sequence.step(
            frame * 10,
            perception=snapshot(
                frame,
                frame * 10,
                observation(frame, frame * 10, GroundPoint(1400.0, 0.0)),
            ),
            heading_rad=math.pi / 2.0,
            cumulative_distance_m=0.0,
        )
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason == "target_path_intersects_safe_zone_stop_and_reselect"
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0.0


def test_all_blue_largest_cluster_does_not_hide_smaller_mixed_cluster():
    sequence = make_sequence()
    sequence._latest_heading_rad = 0.0
    sequence._transport_count = 1
    objects = [
        observation(1, 10, GroundPoint(400, -300 + index * 30),
                    target_class=TargetClass.BLUE_DANGER, box_x=5 + index * 15)
        for index in range(3)
    ] + [
        observation(1, 10, GroundPoint(400, 300), box_x=55),
        observation(1, 10, GroundPoint(400, 330), target_class=TargetClass.BLACK_CORE, box_x=75),
    ]
    sequence._tracker.update(10, objects)
    sequence._tracker.update(20, [replace(item, frame_sequence=2, capture_timestamp_ns=20,
                                        result_timestamp_ns=20) for item in objects])
    sequence._latest_perception = snapshot(2, 20, *(replace(item, frame_sequence=2,
        capture_timestamp_ns=20, result_timestamp_ns=20) for item in objects))
    measurement = sequence._cluster_ground_measurement(20)
    assert measurement is not None
    assert measurement.center in (GroundPoint(400,300), GroundPoint(400,330))
    assert len(sequence._cluster_selected_track_ids) == 2
