from __future__ import annotations

from dataclasses import replace
from threading import Event
import time

import cv2
import numpy as np
import pytest
import rescue_vision.perception.visualization as visualization

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.evaluation.report import evaluate_records
from rescue_vision.geometry.ground_projector import GroundProjector
from rescue_vision.geometry.types import GroundPoint, UndistortedPixel
from rescue_vision.perception import (
    ClassProbabilities,
    ColorSegmentationStatus,
    FakeInferenceBackend,
    HsvColorClassifierConfig,
    HsvRange,
    ModelDetection,
    PoseKeypoint,
    PerceptionFrameRenderer,
    RoiColorSegmentation,
    SafeZoneColorConfig,
    StaleObservationError,
    TargetClass,
    TargetObservation,
    TargetPoseDetector,
    UndistortedBoundingBox,
    render_target_observations,
)
from rescue_vision.perception.evaluation_adapter import (
    TargetAnnotation,
    observations_to_evaluation_records,
)


def color_config(**overrides: object) -> HsvColorClassifierConfig:
    config = HsvColorClassifierConfig(
        green_supply=(HsvRange((35, 70, 71), (84, 255, 255)),),
        black_core=(HsvRange((0, 0, 0), (179, 255, 70)),),
        orange_injured=(
            HsvRange((0, 90, 80), (20, 255, 255)),
            HsvRange((170, 90, 80), (179, 255, 255)),
        ),
        blue_danger=(HsvRange((85, 50, 71), (110, 255, 255)),),
        min_color_fraction=0.15,
        morphology_kernel_size=3,
        open_iterations=1,
        close_iterations=1,
        min_component_area_fraction=0.002,
    )
    return replace(config, **overrides)


def detection(
    class_id: int = 0,
    *,
    confidence: float = 0.8,
    k0: UndistortedPixel | None = UndistortedPixel(5.0, 6.0),
    k0_confidence: float = 0.9,
    box: UndistortedBoundingBox | None = None,
    k1: UndistortedPixel | None = None,
    k2: UndistortedPixel | None = None,
) -> ModelDetection:
    return ModelDetection(
        model_class_id=class_id,
        confidence=confidence,
        box=box or UndistortedBoundingBox(2.0, 3.0, 8.0, 9.0),
        keypoints=(
            PoseKeypoint(k0, k0_confidence if k0 is not None else 0.0),
            PoseKeypoint(k1, 0.8 if k1 is not None else 0.0),
            PoseKeypoint(k2, 0.8 if k2 is not None else 0.0),
        ),
    )


def image_with_regions(
    *regions: tuple[UndistortedBoundingBox, tuple[int, int, int]],
) -> np.ndarray:
    hsv = np.full((12, 16, 3), (0, 0, 114), dtype=np.uint8)
    for box, color in regions:
        hsv[
            int(box.y_min) : int(box.y_max),
            int(box.x_min) : int(box.x_max),
        ] = color
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def frame(image: np.ndarray) -> CameraFrame:
    return CameraFrame(7, 1_000_000_000, image)


def detector(
    batches,
    *,
    projector: GroundProjector | None = None,
    classifier: HsvColorClassifierConfig | None = None,
    safe_zone_color: SafeZoneColorConfig | None = None,
    clock_ns=None,
) -> TargetPoseDetector:
    kwargs = {}
    if clock_ns is not None:
        kwargs["clock_ns"] = clock_ns
    return TargetPoseDetector(
        FakeInferenceBackend(batches),
        detection_threshold=0.25,
        k0_threshold=0.5,
        color_classifier=classifier or color_config(),
        max_observation_age_ms=150.0,
        ground_projector=projector,
        safe_zone_color=safe_zone_color,
        **kwargs,
    )


def test_target_classes_follow_pose_convention() -> None:
    assert [item.value for item in TargetClass] == [
        "green_supply",
        "black_core",
        "orange_injured",
        "blue_danger",
    ]
    with pytest.raises(ValueError):
        TargetClass("hazard")


def test_v3_task_class_rejects_unused_k1_k2_slots() -> None:
    with pytest.raises(ValueError, match="must not expose K1/K2"):
        detection(class_id=0, k1=UndistortedPixel(3.0, 4.0))


def test_detector_closes_backend_when_constructor_validation_fails() -> None:
    backend = FakeInferenceBackend([])
    with pytest.raises(ValueError, match="detection_threshold"):
        TargetPoseDetector(
            backend,
            detection_threshold=2.0,
            k0_threshold=0.5,
            color_classifier=color_config(),
            max_observation_age_ms=150.0,
        )

    assert backend.closed


def test_detector_uses_hsv_class_and_projects_k0() -> None:
    projector = GroundProjector(np.array([[2.0, 0, 0], [0, 3.0, 0], [0, 0, 1]]))
    box = UndistortedBoundingBox(2.0, 3.0, 8.0, 9.0)
    image = image_with_regions((box, (60, 255, 200)))
    observations = detector([[detection()]], projector=projector).detect(
        frame(image),
        image,
        result_timestamp_ns=1_020_000_000,
    )

    assert len(observations) == 1
    observation = observations[0]
    assert observation.model_target_class is TargetClass.GREEN_SUPPLY
    assert observation.target_class is TargetClass.GREEN_SUPPLY
    assert observation.class_probabilities.green_supply == pytest.approx(1.0)
    assert set(observation.class_probabilities.as_dict()) == {item.value for item in TargetClass}
    assert observation.detection_confidence == pytest.approx(0.8)
    # 当前相机/模型组合的目标地面点 x 统一补偿 +210（见 detector.py）。
    assert observation.ground_point == GroundPoint(220.0, 18.0)
    assert observation.quality == frozenset()
    segmentation = observation.color_segmentation
    assert segmentation.status is ColorSegmentationStatus.ACCEPTED
    assert segmentation.roi_box == box
    assert segmentation.mask.shape == (6, 6)
    assert np.all(segmentation.mask == 255)
    assert not segmentation.mask.flags.writeable
    with pytest.raises(ValueError):
        segmentation.mask[0, 0] = 0


@pytest.mark.parametrize(
    ("hsv", "expected"),
    [
        ((60, 255, 200), TargetClass.GREEN_SUPPLY),
        ((0, 0, 30), TargetClass.BLACK_CORE),
        ((10, 255, 200), TargetClass.ORANGE_INJURED),
        ((175, 255, 200), TargetClass.ORANGE_INJURED),
        ((95, 150, 200), TargetClass.BLUE_DANGER),
    ],
)
def test_initial_hsv_ranges_classify_official_target_colors(
    hsv: tuple[int, int, int],
    expected: TargetClass,
) -> None:
    box = UndistortedBoundingBox(2.0, 3.0, 8.0, 9.0)
    image = image_with_regions((box, hsv))
    observation = detector([[detection(class_id=list(TargetClass).index(expected))]]).detect(
        frame(image),
        image,
        result_timestamp_ns=1_010_000_000,
    )[0]

    assert observation.target_class is expected
    assert observation.color_segmentation.candidate_class is expected


@pytest.mark.parametrize(
    "class_id,hsv",
    [(0, (60, 255, 200)), (1, (0, 0, 30)),
     (2, (10, 255, 200)), (2, (175, 255, 200)), (3, (95, 150, 200))],
)
def test_detector_processes_only_model_class_color(class_id, hsv, monkeypatch) -> None:
    import rescue_vision.perception.color_segmentation as segmentation

    calls = []
    original = segmentation._class_mask

    def record_mask(roi_hsv, target_class, config):
        calls.append(target_class)
        return original(roi_hsv, target_class, config)

    monkeypatch.setattr(segmentation, "_class_mask", record_mask)
    box = UndistortedBoundingBox(0, 0, 16, 12)
    image = image_with_regions((box, hsv))
    observation = detector([[detection(class_id=class_id, box=box)]]).detect(
        frame(image), image, result_timestamp_ns=1_010_000_000,
    )[0]
    expected = list(TargetClass)[class_id]
    assert calls == [expected]
    assert observation.target_class is expected
    assert observation.class_probabilities.as_dict()[expected.value] == 1.0
    assert np.all(observation.color_segmentation.mask == 255)


def test_cleaned_mask_keeps_large_geometry_and_removes_small_components() -> None:
    box = UndistortedBoundingBox(0, 0, 16, 12)
    hsv = np.full((12, 16, 3), (95, 150, 200), np.uint8)
    hsv[3:9, 4:10] = (60, 255, 200)
    # Two pixels would pass a threshold based on the smaller foreground
    # rectangle. The threshold must still use the full 16x12 detection ROI.
    hsv[5:7, 12] = (60, 255, 200)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    observed = detector(
        [[detection(box=box)]],
        classifier=color_config(open_iterations=0, close_iterations=0,
                                min_component_area_fraction=0.02),
    ).detect(frame(image), image, result_timestamp_ns=1_010_000_000)[0]
    expected = np.zeros((12, 16), np.uint8)
    expected[3:9, 4:10] = 255
    np.testing.assert_array_equal(observed.color_segmentation.mask, expected)
    assert observed.color_segmentation.color_fraction == pytest.approx(36 / 192)


def test_model_class_is_authoritative_over_roi_background() -> None:
    box = UndistortedBoundingBox(2.0, 3.0, 8.0, 9.0)
    blue_image = image_with_regions((box, (95, 150, 200)))
    blue = detector([[detection(class_id=0)]]).detect(
        frame(blue_image),
        blue_image,
        result_timestamp_ns=1_010_000_000,
    )[0]
    assert blue.model_target_class is TargetClass.GREEN_SUPPLY
    assert blue.target_class is TargetClass.GREEN_SUPPLY

    green_image = image_with_regions((box, (60, 255, 200)))
    green = detector([[detection(class_id=3)]]).detect(
        frame(green_image),
        green_image,
        result_timestamp_ns=1_010_000_000,
    )[0]
    assert green.model_target_class is TargetClass.BLUE_DANGER
    assert green.target_class is TargetClass.BLUE_DANGER


def test_missing_k0_uses_bbox_bottom_midpoint_without_color_quality_gate() -> None:
    image = image_with_regions()
    projector = GroundProjector(
        np.array([[2.0, 0, 0], [0, 3.0, 0], [0, 0, 1]])
    )
    observation = detector(
        [[detection(k0_confidence=0.2)]],
        projector=projector,
    ).detect(
        frame(image),
        image,
        result_timestamp_ns=1_010_000_000,
    )[0]

    assert observation.target_class is observation.model_target_class
    assert set(observation.class_probabilities.as_dict()) == {item.value for item in TargetClass}
    assert observation.color_segmentation.candidate_class is None
    assert observation.color_segmentation.status is ColorSegmentationStatus.INSUFFICIENT
    assert observation.k0 == UndistortedPixel(5.0, 9.0)
    assert observation.ground_point == GroundPoint(220.0, 27.0)
    assert observation.quality == frozenset()


def test_high_confidence_model_class_overrides_rejected_color() -> None:
    image = image_with_regions()
    observation = detector([[detection(confidence=0.81)]]).detect(
        frame(image),
        image,
        result_timestamp_ns=1_010_000_000,
    )[0]

    assert observation.model_target_class is TargetClass.GREEN_SUPPLY
    assert observation.target_class is TargetClass.GREEN_SUPPLY
    assert observation.class_probabilities.green_supply == pytest.approx(1.0)
    assert set(observation.class_probabilities.as_dict()) == {item.value for item in TargetClass}
    assert observation.color_segmentation.status is ColorSegmentationStatus.INSUFFICIENT
    assert observation.quality == frozenset()


def test_other_color_does_not_reject_model_color_geometry() -> None:
    box = UndistortedBoundingBox(0.0, 0.0, 16.0, 12.0)
    hsv = np.full((12, 16, 3), (95, 150, 200), dtype=np.uint8)
    hsv[:, :8] = (60, 255, 200)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    observation = detector(
        [[detection(confidence=0.81, box=box)]],
        classifier=color_config(open_iterations=0, close_iterations=0),
    ).detect(
        frame(image),
        image,
        result_timestamp_ns=1_010_000_000,
    )[0]

    assert observation.target_class is TargetClass.GREEN_SUPPLY
    assert set(observation.class_probabilities.as_dict()) == {item.value for item in TargetClass}
    assert observation.color_segmentation.status is ColorSegmentationStatus.ACCEPTED
    assert observation.color_segmentation.color_fraction == pytest.approx(0.5)
    assert observation.quality == frozenset()


def test_model_class_does_not_create_color_override_quality() -> None:
    image = image_with_regions()
    observation = detector([[detection(confidence=0.8)]]).detect(
        frame(image),
        image,
        result_timestamp_ns=1_010_000_000,
    )[0]

    assert observation.target_class is observation.model_target_class
    assert observation.quality == frozenset()


def test_low_coverage_keeps_candidate_roi_mask_for_diagnostics() -> None:
    box = UndistortedBoundingBox(2.2, 3.2, 8.0, 9.0)
    hsv = np.full((12, 16, 3), (0, 0, 114), dtype=np.uint8)
    hsv[3:6, 2:5] = (60, 255, 200)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    observation = detector(
        [[detection(box=box)]],
        classifier=color_config(
            min_color_fraction=0.5,
            open_iterations=0,
            close_iterations=0,
        ),
    ).detect(
        frame(image),
        image,
        result_timestamp_ns=1_010_000_000,
    )[0]

    segmentation = observation.color_segmentation
    assert observation.target_class is observation.model_target_class
    assert segmentation.candidate_class is TargetClass.GREEN_SUPPLY
    assert segmentation.status is ColorSegmentationStatus.INSUFFICIENT
    assert segmentation.roi_box == UndistortedBoundingBox(2.0, 3.0, 8.0, 9.0)
    assert segmentation.mask.shape == (6, 6)
    assert np.count_nonzero(segmentation.mask) == 9


def test_two_color_roi_retains_only_model_color_mask() -> None:
    box = UndistortedBoundingBox(0.0, 0.0, 16.0, 12.0)
    hsv = np.full((12, 16, 3), (95, 150, 200), dtype=np.uint8)
    hsv[:, :8] = (60, 255, 200)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    observation = detector(
        [[detection(box=box)]],
        classifier=color_config(open_iterations=0, close_iterations=0),
    ).detect(
        frame(image),
        image,
        result_timestamp_ns=1_010_000_000,
    )[0]

    assert observation.target_class is observation.model_target_class
    assert set(observation.class_probabilities.as_dict()) == {item.value for item in TargetClass}
    assert observation.color_segmentation.status is ColorSegmentationStatus.ACCEPTED
    assert np.all(observation.color_segmentation.mask[:, :8] == 255)
    assert not np.any(observation.color_segmentation.mask[:, 8:])
    assert observation.quality == frozenset()


def test_missing_model_color_geometry_exports_empty_candidate() -> None:
    box = UndistortedBoundingBox(0, 0, 16, 12)
    image = image_with_regions((box, (95, 150, 200)))
    observation = detector([[detection(box=box)]]).detect(
        frame(image), image, result_timestamp_ns=1_010_000_000,
    )[0]
    records = observations_to_evaluation_records(
        sample_id="model_green_blue_roi", annotations=(), observations=(observation,),
        capture_timestamp_ns=1_000_000_000, result_timestamp_ns=1_010_000_000,
    )
    assert len(records) == 1
    assert records[0]["predicted_class"] == "green_supply"
    assert records[0]["hsv_candidate_class"] is None
    assert records[0]["hsv_status"] == "insufficient"
    assert records[0]["hsv_color_fraction"] == 0.0
    assert "hsv_dominance" not in records[0]


def test_morphology_removes_isolated_color_noise() -> None:
    box = UndistortedBoundingBox(2.0, 3.0, 8.0, 9.0)
    hsv = np.full((12, 16, 3), (0, 0, 114), dtype=np.uint8)
    hsv[5, 5] = (60, 255, 200)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    observation = detector([[detection(box=box)]]).detect(
        frame(image),
        image,
        result_timestamp_ns=1_010_000_000,
    )[0]

    assert observation.target_class is observation.model_target_class
    assert not np.any(observation.color_segmentation.mask)


def test_detector_filters_low_detection_and_supports_empty() -> None:
    image = image_with_regions()
    result = detector([[detection(confidence=0.1)], []]).detect(
        frame(image),
        image,
        result_timestamp_ns=1_010_000_000,
    )
    assert len(result) == 0


def test_detector_rejects_stale_and_dispatches_field_classes() -> None:
    image = image_with_regions()
    with pytest.raises(StaleObservationError, match="exceeds") as raised:
        detector([[detection()]]).detect(
            frame(image),
            image,
            result_timestamp_ns=1_151_000_000,
        )
    assert raised.value.age_ms == pytest.approx(151.0)
    assert raised.value.max_age_ms == pytest.approx(150.0)
    # The field-coordinate assertion intentionally exercises the same ground
    # projection path as a deployed camera configuration.
    field_result = detector(
        [[detection(class_id=4)]],
        projector=GroundProjector(np.eye(3)),
    ).detect(
        frame(image),
        image,
        result_timestamp_ns=1_010_000_000,
    )
    assert field_result.observations == ()
    assert field_result.field_features.center_cross is not None
    assert field_result.field_features.center_cross.intersection_ground == GroundPoint(
        215.0,
        6.0,
    )


def test_safe_zone_three_keypoints_share_frame_and_project_to_ground() -> None:
    image = image_with_regions()
    projector = GroundProjector(np.eye(3))
    output = detector(
        [[detection(
            class_id=5,
            k0=UndistortedPixel(5.0, 6.0),
            k1=UndistortedPixel(7.0, 7.0),
            k2=UndistortedPixel(3.0, 7.0),
        )]],
        projector=projector,
    ).detect(frame(image), image, result_timestamp_ns=1_010_000_000)

    assert output.observations == ()
    assert output.field_features.frame_sequence == 7
    zone = output.field_features.safe_zones[0]
    assert zone.ground_anchor.ground == GroundPoint(215.0, 6.0)
    assert zone.image_left_landmark.ground == GroundPoint(213.0, 7.0)
    assert zone.image_right_landmark.ground == GroundPoint(217.0, 7.0)
    assert zone.image_left_landmark.undistorted.u < zone.image_right_landmark.undistorted.u
    assert zone.physical_color.value == "unknown"


def test_safe_zone_color_evidence_is_separate_from_target_hsv_classification() -> None:
    box = UndistortedBoundingBox(2.0, 3.0, 8.0, 9.0)
    image = image_with_regions((box, (0, 255, 200)))
    safe_color = SafeZoneColorConfig(
        enabled=True,
        red_hsv_ranges=(((0, 100, 100), (10, 255, 255)),),
        blue_hsv_ranges=(((90, 100, 100), (110, 255, 255)),),
        min_fraction=0.5,
        min_margin=0.1,
    )
    output = detector(
        [[detection(
            class_id=5,
            box=box,
            k1=UndistortedPixel(3.0, 7.0),
            k2=UndistortedPixel(7.0, 7.0),
        )]],
        safe_zone_color=safe_color,
    ).detect(frame(image), image, result_timestamp_ns=1_010_000_000)

    assert output.field_features.safe_zones[0].physical_color.value == "red"


@pytest.mark.parametrize("red_fraction,blue_fraction,identity", [
    (0.,.049,"unknown"), (0.,.05,"blue"), (0.,.0752,"blue"),
    (.0752,0.,"red"), (.06,.0752,"unknown"), (0.,0.,"unknown"),
])
def test_safe_zone_color_five_percent_threshold_preserves_color_margin(
    red_fraction,blue_fraction,identity,
):
    from rescue_vision.config import load_runtime_config

    config=load_runtime_config("configs/runtime.match.yaml").perception.safe_zone_color
    assert config.min_fraction==.05 and config.min_margin==.03
    image=np.full((100,200,3),245,np.uint8)
    pixels=image.reshape(-1,3)
    red_count=round(len(pixels)*red_fraction)
    blue_count=round(len(pixels)*blue_fraction)
    pixels[:red_count]=(0,0,230)
    pixels[red_count:red_count+blue_count]=(230,100,0)
    box=UndistortedBoundingBox(0.,0.,200.,100.)
    output=detector([[detection(class_id=5,box=box)]],safe_zone_color=config).detect(
        frame(image),image,result_timestamp_ns=1_010_000_000)
    assert output.field_features.safe_zones[0].physical_color.value==identity
    assert output.field_features.safe_zones[0].color_fractions==pytest.approx((red_fraction,blue_fraction),abs=.00005)


@pytest.mark.parametrize(
    "floor_hue,expected_color",
    [(177, "red"), (121, "blue"), (122, "unknown")],
)
def test_match_safe_zone_hsv_resolves_floor_without_voting_for_cargo_or_fence(
    floor_hue, expected_color,
):
    from rescue_vision.config import load_runtime_config

    config = load_runtime_config("configs/runtime.match.yaml").perception.safe_zone_color
    hsv = np.full((60, 100, 3), (0, 0, 190), dtype=np.uint8)
    hsv[:, :8] = (floor_hue, 180, 160)
    hsv[:, 8:18] = (5, 200, 180)
    hsv[:, 30:55] = (130, 180, 140)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    box = UndistortedBoundingBox(0.0, 0.0, 100.0, 60.0)
    output = detector([[detection(class_id=5, box=box)]], safe_zone_color=config).detect(
        frame(image), image, result_timestamp_ns=1_010_000_000)
    zone = output.field_features.safe_zones[0]
    assert zone.physical_color.value == expected_color


def _fence_test_image(purple_hue: int) -> np.ndarray:
    hsv = np.full((70, 80, 3), (0, 0, 114), dtype=np.uint8)
    hsv[40:46, 23:37] = (purple_hue, 150, 140)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def test_near_side_purple_fence_is_checked_only_near_zone_detection_box() -> None:
    target_box = UndistortedBoundingBox(20.0, 20.0, 40.0, 40.0)
    zone_box = UndistortedBoundingBox(0.0, 0.0, 60.0, 50.0)
    image = _fence_test_image(130)
    target = detection(class_id=0, box=target_box)
    zone = detection(class_id=5, box=zone_box, k1=UndistortedPixel(10.0, 20.0),
                     k2=UndistortedPixel(50.0, 20.0))

    checked = detector([[target, zone]]).detect(
        frame(image), image, result_timestamp_ns=1_010_000_000,
    ).observations[0]
    assert checked.near_side_purple_fence_checked
    assert checked.near_side_purple_fence_visible

    unchecked = detector([[target]]).detect(
        frame(image), image, result_timestamp_ns=1_010_000_000,
    ).observations[0]
    assert not unchecked.near_side_purple_fence_checked
    assert not unchecked.near_side_purple_fence_visible

    distant_zone = replace(zone, box=UndistortedBoundingBox(50.0, 0.0, 80.0, 30.0))
    distant = detector([[target, distant_zone]]).detect(
        frame(image), image, result_timestamp_ns=1_010_000_000,
    ).observations[0]
    assert not distant.near_side_purple_fence_checked
    assert not distant.near_side_purple_fence_visible


def test_gripper_mat_purple_does_not_count_as_near_side_fence() -> None:
    target_box = UndistortedBoundingBox(20.0, 20.0, 40.0, 40.0)
    zone_box = UndistortedBoundingBox(0.0, 0.0, 60.0, 50.0)
    image = _fence_test_image(153)
    target = detection(class_id=0, box=target_box)
    zone = detection(class_id=5, box=zone_box, k1=UndistortedPixel(10.0, 20.0),
                     k2=UndistortedPixel(50.0, 20.0))

    observation = detector([[target, zone]]).detect(
        frame(image), image, result_timestamp_ns=1_010_000_000,
    ).observations[0]
    assert observation.near_side_purple_fence_checked
    assert not observation.near_side_purple_fence_visible


def test_purple_elsewhere_in_frame_does_not_count_as_near_side_fence() -> None:
    target_box = UndistortedBoundingBox(20.0, 20.0, 40.0, 40.0)
    hsv = np.full((70, 80, 3), (0, 0, 114), dtype=np.uint8)
    hsv[:20] = (130, 150, 140)
    hsv[50:] = (130, 150, 140)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    target = detection(class_id=0, box=target_box)
    zone = detection(class_id=5, box=UndistortedBoundingBox(0.0, 0.0, 60.0, 50.0))
    observation = detector([[target, zone]]).detect(
        frame(image), image, result_timestamp_ns=1_010_000_000,
    ).observations[0]
    assert observation.near_side_purple_fence_checked
    assert not observation.near_side_purple_fence_visible


def test_realtime_detector_drops_only_stale_observations() -> None:
    image = image_with_regions()
    result = detector([[detection()]]).detect_realtime(
        frame(image),
        image,
        result_timestamp_ns=1_151_000_000,
    )

    assert result.observations == ()
    assert result.stale_dropped
    assert result.dropped_stale_age_ms == pytest.approx(151.0)


def test_realtime_detector_returns_current_observations() -> None:
    image = image_with_regions()
    result = detector([[detection()]]).detect_realtime(
        frame(image),
        image,
        result_timestamp_ns=1_010_000_000,
    )

    assert len(result.observations) == 1
    assert not result.stale_dropped
    assert result.dropped_stale_age_ms is None


def test_detector_timing_is_taken_after_all_postprocessing() -> None:
    image = image_with_regions()
    ticks = iter((1_000_000_010, 1_000_000_020, 1_000_000_030, 1_000_000_040))
    result = detector(
        [[detection(class_id=4)]],
        clock_ns=lambda: next(ticks),
    ).detect(CameraFrame(7, 1_000_000_000, image), image)

    assert result.timing.result_timestamp_ns == 1_000_000_040
    assert result.field_features.result_timestamp_ns == 1_000_000_040
    assert result.timing.inference_completed_timestamp_ns == 1_000_000_020
    assert result.timing.postprocess_ns == 20


def test_realtime_detector_drops_when_postprocessing_makes_result_stale() -> None:
    image = image_with_regions()
    ticks = iter((1_000_000_010, 1_000_000_020, 1_000_000_030, 1_200_000_000))
    result = detector(
        [[detection()]],
        clock_ns=lambda: next(ticks),
    ).detect_realtime(CameraFrame(7, 1_000_000_000, image), image)

    assert result.frame_sequence == 7
    assert result.stale_dropped
    assert result.timing.result_timestamp_ns == 1_200_000_000
    assert result.dropped_stale_age_ms == pytest.approx(200.0)


def test_realtime_detector_preserves_non_stale_errors() -> None:
    image = image_with_regions()
    with pytest.raises(ValueError, match="uint8"):
        detector([[]]).detect_realtime(
            frame(image),
            image.astype(np.float32),
            result_timestamp_ns=1_010_000_000,
        )


def test_perception_visualization_isolated_and_marks_stale_results() -> None:
    image = image_with_regions()
    observations = detector([[detection()]]).detect(
        frame(image),
        image,
        result_timestamp_ns=1_010_000_000,
    )
    original = image.copy()

    preview = render_target_observations(image, observations)
    stale_preview = render_target_observations(
        image,
        (),
        dropped_stale_age_ms=151.0,
    )

    assert np.array_equal(image, original)
    assert preview.shape == image.shape
    assert not np.array_equal(preview, image)
    assert not np.array_equal(stale_preview, image)


def test_perception_masks_are_opt_in_and_preserve_geometry(monkeypatch) -> None:
    image = np.full((160, 200, 3), (30, 180, 30), dtype=np.uint8)
    raw = detection(box=UndistortedBoundingBox(20, 40, 160, 140),
                    k0=UndistortedPixel(30, 50))
    observation = detector([[raw]]).detect(
        frame(image), image, result_timestamp_ns=1_010_000_000,
    ).observations[0]
    mask_before = observation.color_segmentation.mask.copy()
    draw_mask = visualization._draw_observation_mask
    calls = []

    def record_mask(*args):
        calls.append(True)
        return draw_mask(*args)

    monkeypatch.setattr(visualization, "_draw_observation_mask", record_mask)
    preview = render_target_observations(image, [observation])
    assert not calls  # No mask scan, pixel selection or blend on the default path.
    assert np.array_equal(preview[100, 100], image[100, 100])
    assert not np.array_equal(preview[40, 20], image[40, 20])  # bbox remains.
    debug = render_target_observations(image, [observation], show_masks=True)
    assert calls == [True]
    assert not np.array_equal(debug[100, 100], image[100, 100])
    np.testing.assert_array_equal(observation.color_segmentation.mask, mask_before)


def test_render_demand_does_not_disable_inference_or_dataset_capture(monkeypatch) -> None:
    image = image_with_regions()
    renderer = PerceptionFrameRenderer(
        lambda: detector([[detection()]] * 4), render_enabled=False,
        retain_detection_sample=True, report_timing=False,
    )
    calls = []
    original_render = visualization.render_target_observations

    def render(*args, **kwargs):
        calls.append(True)
        return original_render(*args, **kwargs)

    monkeypatch.setattr(visualization, "render_target_observations", render)

    def submit_and_wait(sequence, *, want_render=False):
        source = CameraFrame(sequence, time.monotonic_ns(), image)
        renderer.submit(source)
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            snapshot = renderer.latest_snapshot()
            drawn = renderer.latest()
            if (snapshot is not None and snapshot.frame_sequence == sequence
                    and (not want_render or drawn is not None and drawn.sequence == sequence)):
                return source
            time.sleep(0.005)
        pytest.fail(f"frame {sequence} did not finish")

    renderer.start()
    try:
        submit_and_wait(1)
        assert renderer._render_thread is None
        assert renderer.latest() is None
        assert not calls
        renderer.set_render_enabled(True)
        source = submit_and_wait(2, want_render=True)
        assert renderer.latest().timestamp_ns == source.timestamp_ns
        assert renderer.latest_detection_sample()[0] is source
        renderer.set_render_enabled(False)
        assert renderer.latest() is None
        previous_calls = len(calls)
        source = submit_and_wait(3)
        assert renderer.latest_detection_sample()[0] is source
        assert len(calls) == previous_calls
        assert renderer.latest() is None
        renderer.set_render_enabled(True)
        submit_and_wait(4, want_render=True)
    finally:
        renderer.stop()
    assert renderer._render_thread is None


def test_disconnected_consumer_drops_inflight_render_without_blocking_snapshot(monkeypatch) -> None:
    image = image_with_regions()
    entered, release, returned = Event(), Event(), Event()
    original_render = visualization.render_target_observations

    def slow_render(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=1)
        result = original_render(*args, **kwargs)
        returned.set()
        return result

    monkeypatch.setattr(visualization, "render_target_observations", slow_render)
    renderer = PerceptionFrameRenderer(lambda: detector([[detection()]]), report_timing=False)
    renderer.start()
    try:
        renderer.submit(CameraFrame(1, time.monotonic_ns(), image))
        assert entered.wait(timeout=1)
        snapshot = renderer.latest_snapshot()
        assert snapshot is not None and snapshot.frame_sequence == 1
        renderer.set_render_enabled(False)
        renderer.set_render_enabled(True)  # New consumer must not receive the old render.
        release.set()
        assert returned.wait(timeout=1)
    finally:
        release.set()
        renderer.stop()  # joins in-flight render, making the publication assertion deterministic.
    assert renderer._latest_frame is None


def test_perception_frame_renderer_keeps_latest_result_off_realtime_thread() -> None:
    image = image_with_regions()
    source_frame = CameraFrame(7, time.monotonic_ns() - 1_000_000, image)
    renderer = PerceptionFrameRenderer(
        lambda: detector([[detection()]]),
    )
    renderer.start()
    try:
        renderer.submit(source_frame)
        deadline = time.monotonic() + 1.0
        rendered = None
        while time.monotonic() < deadline:
            rendered = renderer.latest()
            if rendered is not None:
                break
            time.sleep(0.001)
        assert rendered is not None
        assert rendered.sequence == source_frame.sequence
        assert rendered.timestamp_ns == source_frame.timestamp_ns
        assert not np.array_equal(rendered.image_bgr, source_frame.image_bgr)
        assert np.any(np.all(rendered.image_bgr == (255, 0, 255), axis=2))
        snapshot = renderer.latest_snapshot()
        assert snapshot is not None
        assert snapshot.frame_sequence == source_frame.sequence
        assert len(snapshot.observations) == 1

        next_frame = CameraFrame(8, time.monotonic_ns() - 1_000_000, image)
        renderer.submit(next_frame)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            rendered = renderer.latest()
            if rendered is not None and rendered.sequence == next_frame.sequence:
                break
            time.sleep(0.001)
        assert rendered is not None
        assert rendered.sequence == next_frame.sequence
    finally:
        renderer.stop()


def test_perception_snapshot_is_published_before_slow_render(monkeypatch) -> None:
    image = image_with_regions()
    source_frame = CameraFrame(8, time.monotonic_ns() - 1_000_000, image)
    render_started = Event()
    release_render = Event()
    original_render = visualization.render_target_observations

    def blocked_render(*args, **kwargs):
        render_started.set()
        assert release_render.wait(timeout=1.0)
        return original_render(*args, **kwargs)

    monkeypatch.setattr(visualization, "render_target_observations", blocked_render)
    renderer = PerceptionFrameRenderer(
        lambda: detector([[detection()]]),
    )
    renderer.start()
    try:
        renderer.submit(source_frame)
        assert render_started.wait(timeout=1.0)
        deadline = time.monotonic() + 1.0
        snapshot = None
        while time.monotonic() < deadline:
            snapshot = renderer.latest_snapshot()
            if snapshot is not None:
                break
            time.sleep(0.001)
        assert snapshot is not None
        assert snapshot.frame_sequence == source_frame.sequence
        assert renderer.latest() is None
    finally:
        release_render.set()
        renderer.stop()


def test_perception_frame_renderer_initializes_detector_during_start() -> None:
    calls: list[object] = []

    def build_detector() -> TargetPoseDetector:
        detector_instance = detector([[detection()]])
        calls.append(detector_instance)
        return detector_instance

    renderer = PerceptionFrameRenderer(build_detector)
    renderer.start()
    try:
        assert len(calls) == 1
    finally:
        renderer.stop()


def test_perception_snapshot_freshness_rejects_future_and_stale_results() -> None:
    image = image_with_regions()
    observation_result = detector([[detection()]]).detect(
        CameraFrame(7, 1_000_000_000, image),
        image,
        result_timestamp_ns=1_010_000_000,
    )
    snapshot = visualization.PerceptionSnapshot(
        7,
        1_000_000_000,
        1_010_000_000,
        observation_result.observations,
        observation_result.field_features,
        timing=observation_result.timing,
    )
    assert snapshot.is_fresh(1_100_000_000, 150.0)
    assert not snapshot.is_fresh(999_000_000, 150.0)
    assert not snapshot.is_fresh(1_151_000_000, 150.0)


def test_perception_frame_renderer_can_disable_render_side_path() -> None:
    image = image_with_regions()
    renderer = PerceptionFrameRenderer(
        lambda: detector([[detection()]]),
        render_enabled=False,
    )
    renderer.start()
    try:
        renderer.submit(CameraFrame(7, time.monotonic_ns() - 1_000_000, image))
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            if renderer.latest_snapshot() is not None:
                break
            time.sleep(0.001)
        assert renderer.latest_snapshot() is not None
        assert renderer.latest() is None
    finally:
        renderer.stop()


def test_invalid_observation_coordinates_fail() -> None:
    box = UndistortedBoundingBox(0, 0, 5, 5)
    segmentation = RoiColorSegmentation(
        candidate_class=TargetClass.GREEN_SUPPLY,
        status=ColorSegmentationStatus.ACCEPTED,
        roi_box=box,
        mask=np.full((5, 5), 255, dtype=np.uint8),
        color_fraction=1.0,
    )
    with pytest.raises(ValueError, match="outside"):
        TargetObservation(
            frame_sequence=0,
            capture_timestamp_ns=0,
            result_timestamp_ns=1,
            image_size=(10, 10),
            model_target_class=TargetClass.GREEN_SUPPLY,
            target_class=TargetClass.GREEN_SUPPLY,
            class_probabilities=ClassProbabilities.from_top_class(
                TargetClass.GREEN_SUPPLY, 1.0
            ),
            detection_confidence=0.8,
            box=box,
            color_segmentation=segmentation,
            k0=UndistortedPixel(11, 1),
            k0_confidence=0.9,
            ground_point=None,
            quality=frozenset(),
        )


def test_observations_to_evaluation_records_full_chain() -> None:
    blue_box = UndistortedBoundingBox(0, 0, 4, 4)
    green_box = UndistortedBoundingBox(10, 0, 14, 4)
    image = image_with_regions(
        (blue_box, (95, 150, 200)),
        (green_box, (60, 255, 200)),
    )
    observations = detector(
        [
            [
                detection(class_id=3, box=blue_box),
                detection(class_id=0, box=green_box),
            ]
        ]
    ).detect(
        frame(image),
        image,
        result_timestamp_ns=1_020_000_000,
    )
    annotations = [
        TargetAnnotation(
            "truth_1",
            TargetClass.GREEN_SUPPLY,
            blue_box,
        ),
        TargetAnnotation(
            "truth_2",
            TargetClass.ORANGE_INJURED,
            UndistortedBoundingBox(5, 5, 9, 9),
        ),
    ]
    records = observations_to_evaluation_records(
        sample_id="sample",
        annotations=annotations,
        observations=observations,
        capture_timestamp_ns=1_000_000_000,
        result_timestamp_ns=1_020_000_000,
    )
    report = evaluate_records(
        records,
    )
    assert report["failure_count"] == 3
    assert report["per_class"]["blue_danger"]["false_positive"] == 1
    assert report["per_class"]["orange_injured"]["false_negative"] == 1
    matched = next(record for record in records if record["object_id"] == "truth_1")
    assert matched["confidence"] == pytest.approx(0.8)
    assert matched["model_predicted_class"] == "blue_danger"
    assert matched["hsv_candidate_class"] == "blue_danger"
    assert matched["hsv_status"] == "accepted"
    assert matched["hsv_color_fraction"] == pytest.approx(1.0)
    assert "hsv_dominance" not in matched
    assert matched["quality"] == []


def test_detection_set_metrics_report_box_area() -> None:
    image = image_with_regions()
    result = detector([[detection()]]).detect_realtime(
        frame(image),
        image,
        result_timestamp_ns=1_010_000_000,
    )

    metrics = visualization.detection_set_metrics(
        result.observations,
        result.field_features,
    )

    box = result.observations[0].box
    expected_kpx = (box.x_max - box.x_min) * (box.y_max - box.y_min) / 1000.0
    assert metrics["obs_count"] == 1.0
    assert metrics["obs_area_kpx"] == pytest.approx(expected_kpx)
    assert metrics["max_box_kpx"] == pytest.approx(expected_kpx)
    assert metrics["field_area_kpx"] >= 0.0


def test_detection_set_metrics_tolerate_empty_frame() -> None:
    assert visualization.detection_set_metrics((), None) == {
        "obs_count": 0.0,
        "obs_area_kpx": 0.0,
        "max_box_kpx": 0.0,
        "field_area_kpx": 0.0,
    }


@pytest.mark.parametrize('retain', [False, True])
def test_renderer_retains_same_unpainted_frame_and_model_pose_without_preview(retain):
    image = image_with_regions()
    source = CameraFrame(7, time.monotonic_ns() - 1_000_000, image)
    raw = detection(k0_confidence=0.1)
    renderer = PerceptionFrameRenderer(
        lambda: detector([[raw]]), render_enabled=False, report_timing=False,
        retain_detection_sample=retain,
    )
    renderer.start()
    try:
        renderer.submit(source)
        deadline = time.monotonic() + 1.0
        while renderer.latest_snapshot() is None and time.monotonic() < deadline:
            time.sleep(0.005)
        assert renderer.latest_snapshot() is not None
        assert renderer.latest() is None
        pair = renderer.latest_detection_sample()
        if retain:
            assert pair is not None
            assert pair[0] is source
            assert pair[1].frame_sequence == source.sequence
            assert pair[1].model_detections == (raw,)
            # Low-confidence model K0 remains raw, independent of geometry fallback.
            assert pair[1].model_detections[0].keypoints[0].confidence == 0.1
        else:
            assert pair is None
        renderer.clear_latest()
        assert renderer.latest_detection_sample() is None
    finally:
        renderer.stop()
