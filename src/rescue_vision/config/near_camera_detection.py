"""近场原图检测 profile；独立于主相机去畸变 HSV 和地面标定。"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.perception.near_camera import NearCameraDetectorConfig
from rescue_vision.perception.types import HsvColorClassifierConfig, HsvRange, TargetClass

if TYPE_CHECKING:
    from rescue_vision.perception.near_camera import NearCameraDetector


@dataclass(frozen=True, slots=True)
class NearDetectionConfig:
    mode: str = "hsv"
    model_manifest_path: Path | None = None
    supply_vote_required: int = 3
    supply_vote_window: int = 5
    startup_gripper_calibration: bool = True
    right_tip_inner_edge_enabled: bool = False

    def __post_init__(self) -> None:
        if type(self.startup_gripper_calibration) is not bool:
            raise ValueError("near_detection.startup_gripper_calibration must be a boolean, "
                             f"got {self.startup_gripper_calibration!r}.")
        if type(self.right_tip_inner_edge_enabled) is not bool:
            raise ValueError(
                "pre_match_features.right_tip_inner_edge_enabled must be a boolean, "
                f"got {self.right_tip_inner_edge_enabled!r}."
            )
        required, window = self.supply_vote_required, self.supply_vote_window
        if type(required) is not int or type(window) is not int or not 1 <= required <= window:
            raise ValueError(
                "near_detection requires 1 <= supply_vote_required <= supply_vote_window, "
                f"got {required!r}/{window!r}."
            )

    def load_profile(self, profile_path: str | Path) -> NearCameraDetectorConfig:
        return replace(
            load_near_camera_detector_config(profile_path),
            right_tip_inner_edge_enabled=self.right_tip_inner_edge_enabled,
        )

    @contextmanager
    def detector(
        self, profile_path: Path, image_size: tuple[int, int], empty_reference: Path | None = None,
        *, d2_delivery_check: bool = False,
    ) -> Iterator[NearCameraDetector]:
        from rescue_vision.perception.near_camera import NearCameraDetector

        profile = self.load_profile(profile_path)
        if profile.image_size != image_size:
            raise ValueError(f"near_camera image_size={image_size} differs from profile={profile.image_size}")
        if self.mode == "hsv":
            reference = load_near_camera_empty_reference(empty_reference or profile.empty_reference_path)
            yield NearCameraDetector(profile, empty_reference=reference, d2_delivery_check=d2_delivery_check)
            return

        from rescue_vision.perception.near_seam import TensorRTNearSeamBackend

        if empty_reference is not None:
            raise ValueError("near empty reference override requires near_detection.mode=hsv")
        assert self.model_manifest_path is not None
        backend = TensorRTNearSeamBackend(self.model_manifest_path, image_size)
        try:
            yield NearCameraDetector(profile, segment=backend.infer, d2_delivery_check=d2_delivery_check)
        finally:
            backend.close()


def load_near_camera_detector_config(path: str | Path) -> NearCameraDetectorConfig:
    with Path(path).open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    expected = {field.name for field in fields(NearCameraDetectorConfig)} - {"right_tip_inner_edge_enabled"}
    required = expected - {
        "black_recovery_min_closed_area_px", "safe_zone_border_hsv_range", "safe_zone_border_min_fraction",
        "start_zone_hsv_range", "start_zone_min_fraction",
        "half_clamp_endpoint_tolerance_px", "half_clamp_template_min_rear_fraction",
    }
    if not isinstance(data, dict) or not required <= set(data) <= expected:
        raise ValueError(f"near camera profile requires keys {sorted(required)}, got {data!r}")
    reference_path = data["empty_reference_path"]
    if reference_path is not None:
        if not isinstance(reference_path, str) or not reference_path.strip():
            raise ValueError(f"near empty_reference_path must be a nonempty path or null, got {reference_path!r}")
        data["empty_reference_path"] = (Path(path).resolve().parent / reference_path).resolve()
    data["image_size"] = tuple(data["image_size"])
    data["roi_normalized"] = tuple(tuple(point) for point in data["roi_normalized"])
    data["black_roi_normalized"] = tuple(tuple(point) for point in data["black_roi_normalized"])
    for name in ("arm_pivots_normalized", "arm_reference_tips_normalized", "left_arm_outline_normalized", "right_arm_outline_normalized", "left_inner_edge_normalized", "right_inner_edge_normalized", "reference_white_polygon_normalized"):
        data[name] = tuple(tuple(point) for point in data[name])
    data["body_exclusions_normalized"] = tuple(tuple(tuple(point) for point in polygon) for polygon in data["body_exclusions_normalized"])
    color_ranges = data["colors"]
    if set(color_ranges) != {kind.value for kind in TargetClass}:
        raise ValueError(f"near colors must contain four classes, got {color_ranges!r}")
    data["colors"] = HsvColorClassifierConfig(
        **{kind.value: tuple(HsvRange(tuple(r["lower"]), tuple(r["upper"])) for r in color_ranges[kind.value])
           for kind in TargetClass},
        min_color_fraction=0, morphology_kernel_size=3, open_iterations=1, close_iterations=0, min_component_area_fraction=0,
    )
    for name in ("arm_range", "right_arm_range", "safe_zone_border_hsv_range", "start_zone_hsv_range"):
        if name in data:
            hsv = data[name]
            data[name] = HsvRange(tuple(hsv["lower"]), tuple(hsv["upper"]))
    config = NearCameraDetectorConfig(**data)
    for name in ("growth_radius_px", "color_close_diameter_px",
                 "black_open_diameter_px", "tip_end_band_px", "tip_end_cap_max_u_delta_px",
                 "reference_shadow_margin_px"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"near {name} must be a positive integer, got {value!r}")
    for name in ("black_open_diameter_px", "color_close_diameter_px"):
        if getattr(config, name) % 2 == 0:
            raise ValueError(f"near {name} must be odd, got {getattr(config, name)}")
    if len(config.image_size) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in config.image_size):
        raise ValueError(f"near image_size must be (width,height), got {config.image_size!r}")
    polygons = {name: getattr(config, name) for name in (
        "roi_normalized", "black_roi_normalized", "left_arm_outline_normalized", "right_arm_outline_normalized", "left_inner_edge_normalized", "right_inner_edge_normalized", "reference_white_polygon_normalized")}
    polygons.update({f"body_exclusions_normalized[{i}]": points
                     for i, points in enumerate(config.body_exclusions_normalized)})
    for name, points in polygons.items():
        _validate_normalized_points(name, points, minimum=3)
    if len(config.left_inner_edge_normalized) != len(config.right_inner_edge_normalized):
        raise ValueError("near inner edges require equal point counts for preview arcs, "
                         f"got left={len(config.left_inner_edge_normalized)} right={len(config.right_inner_edge_normalized)}")
    for name in ("arm_pivots_normalized", "arm_reference_tips_normalized"):
        points = getattr(config, name)
        _validate_normalized_points(name, points, minimum=2)
        if len(points) != 2:
            raise ValueError(f"near {name} requires left/right pair, got {points!r}")
    for name in ("min_area_fraction", "black_min_area_fraction", "black_weak_min_area_fraction",
                 "black_min_triangle_fill", "black_weak_min_triangle_fill", "black_min_solidity",
                 "black_weak_min_solidity", "black_weak_max_arm_overlap", "cube_split_min_fill",
                 "orange_min_rect_fill",
                 "supply_count_round_up_fraction", "supply_min_count_overlap_fraction",
                 "cube_contact_min_concavity_fraction", "split_min_seed_fraction", "split_min_seed_diameter_fraction",
                 "orange_contact_min_concavity_fraction",
                 "arm_bottom_fraction", "arm_min_height_fraction", "tip_occlusion_fraction",
                 "reference_body_min_v_fraction", "reference_body_max_value_ratio", "gripper_min_inside_fraction",
                 "blue_min_closed_overlap_fraction",
                 "orange_min_closed_overlap_fraction",
                 "half_clamped_min_side_fraction", "half_clamp_template_min_rear_fraction", "safe_zone_border_min_fraction", "start_zone_min_fraction"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
            raise ValueError(f"near {name} must be in (0,1), got {value!r}")
    if config.half_clamped_min_side_fraction >= .5:
        raise ValueError(f"near half_clamped_min_side_fraction must be less than 0.5, got {config.half_clamped_min_side_fraction}")
    for name in ("half_clamped_inner_offset_px", "half_clamp_endpoint_tolerance_px"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f"near {name} must be nonnegative, got {value!r}")
    for name in ("green_single_area_px", "black_single_area_px", "black_recovery_min_closed_area_px",
                 "split_edge_threshold", "tip_min_edge_strength", "gripper_boundary_margin_px",
                 "black_max_aspect_ratio", "cube_contact_min_aspect_ratio",
                 "cube_max_aspect_ratio", "orange_max_aspect_ratio"):
        value = getattr(config, name)
        if name == "black_recovery_min_closed_area_px" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"near {name} must be positive, got {value!r}")
    for name in ("black_strong_max_value", "black_reflection_max_saturation", "shadow_min_value"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
            raise ValueError(f"near {name} must be uint8, got {value!r}")
    return config


def load_near_camera_empty_reference(path: str | Path | None) -> CameraFrame | None:
    """Load a reviewed raw JPEG, retaining its sequence and capture time in ns."""
    if path is None:
        return None
    import cv2

    path = Path(path)
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"cannot decode near empty reference {path}")
    sequence, captured_ns = map(int, path.stem.split("_"))
    return CameraFrame(sequence, captured_ns, image)


def _validate_normalized_points(name: str, points: tuple, *, minimum: int) -> None:
    array = np.asarray(points)
    if (array.ndim != 2 or array.shape[1] != 2 or len(array) < minimum
            or not np.isfinite(array).all() or not ((array >= 0) & (array <= 1)).all()):
        raise ValueError(f"near {name} requires at least {minimum} normalized points, got {points!r}")
