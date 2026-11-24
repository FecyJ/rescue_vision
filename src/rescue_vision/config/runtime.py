"""运行配置及几何对象装配。"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from rescue_vision.config.near_camera_detection import NearDetectionConfig
from rescue_vision.config.near_field_grasp import NearFieldGraspConfig
from rescue_vision.config.gate_clearance import GateClearanceConfig
from rescue_vision.config.d3_delivery import D3DeliveryConfig
from rescue_vision.config.opponent_remote import OpponentRemoteConfig
from rescue_vision.data.match_capture import MatchCaptureConfig

from rescue_vision.communication.remote import RemoteAccessMode, RemoteRole
from rescue_vision.communication.remote_messages import RemoteTopic
from rescue_vision.perception.backend import InferenceBackend
from rescue_vision.camera.calibration_binding import configured_jetson_binding
from rescue_vision.geometry.camera_model import CameraCalibration, CameraModel
from rescue_vision.geometry.ground_projector import GroundProjector
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.localization import (
    CenterCrossLocalizerConfig,
    FieldPose2D,
    FusionConfig,
    ImuFrameCalibration,
    OdometryCalibration,
    SafeZoneCornerLocalizerConfig,
    StaticLandmarkTrackingConfig,
)
from rescue_vision.mission import MissionConfig
from rescue_vision.motion.relative_action import RelativeActionProfile
from rescue_vision.motion.gyro_calibration import GyroZCalibration
from rescue_vision.motion.collision import CollisionRecoveryConfig
from rescue_vision.perception.types import (
    COLOR_TARGET_CLASSES,
    HsvColorClassifierConfig,
    HsvRange,
    TargetClass,
)
from rescue_vision.perception.detector import (
    CenterCrossRefinementConfig,
    SafeZoneColorConfig,
)
from rescue_vision.perception.target_ground_geometry import (
    BoxTargetGeometry,
    RegularTetrahedronTargetGeometry,
    TargetGeometry,
    TargetGeometryShape,
    TargetGroundGeometryConfig,
)
from rescue_vision.tracking import TrackingConfig
from rescue_vision.world import (
    CenterCrossRay,
    CenterCrossTerminal,
    CenterLineTerminalKind,
    PhysicalRegionKind,
    PhysicalStaticRegion,
    RegionKind,
    StaticCenterCross,
    StaticFieldMap,
    StaticSafeZoneLandmarks,
    StaticRegion,
    TeamColor,
    WorldModel,
    WorldModelConfig,
    default_static_field_map,
)

if TYPE_CHECKING:
    from rescue_vision.communication import (
        RemoteConnectionOptions,
        RemoteMessageConnection,
        RemoteTcpServer,
        UartFrameChannel,
    )
    from rescue_vision.motion import (
        GripperCalibration,
        MotionController,
        RemoteGripperExecutor,
        RemoteMotionExecutor,
    )
    from rescue_vision.localization import CenterCrossLocalizer, OdometryImuFusion
    from rescue_vision.perception import TargetPoseDetector


def _mapping(value: object, location: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(
        isinstance(key, str) for key in value
    ):
        raise ValueError(f"{location} must be a mapping with string keys.")
    return value


def _reject_unknown(
    data: dict[str, Any],
    allowed: set[str],
    location: str,
) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in {location}: {unknown}.")


def _required(data: dict[str, Any], key: str, location: str) -> Any:
    if key not in data:
        raise ValueError(f"Missing required key {location}.{key}.")
    return data[key]


def _positive_int(value: object, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{location} must be a positive integer, got {value!r}.")
    return value


def _nonnegative_int(value: object, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"{location} must be a non-negative integer, got {value!r}."
        )
    return value


def _signed_angular_velocity(value: object, location: str) -> float:
    """带符号角速度：左转为正，右转为负，符号即方向。"""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{location} must be a number, got {value!r}.")
    converted = float(value)
    if not math.isfinite(converted) or abs(converted) < 0.001:
        raise ValueError(
            f"{location} must be a finite angular velocity with |value| >= "
            f"0.001 rad/s (positive means left turn), got {value!r}."
        )
    return converted


def _finite_float(value: object, location: str, *, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{location} must be a number, got {value!r}.")
    converted = float(value)
    if not (converted >= minimum and converted < float("inf")):
        raise ValueError(
            f"{location} must be finite and >= {minimum}, got {value!r}."
        )
    return converted


def _optional_servo_angle(value: object, location: str) -> float | None:
    if value is None:
        return None
    angle = _finite_float(value, location, minimum=0.0)
    if angle > 180.0:
        raise ValueError(f"{location} must be <= 180, got {value!r}.")
    return angle


def _path_or_none(value: object, base_dir: Path, location: str) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} must be a non-empty path string or null.")
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base_dir / path).resolve()


def _string(value: object, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} must be a non-empty string.")
    return value.strip()


def _threshold(value: object, location: str) -> float:
    return _finite_float(value, location, minimum=0.0)


def _hsv_triplet(value: object, location: str) -> tuple[int, int, int]:
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(
            isinstance(component, bool)
            or not isinstance(component, int)
            for component in value
        )
    ):
        raise ValueError(f"{location} must be an integer [H, S, V] list.")
    return (value[0], value[1], value[2])


def _float_vector3(value: object, location: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{location} must be a list of three finite numbers.")
    return tuple(
        _finite_float(item, f"{location}[{index}]", minimum=-float("inf"))
        for index, item in enumerate(value)
    )  # type: ignore[return-value]


def _float_matrix3(
    value: object, location: str
) -> tuple[tuple[float, float, float], ...]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{location} must be a 3x3 list of finite numbers.")
    rows = tuple(
        _float_vector3(row, f"{location}[{index}]")
        for index, row in enumerate(value)
    )
    return rows


def _hsv_ranges(value: object, location: str) -> tuple[HsvRange, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{location} must be a non-empty list.")
    ranges: list[HsvRange] = []
    for index, item in enumerate(value):
        item_location = f"{location}[{index}]"
        item_raw = _mapping(item, item_location)
        _reject_unknown(item_raw, {"lower", "upper"}, item_location)
        ranges.append(
            HsvRange(
                lower=_hsv_triplet(
                    _required(item_raw, "lower", item_location),
                    f"{item_location}.lower",
                ),
                upper=_hsv_triplet(
                    _required(item_raw, "upper", item_location),
                    f"{item_location}.upper",
                ),
            )
        )
    return tuple(ranges)


def _target_geometry(value: object, location: str) -> TargetGeometry:
    raw = _mapping(value, location)
    shape_value = _string(
        _required(raw, "shape", location),
        f"{location}.shape",
    )
    try:
        shape = TargetGeometryShape(shape_value)
    except ValueError as exc:
        raise ValueError(
            f"{location}.shape must be 'box' or "
            "'regular_tetrahedron'."
        ) from exc
    if shape is TargetGeometryShape.BOX:
        _reject_unknown(
            raw,
            {"shape", "length_mm", "width_mm", "height_mm"},
            location,
        )
        return BoxTargetGeometry(
            length_mm=_finite_float(
                _required(raw, "length_mm", location),
                f"{location}.length_mm",
                minimum=0.001,
            ),
            width_mm=_finite_float(
                _required(raw, "width_mm", location),
                f"{location}.width_mm",
                minimum=0.001,
            ),
            height_mm=_finite_float(
                _required(raw, "height_mm", location),
                f"{location}.height_mm",
                minimum=0.001,
            ),
        )
    _reject_unknown(raw, {"shape", "edge_mm"}, location)
    return RegularTetrahedronTargetGeometry(
        edge_mm=_finite_float(
            _required(raw, "edge_mm", location),
            f"{location}.edge_mm",
            minimum=0.001,
        )
    )


def _merge_defaults(
    defaults: dict[str, Any],
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """递归合并配置默认值；未知键保留给相邻严格校验报告。"""

    merged: dict[str, Any] = {}
    for key, default_value in defaults.items():
        if key not in overrides:
            merged[key] = default_value
            continue
        override_value = overrides[key]
        if isinstance(default_value, dict) and isinstance(override_value, dict):
            merged[key] = _merge_defaults(default_value, override_value)
        else:
            merged[key] = override_value
    for key in overrides.keys() - defaults.keys():
        merged[key] = overrides[key]
    return merged


def _perception_defaults() -> dict[str, Any]:
    """返回与示例配置一致且默认关闭目标地面几何的感知参数。"""

    return {
        "detection_threshold": 0.25,
        "k0_threshold": 0.50,
        "main_gripper_exclusion_polygon_normalized": [],
        "center_cross_refinement": {
            "enabled": True,
            "canny_low": 50,
            "canny_high": 150,
            "hough_threshold": 16,
            "min_line_length_px": 18.0,
            "max_line_gap_px": 12.0,
            "max_intersection_distance_px": 18.0,
            "min_axis_angle_deg": 65.0,
        },
        "safe_zone_color": {
            "enabled": False,
            "red_hsv_ranges": [],
            "blue_hsv_ranges": [],
            "min_fraction": 0.05,
            "min_margin": 0.03,
            "fence_purple_hsv_ranges": [
                {"lower": [120, 80, 35], "upper": [145, 255, 255]},
            ],
            "fence_purple_min_fraction": 0.05,
            "fence_near_side_width_fraction": 0.70,
            "fence_near_side_height_fraction": 0.30,
        },
        # Main camera, fixed 1/500 s; see docs/远场相机HSV标定.md.
        "color_classifier": {
            "ranges": {
                "green_supply": [
                    {"lower": [45, 90, 71], "upper": [78, 255, 255]},
                ],
                "black_core": [
                    {"lower": [0, 0, 0], "upper": [179, 255, 70]},
                ],
                "orange_injured": [
                    {"lower": [0, 120, 80], "upper": [20, 255, 255]},
                    {"lower": [170, 120, 80], "upper": [179, 255, 255]},
                ],
                "blue_danger": [
                    {"lower": [90, 100, 71], "upper": [110, 255, 255]},
                ],
            },
            "min_color_fraction": 0.15,
            "morphology_kernel_size": 3,
            "open_iterations": 1,
            "close_iterations": 1,
            "min_component_area_fraction": 0.002,
        },
        "target_ground_geometry": {
            "enabled": False,
            "objects": {
                "green_supply": {
                    "shape": "box",
                    "length_mm": 40.0,
                    "width_mm": 40.0,
                    "height_mm": 40.0,
                },
                "black_core": {
                    "shape": "regular_tetrahedron",
                    "edge_mm": 40.0,
                },
                "orange_injured": {
                    "shape": "box",
                    "length_mm": 80.0,
                    "width_mm": 40.0,
                    "height_mm": 40.0,
                },
                "blue_danger": {
                    "shape": "box",
                    "length_mm": 40.0,
                    "width_mm": 40.0,
                    "height_mm": 40.0,
                },
            },
            "fitting": {
                "coarse_center_step_mm": 5.0,
                "coarse_yaw_step_deg": 10.0,
                "refine_center_step_mm": 1.0,
                "refine_center_radius_mm": 6.0,
                "refine_top_candidates": 3,
                "refine_yaw_step_deg": 2.0,
                "refine_yaw_radius_deg": 10.0,
                "search_radius_margin_mm": 8.0,
                "silhouette_weight": 0.65,
                "contour_weight": 0.25,
                "contact_weight": 0.10,
                "contour_distance_scale_px": 4.0,
                "contact_distance_scale_px": 6.0,
                "max_contact_residual_px": 12.0,
                "ambiguity_score_delta": 0.03,
                "max_center_uncertainty_mm": 12.0,
                "min_fit_score": 0.60,
                "min_silhouette_iou": 0.45,
            },
        },
    }


def _localization_defaults() -> dict[str, Any]:
    return {
        "enabled": False,
        "ray_min_forward_distance_mm": 500.0,
        "ray_max_forward_distance_mm": 1800.0,
        "ray_max_lateral_distance_mm": 120.0,
        "ray_angle_tolerance_deg": 10.0,
        "min_anchor_confidence": 0.25,
        "max_prior_heading_innovation_deg": 20.0,
        "position_uncertainty_floor_mm": 20.0,
        "heading_uncertainty_floor_deg": 3.0,
        "static_landmarks": {
            "max_track_age_ms": 250.0,
            "max_prior_position_uncertainty_mm": 300.0,
            "max_prior_heading_uncertainty_deg": 15.0,
            "cross_base_radius_mm": 180.0,
            "safe_zone_base_margin_mm": 120.0,
            "confirmation_hits": 2,
            "max_confirmation_age_ms": 150.0,
            "confirmation_ground_tolerance_mm": 120.0,
            "confirmation_axis_tolerance_deg": 20.0,
        },
        "safe_zone_corners": {
            "max_observation_age_ms": 250.0,
            "min_baseline_mm": 150.0,
            "max_k0_corner_distance_error_mm": 80.0,
            "max_fit_residual_mm": 80.0,
            "position_uncertainty_floor_mm": 30.0,
            "heading_uncertainty_floor_deg": 3.0,
        },
        "fusion": {
            "enabled": False,
            "initial_pose": {
                "x_mm": 0.0,
                "y_mm": 0.0,
                "heading_deg": 0.0,
                "position_uncertainty_mm": 100.0,
                "heading_uncertainty_deg": 10.0,
                "confidence": 0.5,
            },
            "imu_calibration": {
                "reference_temperature_c": 25.0,
                "gyro_bias_rad_s": [0.0, 0.0, 0.0],
                "gyro_bias_temperature_coefficient_rad_s_per_c": [0.0, 0.0, 0.0],
                "gyro_cross_axis_scale": [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "accel_bias_mm_s2": [0.0, 0.0, 0.0],
                "accel_bias_temperature_coefficient_mm_s2_per_c": [
                    0.0,
                    0.0,
                    0.0,
                ],
                "accel_cross_axis_scale": [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "sensor_to_robot_rotation": [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
            },
            "encoder_distance_noise_fraction": 0.02,
            "encoder_heading_noise_std_deg": 1.0,
            "gyro_noise_std_rad_s": 0.03,
            "gyro_bias_random_walk_std_rad_s_per_sqrt_s": 0.001,
            "stationary_gyro_noise_std_rad_s": 0.01,
            "stationary_encoder_delta_count": 0,
            "allow_wheel_only": True,
            "wheel_only_covariance_scale": 4.0,
            "dropped_sample_covariance_scale": 3.0,
            "max_interpolated_overrun_samples": 1,
            "max_sample_interval_ms": 50.0,
            "max_telemetry_age_ms": 100.0,
            "max_encoder_speed_mm_s": 1000.0,
            "max_visual_alignment_error_ms": 30.0,
            "visual_innovation_gate": 16.27,
            "history_duration_ms": 1000.0,
            "max_tilt_deg": 20.0,
            "impact_accel_threshold_mm_s2": 4000.0,
        },
    }


@dataclass(frozen=True, slots=True)
class CameraConfig:
    backend: str
    image_size: tuple[int, int]
    fps: int
    lens_position: float | None
    csi_port: int | None = 0
    exposure_time_us: int | None = None
    sensor_id: int | None = None
    sensor_mode: int | None = None
    focus_device: Path | None = None
    focus_position: int | None = None
    rotation_deg: int = 0
    exposure_compensation_ev: float = 0.0
    argus_metadata_plugin: Path | None = None
    analogue_gain_range: tuple[float, float] | None = None
    isp_digital_gain_range: tuple[float, float] | None = None
    nv12_colorimetry: str | None = None


def _parse_gain_range(raw: object, location: str) -> tuple[float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError(f"{location} must be [minimum, maximum], got {raw!r}")
    low = _finite_float(raw[0], f"{location}[0]", minimum=1.0)
    high = _finite_float(raw[1], f"{location}[1]", minimum=low)
    return low, high


def _parse_camera_config(raw: object, location: str, base_dir: Path) -> CameraConfig:
    data = _mapping(raw, location)
    argus_fields = {"argus_metadata_plugin", "analogue_gain_range", "isp_digital_gain_range", "nv12_colorimetry"}
    _reject_unknown(data, {
        "backend", "image_size", "fps", "lens_position", "csi_port", "exposure_time_us",
        "sensor_id", "sensor_mode", "focus_device", "focus_position", "rotation_deg",
        "exposure_compensation_ev",
    } | argus_fields, location)
    backend = _required(data, "backend", location)
    if backend not in {"rpicam_vid", "picamera2", "jetson"}:
        raise ValueError(f"{location}.backend must be rpicam_vid, picamera2 or jetson, got {backend!r}.")
    image_size_raw = _required(data, "image_size", location)
    if not isinstance(image_size_raw, list) or len(image_size_raw) != 2:
        raise ValueError(f"{location}.image_size must be [width, height], got {image_size_raw!r}.")
    image_size = (
        _positive_int(image_size_raw[0], f"{location}.image_size[0]"),
        _positive_int(image_size_raw[1], f"{location}.image_size[1]"),
    )
    lens = _required(data, "lens_position", location)
    exposure = data.get("exposure_time_us")
    sensor_id = sensor_mode = None
    focus_device = focus_position = None
    rotation_deg = 0
    exposure_compensation_ev = 0.0
    argus_metadata_plugin = analogue_gain_range = isp_digital_gain_range = None
    nv12_colorimetry = None
    if backend == "jetson":
        if "csi_port" in data or lens is not None:
            raise ValueError(f"{location}: Jetson requires lens_position: null and no Pi csi_port")
        sensor_id = _nonnegative_int(_required(data, "sensor_id", location), f"{location}.sensor_id")
        if data.get("sensor_mode") is not None:
            sensor_mode = _nonnegative_int(data["sensor_mode"], f"{location}.sensor_mode")
        rotation_deg = _nonnegative_int(data.get("rotation_deg", 0), f"{location}.rotation_deg")
        if rotation_deg not in (0, 180):
            raise ValueError(f"{location}.rotation_deg must be 0 or 180, got {rotation_deg}")
        exposure_compensation_ev = _finite_float(
            data.get("exposure_compensation_ev", 0.0), f"{location}.exposure_compensation_ev", minimum=-2.0,
        )
        if exposure_compensation_ev > 2.0:
            raise ValueError(f"{location}.exposure_compensation_ev must be <= 2 EV, got {exposure_compensation_ev}")
        argus_metadata_plugin = _path_or_none(data.get("argus_metadata_plugin"), base_dir, f"{location}.argus_metadata_plugin")
        analogue_gain_range = _parse_gain_range(data.get("analogue_gain_range"), f"{location}.analogue_gain_range")
        isp_digital_gain_range = _parse_gain_range(data.get("isp_digital_gain_range"), f"{location}.isp_digital_gain_range")
        nv12_colorimetry = data.get("nv12_colorimetry")
        if nv12_colorimetry not in (None, "bt601", "bt709"):
            raise ValueError(f"{location}.nv12_colorimetry must be bt601, bt709 or null, got {nv12_colorimetry!r}")
        focus_path = data.get("focus_device")
        focus_position = data.get("focus_position")
        if (focus_path is None) != (focus_position is None):
            raise ValueError(f"{location}: focus_device and focus_position must be supplied together")
        if focus_path is not None:
            focus_device = Path(_string(focus_path, f"{location}.focus_device"))
            if not focus_device.is_absolute() or ".." in focus_device.parts:
                raise ValueError(f"{location}.focus_device must be an absolute device path")
            focus_position = _nonnegative_int(focus_position, f"{location}.focus_position")
            if focus_position > 1023:
                raise ValueError(f"{location}.focus_position must be 0..1023")
        port = None
    else:
        if argus_fields.intersection(data):
            raise ValueError(f"{location}: Argus metadata, gain ranges and NV12 colorimetry only apply to Jetson")
        if "focus_device" in data or "focus_position" in data:
            raise ValueError(f"{location}: focus_device/focus_position only apply to Jetson")
        if "sensor_id" in data or "sensor_mode" in data:
            raise ValueError(f"{location}: sensor_id/sensor_mode only apply to Jetson")
        if "rotation_deg" in data:
            raise ValueError(f"{location}.rotation_deg only applies to Jetson")
        if "exposure_compensation_ev" in data:
            raise ValueError(f"{location}.exposure_compensation_ev only applies to Jetson")
        port = _nonnegative_int(data.get("csi_port", 0), f"{location}.csi_port")
        if port not in (0, 1):
            raise ValueError(f"{location}.csi_port must be 0 or 1, got {port}.")
    return CameraConfig(backend, image_size,
        _positive_int(_required(data, "fps", location), f"{location}.fps"),
        None if lens is None else _finite_float(lens, f"{location}.lens_position", minimum=0.0),
        port, None if exposure is None else _positive_int(exposure, f"{location}.exposure_time_us"),
        sensor_id, sensor_mode, focus_device, focus_position, rotation_deg, exposure_compensation_ev,
        argus_metadata_plugin, analogue_gain_range, isp_digital_gain_range, nv12_colorimetry)


@dataclass(frozen=True, slots=True)
class GeometryConfig:
    intrinsics_enabled: bool
    intrinsics_path: Path | None
    ground_mapping_enabled: bool
    ground_mapping_path: Path | None


@dataclass(frozen=True, slots=True)
class RecordingConfig:
    queue_capacity: int
    image_format: str


@dataclass(frozen=True, slots=True)
class ProcessingConfig:
    max_observation_age_ms: float


@dataclass(frozen=True, slots=True)
class UartConfig:
    enabled: bool
    device: str | None
    read_timeout_ms: float
    write_timeout_ms: float
    receive_queue_capacity: int

    def build_channel(self) -> UartFrameChannel | None:
        """按配置创建协议无关 UART COBS 帧通道；禁用时返回 ``None``。"""

        if not self.enabled:
            return None
        assert self.device is not None
        from rescue_vision.communication import UartFrameChannel
        from rescue_vision.motion.protocol import (
            MAX_DECODED_FRAME_BYTES,
            STM32_UART_BAUDRATE,
        )

        return UartFrameChannel(
            device=self.device,
            baudrate=STM32_UART_BAUDRATE,
            read_timeout_s=self.read_timeout_ms / 1000.0,
            write_timeout_s=self.write_timeout_ms / 1000.0,
            receive_queue_capacity=self.receive_queue_capacity,
            max_frame_bytes=MAX_DECODED_FRAME_BYTES,
        )


@dataclass(frozen=True, slots=True)
class RemoteConfig:
    enabled: bool
    role: RemoteRole
    host: str
    port: int
    access_mode: RemoteAccessMode
    connect_timeout_ms: float
    io_timeout_ms: float
    control_queue_capacity: int
    observation_queue_capacity: int
    max_header_bytes: int
    max_payload_bytes: int
    jpeg_quality: int
    observer_image_interval_s: float

    def _connection_options(self) -> RemoteConnectionOptions:
        from rescue_vision.communication import RemoteConnectionOptions

        return RemoteConnectionOptions(
            io_timeout_s=self.io_timeout_ms / 1000.0,
            control_queue_capacity=self.control_queue_capacity,
            observation_queue_capacity=self.observation_queue_capacity,
            max_header_bytes=self.max_header_bytes,
            max_payload_bytes=self.max_payload_bytes,
            non_actuating_control_topics=(RemoteTopic.VIDEO_MODE.value,),
        )

    def build_server(self) -> RemoteTcpServer | None:
        """创建但不打开树莓派 TCP 监听端点；禁用时返回 ``None``。"""

        if not self.enabled:
            return None
        if self.role is not RemoteRole.SERVER:
            raise RuntimeError(
                "remote.role must be 'server' to build a server endpoint."
            )
        from rescue_vision.communication import RemoteTcpServer

        return RemoteTcpServer(
            host=self.host,
            port=self.port,
            access_mode=self.access_mode,
            connection_options=self._connection_options(),
        )

    def connect_client(self) -> RemoteMessageConnection | None:
        """仓库参考客户端主动建立 TCP 连接；禁用时返回 ``None``。"""

        if not self.enabled:
            return None
        if self.role is not RemoteRole.CLIENT:
            raise RuntimeError(
                "remote.role must be 'client' to connect a client endpoint."
            )
        from rescue_vision.communication import connect_remote_client

        return connect_remote_client(
            host=self.host,
            port=self.port,
            connect_timeout_s=self.connect_timeout_ms / 1000.0,
            access_mode=self.access_mode,
            connection_options=self._connection_options(),
        )


@dataclass(frozen=True, slots=True)
class GripperRuntimeConfig:
    enabled: bool
    open_left_angle_deg: float | None
    open_right_angle_deg: float | None
    closed_left_angle_deg: float | None
    closed_right_angle_deg: float | None
    transport_left_angle_deg: float | None
    transport_right_angle_deg: float | None
    full_travel_time_s: float | None
    angle_sum_deg: float | None
    max_inward_angle_deg: float = 5.0
    parallel_left_angle_deg: float | None = None
    parallel_right_angle_deg: float | None = None

    def build_calibration(self) -> GripperCalibration | None:
        """创建连续夹爪控制标定；禁用时返回 ``None``。"""

        if not self.enabled:
            return None
        assert self.open_left_angle_deg is not None
        assert self.open_right_angle_deg is not None
        assert self.closed_left_angle_deg is not None
        assert self.closed_right_angle_deg is not None
        assert self.transport_left_angle_deg is not None
        assert self.transport_right_angle_deg is not None
        assert self.full_travel_time_s is not None
        assert self.angle_sum_deg is not None
        from rescue_vision.motion import GripperCalibration

        return GripperCalibration(
            open_left_angle_deg=self.open_left_angle_deg,
            open_right_angle_deg=self.open_right_angle_deg,
            closed_left_angle_deg=self.closed_left_angle_deg,
            closed_right_angle_deg=self.closed_right_angle_deg,
            full_travel_time_s=self.full_travel_time_s,
            angle_sum_deg=self.angle_sum_deg,
            max_inward_angle_deg=self.max_inward_angle_deg,
            transport_left_angle_deg=self.transport_left_angle_deg,
            transport_right_angle_deg=self.transport_right_angle_deg,
            parallel_left_angle_deg=self.parallel_left_angle_deg,
            parallel_right_angle_deg=self.parallel_right_angle_deg,
        )


@dataclass(frozen=True, slots=True)
class OdometryRuntimeConfig:
    enabled: bool
    encoder_counts_per_revolution: int | None
    left_wheel_radius_mm: float | None
    right_wheel_radius_mm: float | None
    gyro_z_sign: int
    # 定距里程计允许的连续 SAMPLE_OVERRUN 帧数；None 表示不因此中止，仅保留计数。
    max_consecutive_overrun_samples: int | None = 1
    gyro_calibration: GyroZCalibration = GyroZCalibration()

    def build_calibration(self) -> OdometryCalibration | None:
        if not self.enabled:
            return None
        assert self.encoder_counts_per_revolution is not None
        assert self.left_wheel_radius_mm is not None
        assert self.right_wheel_radius_mm is not None
        return OdometryCalibration(
            self.encoder_counts_per_revolution,
            self.left_wheel_radius_mm,
            self.right_wheel_radius_mm,
            self.gyro_z_sign,
        )


@dataclass(frozen=True, slots=True)
class ClusterBreakupRuntimeConfig:
    """固定出发姿态下的中心目标团解团测试参数。"""

    enabled: bool
    departure_distance_m: float
    departure_speed_m_s: float
    search_angular_velocity_rad_s: float
    search_timeout_s: float
    cluster_min_detections: int
    cluster_group_gap_ratio: float
    center_tolerance_ratio: float
    center_confirm_frames: int
    center_kp_rad_s: float
    center_max_angular_velocity_rad_s: float
    approach_speed_m_s: float
    gripper_open_distance_mm: float
    breakup_speed_m_s: float
    breakup_distance_m: float
    gripper_open_retreat_distance_m: float
    retreat_speed_m_s: float
    retreat_distance_m: float
    scan_green_angular_velocity_rad_s: float
    green_confirm_frames: int
    target_loss_timeout_ms: float
    motion_phase_timeout_s: float
    post_breakup_retreat_enabled: bool = True
    # CENTER_CLUSTER 的横向误差 EMA 系数；较小值抑制单帧检测抖动。
    center_error_filter_alpha: float = 0.35
    # 反向转向相对居中门限的附加滞回区，单位为图像半幅比例。
    center_reverse_deadband_ratio: float = 0.03
    # 反向转向必须连续满足的观测帧数。
    center_reverse_confirm_frames: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a boolean.")
        if not isinstance(self.post_breakup_retreat_enabled, bool):
            raise ValueError("post_breakup_retreat_enabled must be a boolean.")
        for name in (
            "departure_distance_m",
            "departure_speed_m_s",
            "search_timeout_s",
            "center_tolerance_ratio",
            "center_kp_rad_s",
            "center_max_angular_velocity_rad_s",
            "approach_speed_m_s",
            "gripper_open_distance_mm",
            "breakup_speed_m_s",
            "breakup_distance_m",
            "gripper_open_retreat_distance_m",
            "retreat_speed_m_s",
            "retreat_distance_m",
            "target_loss_timeout_ms",
            "motion_phase_timeout_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in (
            "search_angular_velocity_rad_s",
            "scan_green_angular_velocity_rad_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or abs(value) < 0.001:
                raise ValueError(
                    f"{name} must be a finite angular velocity with "
                    f"|value| >= 0.001 rad/s (positive means left turn), "
                    f"got {value!r}."
                )
        gap_ratio = float(self.cluster_group_gap_ratio)
        if not math.isfinite(gap_ratio) or not 0.0 <= gap_ratio <= 1.0:
            raise ValueError(
                "cluster_group_gap_ratio must be finite and within [0, 1], "
                f"got {self.cluster_group_gap_ratio!r}."
            )
        if self.center_tolerance_ratio > 1.0:
            raise ValueError("center_tolerance_ratio must be <= 1.0.")
        alpha = float(self.center_error_filter_alpha)
        if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
            raise ValueError(
                "center_error_filter_alpha must be finite and in (0, 1]."
            )
        reverse_deadband = float(self.center_reverse_deadband_ratio)
        if not math.isfinite(reverse_deadband) or reverse_deadband < 0.0:
            raise ValueError(
                "center_reverse_deadband_ratio must be finite and non-negative."
            )
        if self.center_tolerance_ratio + reverse_deadband > 1.0:
            raise ValueError(
                "center_tolerance_ratio + center_reverse_deadband_ratio must be <= 1.0."
            )
        for name in (
            "cluster_min_detections",
            "center_confirm_frames",
            "green_confirm_frames",
            "center_reverse_confirm_frames",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")




@dataclass(frozen=True, slots=True)
class NBOpeningTurn:
    """无解团开场的相对原地转向动作。"""

    angle_rad: float
    angular_velocity_rad_s: float
    pivot_wheel: str | None = None
    exit_speed_m_s: float = 0.0

    def __post_init__(self) -> None:
        angle = _finite_float(
            self.angle_rad,
            "nb_opening_actions[].angle_rad",
            minimum=-float("inf"),
        )
        if abs(angle) < 0.001:
            raise ValueError(
                "nb_opening_actions[].angle_rad must have absolute value >= 0.001."
            )
        speed = _finite_float(
            self.angular_velocity_rad_s,
            "nb_opening_actions[].angular_velocity_rad_s",
            minimum=0.001,
        )
        object.__setattr__(self, "angle_rad", angle)
        object.__setattr__(self, "angular_velocity_rad_s", speed)
        if self.pivot_wheel not in (None, "left"):
            raise ValueError(f"pivot_wheel must be None or 'left', got {self.pivot_wheel!r}.")
        exit_speed = _finite_float(self.exit_speed_m_s, "exit_speed_m_s", minimum=0.0)
        if self.pivot_wheel == "left" and angle <= 0.0:
            raise ValueError("Left-wheel forward pivot requires angle_rad > 0.")
        if exit_speed > 0.0 and self.pivot_wheel is None:
            raise ValueError("exit_speed_m_s requires pivot_wheel='left'.")
        object.__setattr__(self, "exit_speed_m_s", exit_speed)


@dataclass(frozen=True, slots=True)
class NBOpeningWheelTurn:
    """左轮变速、右轮恒速的 IMU/里程计闭环开场动作。"""

    angle_rad: float
    right_wheel_speed_m_s: float
    left_wheel_hold_speed_m_s: float
    left_wheel_final_speed_m_s: float
    left_transition_acceleration_m_s2: float
    post_turn_distance_m: float

    def __post_init__(self) -> None:
        angle = _finite_float(self.angle_rad, "nb_opening_actions[].angle_rad", minimum=0.001)
        right = _finite_float(
            self.right_wheel_speed_m_s,
            "nb_opening_actions[].right_wheel_speed_m_s",
            minimum=0.001,
        )
        hold = _finite_float(
            self.left_wheel_hold_speed_m_s,
            "nb_opening_actions[].left_wheel_hold_speed_m_s",
            minimum=0.001,
        )
        final = _finite_float(
            self.left_wheel_final_speed_m_s,
            "nb_opening_actions[].left_wheel_final_speed_m_s",
            minimum=0.001,
        )
        acceleration = _finite_float(
            self.left_transition_acceleration_m_s2,
            "nb_opening_actions[].left_transition_acceleration_m_s2",
            minimum=0.001,
        )
        distance = _finite_float(
            self.post_turn_distance_m,
            "nb_opening_actions[].post_turn_distance_m",
            minimum=0.001,
        )
        if not hold < right <= final:
            raise ValueError("Wheel turn requires left_hold < right_speed <= left_final.")
        for name, value in (
            ("angle_rad", angle), ("right_wheel_speed_m_s", right),
            ("left_wheel_hold_speed_m_s", hold), ("left_wheel_final_speed_m_s", final),
            ("left_transition_acceleration_m_s2", acceleration),
            ("post_turn_distance_m", distance),
        ):
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class NBOpeningStraight:
    """无解团开场的相对直行动作；负距离表示倒车。"""

    distance_m: float
    speed_m_s: float
    settle_time_s: float | None = None

    def __post_init__(self) -> None:
        distance = _finite_float(
            self.distance_m,
            "nb_opening_actions[].distance_m",
            minimum=-float("inf"),
        )
        if abs(distance) < 0.001:
            raise ValueError(
                "nb_opening_actions[].distance_m must have absolute value >= 0.001."
            )
        speed = _finite_float(
            self.speed_m_s,
            "nb_opening_actions[].speed_m_s",
            minimum=0.001,
        )
        object.__setattr__(self, "distance_m", distance)
        object.__setattr__(self, "speed_m_s", speed)
        if self.settle_time_s is not None:
            object.__setattr__(self, "settle_time_s", _finite_float(
                self.settle_time_s, "settle_time_s", minimum=0.0,
            ))


NBOpeningAction = NBOpeningTurn | NBOpeningWheelTurn | NBOpeningStraight


@dataclass(frozen=True, slots=True)
class MatchOpeningTurn:
    """正式 ``match`` 开场的独立相对转向动作。"""

    angle_rad: float
    angular_velocity_rad_s: float
    settle_time_s: float | None = None

    def __post_init__(self) -> None:
        angle = _finite_float(
            self.angle_rad,
            "opening_actions[].angle_rad",
            minimum=-float("inf"),
        )
        if abs(angle) < 0.001:
            raise ValueError(
                "opening_actions[].angle_rad must have absolute value >= 0.001."
            )
        speed = _finite_float(
            self.angular_velocity_rad_s,
            "opening_actions[].angular_velocity_rad_s",
            minimum=0.001,
        )
        object.__setattr__(self, "angle_rad", angle)
        object.__setattr__(self, "angular_velocity_rad_s", speed)
        if self.settle_time_s is not None:
            object.__setattr__(
                self,
                "settle_time_s",
                _finite_float(
                    self.settle_time_s,
                    "opening_actions[].settle_time_s",
                    minimum=0.0,
                ),
            )


@dataclass(frozen=True, slots=True)
class MatchOpeningStraight:
    """正式 ``match`` 开场的独立相对直行动作；负距离表示倒车。"""

    distance_m: float
    speed_m_s: float
    settle_time_s: float | None = None

    def __post_init__(self) -> None:
        distance = _finite_float(
            self.distance_m,
            "opening_actions[].distance_m",
            minimum=-float("inf"),
        )
        if abs(distance) < 0.001:
            raise ValueError(
                "opening_actions[].distance_m must have absolute value >= 0.001."
            )
        speed = _finite_float(
            self.speed_m_s,
            "opening_actions[].speed_m_s",
            minimum=0.001,
        )
        object.__setattr__(self, "distance_m", distance)
        object.__setattr__(self, "speed_m_s", speed)
        if self.settle_time_s is not None:
            object.__setattr__(
                self,
                "settle_time_s",
                _finite_float(
                    self.settle_time_s,
                    "opening_actions[].settle_time_s",
                    minimum=0.0,
                ),
            )


MatchOpeningAction = MatchOpeningTurn | MatchOpeningStraight


_DEFAULT_NB_OPENING_ACTIONS: tuple[NBOpeningAction, ...] = (
    # Starting from (1350, 1350) with heading -90 degrees, these values
    # reproduce the previous (100, 800) -> (100, -900) -> (100, 0) route.
    NBOpeningTurn(-1.1562894522101108, 0.5),
    NBOpeningStraight(1.3656500283747664, 0.5),
    NBOpeningTurn(1.1562894522101108, 0.5),
    NBOpeningStraight(1.7, 0.5),
    NBOpeningStraight(-0.9, 0.5),
)


@dataclass(frozen=True, slots=True)
class MatchStartPoseConfig:
    """一个正式出发区在场地坐标系中的完整初始融合位姿。"""

    area: int
    pose: FieldPose2D
    position_uncertainty_mm: float
    heading_uncertainty_rad: float
    confidence: float

    def __post_init__(self) -> None:
        if type(self.area) is not int or self.area not in {1, 2, 3, 4}:
            raise ValueError(f"area must be one of 1, 2, 3 or 4, got {self.area!r}.")
        if not isinstance(self.pose, FieldPose2D):
            raise ValueError("pose must be a FieldPose2D.")
        _finite_float(
            self.position_uncertainty_mm,
            "match.start_poses[].position_uncertainty_mm",
            minimum=0.001,
        )
        _finite_float(
            self.heading_uncertainty_rad,
            "match.start_poses[].heading_uncertainty_rad",
            minimum=0.001,
        )
        confidence = _threshold(
            self.confidence,
            "match.start_poses[].confidence",
        )
        if confidence > 1.0:
            raise ValueError("match.start_poses[].confidence must be <= 1.")


@dataclass(frozen=True, slots=True)
class MatchRuntimeConfig:
    """固定启动、解团循环和绿色物资转运的 正式策略参数。"""

    enabled: bool
    collision_recovery: CollisionRecoveryConfig = CollisionRecoveryConfig()
    raw_inference_enabled: bool = False
    full_frame_undistort_backend: str = "opencv"
    twist_enabled: bool = False
    start_area: int = 2
    start_poses: tuple[MatchStartPoseConfig, ...] = ()
    gate_clearance: GateClearanceConfig = GateClearanceConfig()
    d3_delivery: D3DeliveryConfig = D3DeliveryConfig()
    robot_footprint_radius_mm: float = 160.0
    safety_margin_mm: float = 80.0
    safe_zone_path_margin_mm: float | None = None
    startup_turn_angle_rad: float = math.radians(45.0)
    startup_turn_angular_velocity_rad_s: float = -0.30
    startup_turn_settle_time_s: float = 0.5
    startup_forward_distance_m: float = 1.2
    startup_forward_speed_m_s: float = 0.12
    startup_forward_settle_time_s: float = 0.5
    startup_straight_pid_kp_rad_s_per_m_s: float = 0.0
    startup_straight_pid_ki_rad_s_per_m: float = 0.0
    startup_straight_pid_kd_rad_s_per_m_s2: float = 0.0
    startup_straight_pid_integral_limit: float = 0.10
    startup_straight_pid_deadband_m_s: float = 0.0
    startup_straight_pid_max_angular_velocity_rad_s: float = 0.12
    # 正式 ``match`` 的独立开场动作；None 保留纯逻辑/策略调用方的旧两段启动。
    # ``nb_opening_actions`` 只属于 match_nb，不能与此字段混用。
    opening_actions: tuple[MatchOpeningAction, ...] | None = None
    cluster_search_angular_velocity_rad_s: float = -0.30
    cluster_search_empty_angular_velocity_rad_s: float = -0.45
    cluster_search_sweep_angle_rad: float = 2.0 * math.pi
    cluster_min_detections: int = 2
    cluster_group_ground_mm: float = 250.0
    cluster_breakup_standoff_mm: float = 260.0
    cluster_approach_speed_m_s: float = 0.12
    cluster_align_tolerance_rad: float = 0.10
    cluster_align_hold_ms: float = 500.0
    cluster_align_kp_rad_s: float = 1.0
    cluster_align_max_angular_velocity_rad_s: float = 0.35
    cluster_relocate_distance_m: float = 0.30
    cluster_relocate_speed_m_s: float = 0.10
    # 正式流程 专用：搜索目标团时，可靠的单个绿色普通物资可以抢占解团流程。
    # 正式运行配置显式开启；纯逻辑调用方可按场景关闭。
    opportunistic_single_green_enabled: bool = False
    # 正式 match 的黑/绿/橙候选统一使用该 K0 邻物半径，单位 mm。
    opportunistic_single_green_clearance_mm: float = 10.0
    # 旧纯逻辑夹具的构造兼容字段；正式运行由 near_field_grasp.max_range_mm
    # 统一控制近场接管，YAML 不再接受该字段。
    opportunistic_single_green_realign_standoff_mm: float = 350.0
    # match 闭爪定距解团的接触与路径校验参数。
    breakup_safe_zone_start_margin_mm: float = 200.0
    breakup_min_penetration_mm: float = 10.0
    # 最小退离行程，单位 mm；制动余量仅参加路径检查，不叠加到此门槛。
    breakup_retreat_clearance_mm: float = 10.0
    breakup_push_margin_mm: float = 30.0
    breakup_braking_margin_mm: float = 20.0
    breakup_deceleration_m_s2: float = 0.8
    # 同一物理接触团允许的推进尝试次数，取值范围 [1, 4]；重复射线
    # 只有实际几何改变、可产生更深的接触时才允许重试。
    breakup_max_attempts: int = 2
    # 当前帧接触核心的连续有效感知帧数；正式解团不再使用近场抓取确认。
    breakup_confirmation_frames: int = 3
    # 停稳后仍选不出任何合法接触计划时的重观测窗口，单位 ms。重复观测只有
    # 在新一帧检出新的可接触成员时才可能改变结果，所以只等一到两帧，不占满
    # 按确认帧数计的完整确认预算。
    breakup_no_plan_reobserve_ms: float = 1_000.0
    # 已入爪的混夹/超量及首趟组合违规恢复；蓝色危险和半夹独立检查。
    grasp_load_violation_checks_enabled: bool = True
    # 按爪口进出建立并冻结绿黑载荷；关闭时使用现有近场观测计数。
    near_supply_inventory_enabled: bool = True
    supply_entry_overload_enabled: bool = False
    # 对准和驶向 D1/D2/D3 时暂停近场误夹恢复及半夹修正。
    suspend_near_cargo_recovery_en_route: bool = True
    # 所有近场检测及结果消费仅在左右轮实测速度绝对值均严格低于此值时允许，单位 m/s。
    near_detection_max_wheel_speed_m_s: float = 0.02
    # 非法半夹微张爪后退的名义距离，单位 m；合法前进仍为30 mm。
    half_clamp_illegal_retreat_distance_m: float = 0.06
    # 蓝块 K0 到半夹微张爪/前进夹臂扫掠的直接距离阈值，单位 mm；<= 时拒绝。
    # 不叠加蓝块半径或 safety_margin_mm；张爪入爪延伸共用。
    half_clamp_blue_sweep_threshold_mm: float = 38.3
    # 误夹开爪退出和释放区短解团；制动仍复用近场/解团参数。
    # 先以 transport 开度退离并停稳复核；仍违规才全开释放。
    misgrasp_recheck_distance_m: float = 0.06
    misgrasp_recheck_speed_m_s: float = 0.10
    misgrasp_backup_distance_m: float = 0.25
    misgrasp_backup_speed_m_s: float = 0.08
    misgrasp_breakup_forward_distance_m: float = 0.30
    misgrasp_breakup_forward_speed_m_s: float = 0.40
    misgrasp_breakup_backward_distance_m: float = 0.08
    misgrasp_breakup_backward_speed_m_s: float = 0.08
    misgrasp_breakup_max_heading_change_rad: float = math.radians(30.0)
    breakup_forward_distance_m: float = 0.5
    breakup_contact_push_distance_mm: float = 0.0
    breakup_forward_speed_m_s: float = 0.40
    # 普通解团闭爪前推停稳后的独立后退距离，单位 m。
    breakup_backward_distance_m: float = 0.20
    # 正式流程解团阶段的临时车体加减速度；None 分别继承 motion 对应值。
    breakup_max_linear_acceleration_m_s2: float | None = None
    breakup_max_linear_deceleration_m_s2: float | None = None
    breakup_max_angular_acceleration_rad_s2: float | None = None
    breakup_max_angular_deceleration_rad_s2: float | None = None
    close_gripper_spin_angular_velocity_rad_s: float = -0.30
    spin_angle_rad: float = 2.0 * math.pi
    green_supply_total: int = 8
    black_core_total: int = 4
    orange_injured_total: int = 4
    blue_danger_total: int = 4
    green_path_half_width_mm: float = 50.0
    green_max_age_ms: float = 500.0
    # 交集面积 / 物块框面积；达到门限才按安全区中的已交付候选排除。
    safe_zone_target_overlap_min_ratio: float = 0.60
    # 对方安全区内目标的候选排除；己方区、危险及路径检查不受此开关影响。
    safe_zone_opponent_target_exclusion_enabled: bool = True
    green_align_hold_ms: float = 500.0
    green_alignment_tolerance_mm: float = 10.0
    orange_alignment_tolerance_mm: float = 10.0
    green_alignment_hysteresis_mm: float = 5.0
    grasp_task_timeout_ms: float = 20_000.0
    green_alignment_timeout_ms: float = 8_000.0
    green_alignment_stable_frames: int = 3
    green_alignment_kp_rad_s: float = 1.0
    green_alignment_max_angular_velocity_rad_s: float = 0.35
    # 绿色目标及近场组精对准的单轮最低速度；普通动作继续使用 motion 下限。
    green_alignment_min_wheel_velocity_m_s: float = 0.01
    pickup_cruise_speed_scale: float = 1.0
    # 夹取精细接近末段的比例速度增益，单位 s^-1。
    pickup_terminal_speed_gain_s_inv: float = 1.0
    green_approach_speed_m_s: float = 0.08
    # 以下旧纯逻辑夹具字段同样不再由 YAML 解析，正式流程不读取。
    green_grab_offset_mm: float = 60.0
    green_preclose_recheck_range_mm: float = 200.0
    green_preclose_recheck_hold_ms: float = 500.0
    green_preclose_max_carried_blocks: int = 2
    transport_rotate_angular_velocity_rad_s: float = 0.30
    safe_zone_key_search_angular_velocity_rad_s: float = 0.45
    # 单侧裁剪时持续扫描至完整 bbox 入镜的固定角速度。
    safe_zone_bbox_turn_max_angular_velocity_rad_s: float = 0.25
    # 完整 bbox 四边和所选两点都须离开图像边缘该余量。
    safe_zone_bbox_edge_margin_px: float = 2.0
    # 安全区关键点缺失后的静止重观测窗口，单位 s。
    safe_zone_keypoint_reobserve_timeout_s: float = 0.80
    # 整次安全区校准（含停稳、观察和转向）预算；到期闭爪换位后才重启，单位 s。
    safe_zone_calibration_attempt_timeout_s: float = 6.0
    # 当前停稳帧的有效角点对即可标定；需要现场对照时可配置多帧。
    safe_zone_calibration_confirmation_frames: int = 1
    # 对方安全区颜色冲突触发停稳重定位与重新运输，默认关闭。
    safe_zone_opponent_relocalization_enabled: bool = False
    # 两侧/上下裁剪时的一次倒车参数，即使两点齐全也调整；单位分别为 m/s、m。
    safe_zone_keypoint_reverse_speed_m_s: float = 0.08
    safe_zone_keypoint_reverse_max_distance_m: float = 0.10
    transport_align_tolerance_mm: float = 30.0
    transport_d2_tolerance_mm: float = 20.0
    noncontact_distance_tolerance_m: float = 0.02
    noncontact_heading_tolerance_rad: float = 0.03
    # 普通 正式流程的单段安全区运输速度，单位 m/s。
    # 正式流程 安全区三段直行速度，分别为夹取后→d1、d1→d2、d2→末段，单位 m/s。
    safe_zone_grab_to_d1_speed_m_s: float = 0.08
    safe_zone_d1_to_d2_speed_m_s: float = 0.08
    safe_zone_d2_to_final_speed_m_s: float = 0.08
    # D2→末段前进速度的请求时长，从首次推进决策计时，单位 s。
    safe_zone_d2_to_final_duration_s: float = 1.1
    # D2 全开转向后闭爪推进，跳过半开及途中延迟全开；D3 不受影响。
    safe_zone_d2_to_final_keep_closed: bool = False
    # 从首次前推指令到全开爪的延迟，单位 s；不改变底盘动作时序。
    safe_zone_d2_to_final_open_delay_s: float = 0.0
    # 旧类别速度字段；定时末段统一使用 safe_zone_d2_to_final_speed_m_s。
    safe_zone_orange_d2_to_final_speed_m_s: float = 0.08
    # 旧距离制动参数，单位 mm；不再控制定时末段。
    safe_zone_d2_to_final_braking_distance_reduction_mm: float = 0.0
    # 旧单橙色距离制动参数，单位 mm；不再控制定时末段。
    safe_zone_orange_d2_to_final_braking_distance_reduction_mm: float | None = None
    # 正式流程 d2→安全区末端的临时车体加减速度；None 分别继承 motion 对应值。
    safe_zone_d2_to_final_max_linear_acceleration_m_s2: float | None = None
    safe_zone_d2_to_final_max_linear_deceleration_m_s2: float | None = None
    safe_zone_d2_to_final_max_angular_acceleration_rad_s2: float | None = None
    safe_zone_d2_to_final_max_angular_deceleration_rad_s2: float | None = None
    # 解团目标对准达到起始间距后，先完全停车再开始推散。
    breakup_settle_time_s: float = 0.5
    # 正式流程 每个转向/直行动作切换前的零速保持时间；纯逻辑默认 0，真机配置应
    # 显式设置为现场允许的停顿，例如 0.3 s。
    action_settle_time_s: float = 0.0
    # 解团地图的物理半幅和夹爪前端偏移；解团中点必须落在两者相减后的范围内。
    breakup_field_half_extent_mm: float = 1500.0
    breakup_gripper_offset_mm: float = 200.0
    # 安全区扫描失败后的 FieldPoint 导航目标；这是动作航点，不替代静态地图
    # 中记录的安全区几何地标。
    safe_zone_fallback_target_field: FieldPoint = FieldPoint(-165.0, 1440.0)
    # 伤员单独转运时的己方伤员区航点；普通/核心物资继续使用
    # safe_zone_fallback_target_field。
    safe_zone_injured_target_field: FieldPoint = FieldPoint(165.0, 1440.0)
    # D1 独立场地 x，单位 mm；D2 的 x 仍读取对应投递终点。
    safe_zone_d1_fallback_x_mm: float = 165.0
    safe_zone_d1_injured_x_mm: float = -165.0
    # 安全区一圈扫描失败后的静态地图角点接近；重新看到己方安全区即返回
    # TRANSPORT_ALIGN_RED_ZONE，未在最大距离内看到则安全停车。
    safe_zone_fallback_heading_tolerance_rad: float = 0.20
    safe_zone_fallback_heading_kp_rad_s: float = 1.0
    safe_zone_fallback_max_angular_velocity_rad_s: float = 0.30
    # D1 视觉校准距安全区终点的最小/最大偏移，单位 mm。
    safe_zone_calibration_min_offset_mm: float = 300.0
    safe_zone_calibration_start_offset_mm: float = 500.0
    safe_zone_open_offset_mm: float = 137.0
    # 保留用于现场诊断/迁移记录的旧固定刹车参数；严格闭环运输不再从实际终点扣除，单位 mm。
    safe_zone_d2_to_final_braking_overrun_mm: float = 0.0
    # 单橙色伤员对应的旧诊断参数；严格闭环运输不再从实际终点扣除，单位 mm。
    safe_zone_orange_d2_to_final_braking_overrun_mm: float = 0.0
    safe_zone_calibration_stop_speed_threshold_m_s: float = 0.02
    safe_zone_calibration_stop_confirm_time_s: float = 0.03
    # 普通投递的名义开环倒车退距，单位 m。
    safe_zone_exit_distance_m: float = 0.30
    required_transports: int = 4
    return_backup_speed_m_s: float = 0.08
    # 无解团（no-breakup）变体开场：从当前起点按相对动作序列执行。
    # 转向角为带符号 rad（左正右负），直行距离为带符号 m（前进正倒车负），
    # 每个动作的速度均为正的幅值；wheel_turn 用左右轮参数表达连续交接。
    # 正式 match 不读取这些字段。
    nb_opening_actions: tuple[NBOpeningAction, ...] = _DEFAULT_NB_OPENING_ACTIONS
    # 1-based 动作序号；完成该动作并停稳后张开夹爪，None 表示不自动张爪。
    nb_opening_gripper_after_action: int | None = 2
    nb_opening_gripper_left_deg: float = 50.0
    nb_opening_gripper_right_deg: float = 130.0
    # 转向停止误差、编码器直行停止误差、动作切换停稳时间和单次转向超时。
    nb_opening_turn_tolerance_rad: float = 0.08
    nb_opening_distance_tolerance_m: float = 0.03
    nb_opening_settle_time_s: float = 0.30
    nb_opening_turn_timeout_s: float = 8.0
    nb_opening_heading_tolerance_rad: float = 0.03

    def start_pose(self, area: int) -> MatchStartPoseConfig:
        """返回 YAML 中显式配置的出发区位姿。"""

        if type(area) is not int or area not in {1, 2, 3, 4}:
            raise ValueError(f"start area must be one of 1, 2, 3 or 4, got {area!r}.")
        for configured in self.start_poses:
            if configured.area == area:
                return configured
        raise ValueError(f"match.start_poses does not define area {area}.")

    def __post_init__(self) -> None:
        if not isinstance(self.twist_enabled, bool):
            raise ValueError(f"match.twist_enabled must be bool, got {self.twist_enabled!r}.")
        if not isinstance(self.d3_delivery, D3DeliveryConfig):
            raise ValueError(f"d3_delivery must be D3DeliveryConfig, got {self.d3_delivery!r}.")
        if not isinstance(self.gate_clearance, GateClearanceConfig):
            raise ValueError(f"gate_clearance must be GateClearanceConfig, got {self.gate_clearance!r}.")
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a boolean.")
        for name in (
            "green_supply_total",
            "black_core_total",
            "orange_injured_total",
            "blue_danger_total",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
        if type(self.start_area) is not int or self.start_area not in {1, 2, 3, 4}:
            raise ValueError(
                "start_area must be one of 1, 2, 3 or 4, "
                f"got {self.start_area!r}."
            )
        if not isinstance(self.start_poses, tuple) or any(
            not isinstance(item, MatchStartPoseConfig) for item in self.start_poses
        ):
            raise ValueError(
                "start_poses must be a tuple of MatchStartPoseConfig values."
            )
        configured_areas = tuple(item.area for item in self.start_poses)
        if len(configured_areas) != len(set(configured_areas)):
            raise ValueError("match.start_poses must not repeat an area.")
        if not isinstance(self.opportunistic_single_green_enabled, bool):
            raise ValueError(
                "opportunistic_single_green_enabled must be a boolean."
            )
        if not isinstance(self.raw_inference_enabled, bool):
            raise ValueError(f"match.raw_inference_enabled must be a boolean, got {self.raw_inference_enabled!r}.")
        if self.full_frame_undistort_backend not in ("opencv", "vpi_cuda"):
            raise ValueError(
                "match.full_frame_undistort_backend must be opencv or vpi_cuda, "
                f"got {self.full_frame_undistort_backend!r}."
            )
        if not isinstance(self.safe_zone_opponent_target_exclusion_enabled, bool):
            raise ValueError("safe_zone_opponent_target_exclusion_enabled must be a boolean, "
                             f"got {self.safe_zone_opponent_target_exclusion_enabled!r}.")
        if self.safe_zone_path_margin_mm is not None:
            _finite_float(self.safe_zone_path_margin_mm, "match.safe_zone_path_margin_mm", minimum=0.0)
        if not isinstance(self.safe_zone_opponent_relocalization_enabled, bool):
            raise ValueError("safe_zone_opponent_relocalization_enabled must be a boolean, "
                             f"got {self.safe_zone_opponent_relocalization_enabled!r}.")
        if not isinstance(self.grasp_load_violation_checks_enabled, bool):
            raise ValueError("grasp_load_violation_checks_enabled must be a boolean, "
                             f"got {self.grasp_load_violation_checks_enabled!r}.")
        if not isinstance(self.near_supply_inventory_enabled, bool):
            raise ValueError("near_supply_inventory_enabled must be a boolean, "
                             f"got {self.near_supply_inventory_enabled!r}.")
        if not isinstance(self.supply_entry_overload_enabled, bool):
            raise ValueError("supply_entry_overload_enabled must be a boolean, "
                             f"got {self.supply_entry_overload_enabled!r}.")
        if not isinstance(self.suspend_near_cargo_recovery_en_route, bool):
            raise ValueError("suspend_near_cargo_recovery_en_route must be a boolean, "
                             f"got {self.suspend_near_cargo_recovery_en_route!r}.")
        value = self.half_clamp_blue_sweep_threshold_mm
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"half_clamp_blue_sweep_threshold_mm must be finite and non-negative, got {value!r}.")
        value = self.near_detection_max_wheel_speed_m_s
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"near_detection_max_wheel_speed_m_s must be finite and positive, got {value!r}.")
        for name in ("safe_zone_d1_fallback_x_mm", "safe_zone_d1_injured_x_mm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}.")
        if not isinstance(self.safe_zone_fallback_target_field, FieldPoint):
            raise ValueError(
                "safe_zone_fallback_target_field must be a FieldPoint."
            )
        if not isinstance(self.safe_zone_injured_target_field, FieldPoint):
            raise ValueError(
                "safe_zone_injured_target_field must be a FieldPoint."
            )
        if self.opening_actions is not None:
            if not isinstance(self.opening_actions, tuple) or not self.opening_actions:
                raise ValueError("opening_actions must be a non-empty tuple or None.")
            for index, action in enumerate(self.opening_actions, start=1):
                if not isinstance(action, (MatchOpeningTurn, MatchOpeningStraight)):
                    raise ValueError(
                        "opening_actions must contain only MatchOpeningTurn or "
                        "MatchOpeningStraight, "
                        f"got item {index}: {action!r}."
                    )
        if not isinstance(self.nb_opening_actions, tuple) or not self.nb_opening_actions:
            raise ValueError("nb_opening_actions must be a non-empty tuple.")
        for index, action in enumerate(self.nb_opening_actions, start=1):
            if not isinstance(action, (NBOpeningTurn, NBOpeningWheelTurn, NBOpeningStraight)):
                raise ValueError(
                    "nb_opening_actions must contain only NBOpeningTurn, "
                    "NBOpeningWheelTurn or NBOpeningStraight, "
                    f"got item {index}: {action!r}."
                )
            if isinstance(action, NBOpeningTurn) and action.exit_speed_m_s > 0.0:
                following = self.nb_opening_actions[index:index + 1]
                if (not following or not isinstance(following[0], NBOpeningStraight)
                        or following[0].distance_m <= 0.0
                        or following[0].speed_m_s < action.exit_speed_m_s):
                    raise ValueError("Rolling pivot must precede a forward straight at least as fast as exit_speed_m_s.")
            if isinstance(action, NBOpeningWheelTurn):
                following = self.nb_opening_actions[index:index + 1]
                if following and isinstance(following[0], NBOpeningStraight) and following[0].distance_m > 0.0:
                    raise ValueError("Wheel turn already contains its post-turn distance; do not add a following straight for that distance.")
        if self.nb_opening_gripper_after_action is not None:
            if (
                isinstance(self.nb_opening_gripper_after_action, bool)
                or not isinstance(self.nb_opening_gripper_after_action, int)
                or not 1 <= self.nb_opening_gripper_after_action <= len(self.nb_opening_actions)
            ):
                raise ValueError(
                    "nb_opening_gripper_after_action must be None or a 1-based "
                    "action index within nb_opening_actions."
                )
            if not isinstance(
                self.nb_opening_actions[self.nb_opening_gripper_after_action - 1],
                NBOpeningStraight,
            ):
                raise ValueError(
                    "nb_opening_gripper_after_action must identify a straight action."
                )
        for name in (
            "robot_footprint_radius_mm",
            "safety_margin_mm",
            "startup_turn_angle_rad",
            "startup_turn_settle_time_s",
            "startup_forward_distance_m",
            "startup_forward_speed_m_s",
            "startup_forward_settle_time_s",
            "startup_straight_pid_integral_limit",
            "startup_straight_pid_max_angular_velocity_rad_s",
            "cluster_group_ground_mm",
            "cluster_breakup_standoff_mm",
            "cluster_approach_speed_m_s",
            "cluster_align_tolerance_rad",
            "cluster_align_hold_ms",
            "cluster_align_kp_rad_s",
            "cluster_align_max_angular_velocity_rad_s",
            "cluster_relocate_distance_m",
            "cluster_relocate_speed_m_s",
            "cluster_search_sweep_angle_rad",
            "opportunistic_single_green_clearance_mm",
            "opportunistic_single_green_realign_standoff_mm",
            "misgrasp_recheck_distance_m",
            "misgrasp_recheck_speed_m_s",
            "misgrasp_backup_distance_m",
            "half_clamp_illegal_retreat_distance_m",
            "misgrasp_backup_speed_m_s",
            "misgrasp_breakup_forward_distance_m",
            "misgrasp_breakup_forward_speed_m_s",
            "misgrasp_breakup_backward_distance_m",
            "misgrasp_breakup_backward_speed_m_s",
            "misgrasp_breakup_max_heading_change_rad",
            "breakup_forward_distance_m",
            "breakup_forward_speed_m_s",
            "spin_angle_rad",
            "green_path_half_width_mm",
            "green_max_age_ms",
            "green_align_hold_ms",
            "green_alignment_tolerance_mm",
            "orange_alignment_tolerance_mm",
            "green_alignment_hysteresis_mm",
            "grasp_task_timeout_ms",
            "green_alignment_timeout_ms",
            "green_alignment_kp_rad_s",
            "green_alignment_max_angular_velocity_rad_s",
            "green_alignment_min_wheel_velocity_m_s",
            "pickup_cruise_speed_scale",
            "pickup_terminal_speed_gain_s_inv",
            "green_approach_speed_m_s",
            "green_grab_offset_mm",
            "green_preclose_recheck_range_mm",
            "green_preclose_recheck_hold_ms",
            "transport_rotate_angular_velocity_rad_s",
            "safe_zone_key_search_angular_velocity_rad_s",
            "safe_zone_bbox_turn_max_angular_velocity_rad_s",
            "transport_align_tolerance_mm",
            "transport_d2_tolerance_mm",
            "noncontact_distance_tolerance_m",
            "noncontact_heading_tolerance_rad",
            "safe_zone_grab_to_d1_speed_m_s",
            "safe_zone_d1_to_d2_speed_m_s",
            "safe_zone_d2_to_final_speed_m_s",
            "safe_zone_d2_to_final_duration_s",
            "safe_zone_orange_d2_to_final_speed_m_s",
            "breakup_settle_time_s",
            "breakup_field_half_extent_mm",
            "breakup_gripper_offset_mm",
            "safe_zone_fallback_heading_tolerance_rad",
            "safe_zone_fallback_heading_kp_rad_s",
            "safe_zone_fallback_max_angular_velocity_rad_s",
            "safe_zone_calibration_min_offset_mm",
            "safe_zone_calibration_start_offset_mm",
            "safe_zone_open_offset_mm",
            "safe_zone_calibration_stop_speed_threshold_m_s",
            "safe_zone_calibration_stop_confirm_time_s",
            "safe_zone_exit_distance_m",
            "return_backup_speed_m_s",
            "safe_zone_keypoint_reobserve_timeout_s",
            "safe_zone_calibration_attempt_timeout_s",
            "safe_zone_keypoint_reverse_speed_m_s",
            "safe_zone_keypoint_reverse_max_distance_m",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}.")
        if not isinstance(self.safe_zone_d2_to_final_keep_closed, bool):
            raise ValueError(
                "safe_zone_d2_to_final_keep_closed must be a boolean, "
                f"got {self.safe_zone_d2_to_final_keep_closed!r}."
            )
        open_delay_s = self.safe_zone_d2_to_final_open_delay_s
        if (isinstance(open_delay_s, bool) or not isinstance(open_delay_s, (int, float))
                or not math.isfinite(open_delay_s) or open_delay_s < 0.0):
            raise ValueError(
                "safe_zone_d2_to_final_open_delay_s must be finite and non-negative, "
                f"got {open_delay_s!r}."
            )
        overlap_ratio = self.safe_zone_target_overlap_min_ratio
        if not math.isfinite(overlap_ratio) or not 0.0 < overlap_ratio <= 1.0:
            raise ValueError(
                "safe_zone_target_overlap_min_ratio must be in (0, 1], "
                f"got {overlap_ratio!r}."
            )
        for name in (
            "nb_opening_turn_tolerance_rad",
            "nb_opening_distance_tolerance_m",
            "nb_opening_turn_timeout_s",
            "nb_opening_heading_tolerance_rad",
            # 容差为 0 会让动作只能依赖浮点数完全相等，因此必须为正。
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in ("nb_opening_gripper_left_deg", "nb_opening_gripper_right_deg"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 180.0:
                raise ValueError(f"{name} must be finite and in [0, 180].")
        # 允许 0：表示动作完成后不停顿直接进入下一段。
        if (
            not math.isfinite(float(self.nb_opening_settle_time_s))
            or float(self.nb_opening_settle_time_s) < 0.0
        ):
            raise ValueError(
                "nb_opening_settle_time_s must be finite and non-negative."
            )
        for name in (
            "safe_zone_d2_to_final_max_linear_acceleration_m_s2",
            "safe_zone_d2_to_final_max_linear_deceleration_m_s2",
            "safe_zone_d2_to_final_max_angular_acceleration_rad_s2",
            "safe_zone_d2_to_final_max_angular_deceleration_rad_s2",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError(
                    f"{name} must be finite and positive, or None, got {value!r}."
                )
        _finite_float(self.breakup_safe_zone_start_margin_mm, "match.breakup_safe_zone_start_margin_mm", minimum=0.0)
        _finite_float(self.breakup_contact_push_distance_mm, "match.breakup_contact_push_distance_mm", minimum=0.0)
        for name in ('breakup_backward_distance_m', 'breakup_min_penetration_mm', 'breakup_retreat_clearance_mm', 'breakup_push_margin_mm', 'breakup_braking_margin_mm', 'breakup_deceleration_m_s2', 'breakup_no_plan_reobserve_ms'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}.")
        if self.misgrasp_breakup_max_heading_change_rad > math.radians(30.0):
            raise ValueError(
                "misgrasp_breakup_max_heading_change_rad must be <= 30 degrees, "
                f"got {self.misgrasp_breakup_max_heading_change_rad!r}."
            )
        if isinstance(self.breakup_max_attempts, bool) or not isinstance(self.breakup_max_attempts, int) or not 1 <= self.breakup_max_attempts <= 4:
            raise ValueError(f"breakup_max_attempts must be an integer in [1, 4], got {self.breakup_max_attempts!r}.")
        # 允许 1：与近场 confirmation_frames 一致，接触核心只认一帧就冻结。
        # 现场感知慢时多帧确认会凑不齐而反复超时重选，需要能配成单帧。
        if (isinstance(self.breakup_confirmation_frames, bool)
                or not isinstance(self.breakup_confirmation_frames, int)
                or not 1 <= self.breakup_confirmation_frames <= 5):
            raise ValueError(
                "breakup_confirmation_frames must be an integer in [1, 5], "
                f"got {self.breakup_confirmation_frames!r}."
            )
        for name in (
            "breakup_max_linear_acceleration_m_s2",
            "breakup_max_linear_deceleration_m_s2",
            "breakup_max_angular_acceleration_rad_s2",
            "breakup_max_angular_deceleration_rad_s2",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError(
                    f"{name} must be finite and positive, or None, got {value!r}."
                )
        if (
            not math.isfinite(float(self.action_settle_time_s))
            or float(self.action_settle_time_s) < 0.0
        ):
            raise ValueError(
                "action_settle_time_s must be finite and non-negative."
            )
        if self.breakup_gripper_offset_mm >= self.breakup_field_half_extent_mm:
            raise ValueError(
                "breakup_gripper_offset_mm must be smaller than "
                "breakup_field_half_extent_mm."
            )
        if not (
            self.safe_zone_open_offset_mm
            <= self.safe_zone_calibration_min_offset_mm
            <= self.safe_zone_calibration_start_offset_mm
        ):
            raise ValueError(
                "safe-zone offsets must satisfy safe_zone_open_offset_mm <= "
                "safe_zone_calibration_min_offset_mm <= "
                "safe_zone_calibration_start_offset_mm, got "
                f"{self.safe_zone_open_offset_mm!r}, "
                f"{self.safe_zone_calibration_min_offset_mm!r}, "
                f"{self.safe_zone_calibration_start_offset_mm!r}."
            )
        _positive_int(self.safe_zone_calibration_confirmation_frames,
                      "match.safe_zone_calibration_confirmation_frames")
        if (
            isinstance(self.green_preclose_max_carried_blocks, bool)
            or not isinstance(self.green_preclose_max_carried_blocks, int)
            or self.green_preclose_max_carried_blocks <= 0
        ):
            raise ValueError(
                "green_preclose_max_carried_blocks must be a positive integer, "
                f"got {self.green_preclose_max_carried_blocks!r}."
            )
        for name in (
            "startup_turn_angular_velocity_rad_s",
            "cluster_search_angular_velocity_rad_s",
            "cluster_search_empty_angular_velocity_rad_s",
            "close_gripper_spin_angular_velocity_rad_s",
        ):
            value = float(getattr(self, name))
            if abs(value) < 0.001:
                raise ValueError(f"{name} must have |value| >= 0.001 rad/s.")
        if (
            self.cluster_search_angular_velocity_rad_s
            * self.cluster_search_empty_angular_velocity_rad_s
            <= 0.0
        ):
            raise ValueError(
                "cluster_search_empty_angular_velocity_rad_s must use the "
                "same rotation direction as cluster_search_angular_velocity_rad_s."
            )
        if abs(self.cluster_search_empty_angular_velocity_rad_s) < abs(
            self.cluster_search_angular_velocity_rad_s
        ):
            raise ValueError(
                "cluster_search_empty_angular_velocity_rad_s must be at least "
                "as fast as cluster_search_angular_velocity_rad_s."
            )
        for name in (
            "startup_straight_pid_kp_rad_s_per_m_s",
            "startup_straight_pid_ki_rad_s_per_m",
            "startup_straight_pid_kd_rad_s_per_m_s2",
            "startup_straight_pid_deadband_m_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        for name in (
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        for name in (
            "safe_zone_d2_to_final_braking_overrun_mm",
            "safe_zone_d2_to_final_braking_distance_reduction_mm",
            "safe_zone_orange_d2_to_final_braking_overrun_mm",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"{name} must be finite and non-negative."
                )
        orange_brake_reduction = self.safe_zone_orange_d2_to_final_braking_distance_reduction_mm
        if orange_brake_reduction is not None and (
            not math.isfinite(orange_brake_reduction) or orange_brake_reduction < 0.0
        ):
            raise ValueError(
                "safe_zone_orange_d2_to_final_braking_distance_reduction_mm "
                f"must be finite and non-negative, got {orange_brake_reduction!r}."
            )
        if self.startup_turn_angle_rad >= 2.0 * math.pi:
            raise ValueError("startup_turn_angle_rad must be smaller than 2*pi.")
        if self.spin_angle_rad > 2.0 * math.pi:
            raise ValueError("spin_angle_rad must be <= 2*pi.")
        if self.cluster_search_sweep_angle_rad > 2.0 * math.pi:
            raise ValueError("cluster_search_sweep_angle_rad must be <= 2*pi.")
        if (
            not math.isfinite(float(self.safe_zone_bbox_edge_margin_px))
            or float(self.safe_zone_bbox_edge_margin_px) < 0.0
        ):
            raise ValueError(
                "safe_zone_bbox_edge_margin_px must be finite and non-negative."
            )
        for name in (
            "startup_straight_pid_kp_rad_s_per_m_s",
            "startup_straight_pid_ki_rad_s_per_m",
            "startup_straight_pid_kd_rad_s_per_m_s2",
            "startup_straight_pid_integral_limit",
            "startup_straight_pid_deadband_m_s",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        if self.cluster_align_tolerance_rad >= math.pi:
            raise ValueError("cluster_align_tolerance_rad must be less than pi.")
        if (
            self.opportunistic_single_green_realign_standoff_mm
            <= self.green_grab_offset_mm
        ):
            raise ValueError(
                "opportunistic_single_green_realign_standoff_mm must be greater "
                "than green_grab_offset_mm."
            )
        for name in (
            "cluster_min_detections",
            "required_transports",
            "green_alignment_stable_frames",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True, slots=True)
class GreenGrabRuntimeConfig:
    """无地面标定时，像素居中接近单个绿色物资并合爪的试验参数。"""

    enabled: bool
    search_angular_velocity_rad_s: float
    approach_speed_m_s: float
    align_tolerance_ratio: float
    align_kp_rad_s: float
    align_max_angular_velocity_rad_s: float
    engage_bottom_fraction: float
    confirm_frames: int
    target_loss_timeout_ms: float

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a boolean.")
        for name in (
            "approach_speed_m_s",
            "align_tolerance_ratio",
            "align_kp_rad_s",
            "align_max_angular_velocity_rad_s",
            "target_loss_timeout_ms",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        search = float(self.search_angular_velocity_rad_s)
        if not math.isfinite(search) or abs(search) < 0.001:
            raise ValueError(
                "search_angular_velocity_rad_s must be a finite angular "
                f"velocity with |value| >= 0.001 rad/s (positive means left "
                f"turn), got {search!r}."
            )
        if self.align_tolerance_ratio >= 1.0:
            raise ValueError("align_tolerance_ratio must be < 1.0.")
        engage = float(self.engage_bottom_fraction)
        if not math.isfinite(engage) or not 0.0 < engage <= 1.0:
            raise ValueError(
                "engage_bottom_fraction must be finite and in (0, 1], "
                f"got {self.engage_bottom_fraction!r}."
            )
        if (
            isinstance(self.confirm_frames, bool)
            or not isinstance(self.confirm_frames, int)
            or self.confirm_frames <= 0
        ):
            raise ValueError("confirm_frames must be a positive integer.")


@dataclass(frozen=True, slots=True)
class MotionRuntimeConfig:
    enabled: bool
    wheel_track_m: float | None
    max_linear_velocity_m_s: float
    max_angular_velocity_rad_s: float
    max_wheel_velocity_m_s: float
    max_linear_acceleration_m_s2: float
    max_linear_deceleration_m_s2: float
    max_angular_acceleration_rad_s2: float
    max_angular_deceleration_rad_s2: float
    min_wheel_velocity_m_s: float
    left_wheel_speed_weight: float
    right_wheel_speed_weight: float
    max_remote_command_valid_for_ms: int
    synchronization_timeout_s: float
    stall_guard_enabled: bool
    stall_guard_timeout_ms: int
    stall_guard_min_command_speed_m_s: float
    stall_guard_stationary_encoder_delta_count: int
    gripper: GripperRuntimeConfig
    odometry: OdometryRuntimeConfig
    cluster_breakup: ClusterBreakupRuntimeConfig
    action_profile: RelativeActionProfile = RelativeActionProfile()

    def __post_init__(self) -> None:
        # Motion owns deceleration. Timing/arrival tuning belongs to the
        # action profile; an omitted profile must not install slower ramps.
        object.__setattr__(self, "action_profile", replace(
            self.action_profile,
            linear_deceleration_m_s2=self.max_linear_deceleration_m_s2,
            angular_deceleration_rad_s2=self.max_angular_deceleration_rad_s2,
        ))

    def build_controller(
        self,
        channel: UartFrameChannel | None,
    ) -> MotionController | None:
        """按配置创建运动控制器；不会创建或打开 UART。"""

        if not self.enabled:
            return None
        if channel is None:
            raise RuntimeError("Enabled motion requires an enabled UART channel.")
        assert self.wheel_track_m is not None
        from rescue_vision.motion import MotionController, MotionLimits

        return MotionController(
            channel,
            MotionLimits(
                wheel_track_m=self.wheel_track_m,
                max_linear_velocity_m_s=self.max_linear_velocity_m_s,
                max_angular_velocity_rad_s=self.max_angular_velocity_rad_s,
                max_wheel_velocity_m_s=self.max_wheel_velocity_m_s,
                max_linear_acceleration_m_s2=(
                    self.max_linear_acceleration_m_s2
                ),
                max_linear_deceleration_m_s2=(
                    self.max_linear_deceleration_m_s2
                ),
                max_angular_acceleration_rad_s2=(
                    self.max_angular_acceleration_rad_s2
                ),
                max_angular_deceleration_rad_s2=(
                    self.max_angular_deceleration_rad_s2
                ),
                min_wheel_velocity_m_s=self.min_wheel_velocity_m_s,
                left_wheel_speed_weight=self.left_wheel_speed_weight,
                right_wheel_speed_weight=self.right_wheel_speed_weight,
                max_remote_command_valid_for_ms=(
                    self.max_remote_command_valid_for_ms
                ),
                stall_guard_enabled=self.stall_guard_enabled,
                stall_guard_timeout_ms=self.stall_guard_timeout_ms,
                stall_guard_min_command_speed_m_s=(
                    self.stall_guard_min_command_speed_m_s
                ),
                stall_guard_stationary_encoder_delta_count=(
                    self.stall_guard_stationary_encoder_delta_count
                ),
            ),
        )

    def build_remote_executor(
        self,
        controller: MotionController | None,
    ) -> RemoteMotionExecutor | None:
        """为已装配的控制器创建远程调试执行器。"""

        if not self.enabled:
            return None
        if controller is None:
            raise RuntimeError("Enabled motion requires a motion controller.")
        from rescue_vision.motion import RemoteMotionExecutor

        return RemoteMotionExecutor(controller)

    def build_remote_gripper_executor(
        self,
        controller: MotionController | None,
    ) -> RemoteGripperExecutor | None:
        """为已装配的控制器创建远程夹爪执行器。"""

        if not self.enabled or not self.gripper.enabled:
            return None
        if controller is None:
            raise RuntimeError("Enabled motion requires a motion controller.")
        from rescue_vision.motion import RemoteGripperExecutor

        calibration = self.gripper.build_calibration()
        assert calibration is not None
        return RemoteGripperExecutor(controller, calibration)


@dataclass(frozen=True, slots=True)
class WorldRuntimeConfig:
    model: WorldModelConfig
    team_color: TeamColor
    static_map: StaticFieldMap

    def mission_regions(self) -> tuple[StaticRegion, ...]:
        """Map fixed physical regions to current team-relative semantics."""

        mapped: list[StaticRegion] = []
        own_material = (
            PhysicalRegionKind.RED_MATERIAL
            if self.team_color is TeamColor.RED
            else PhysicalRegionKind.BLUE_MATERIAL
        )
        own_injured = (
            PhysicalRegionKind.RED_INJURED
            if self.team_color is TeamColor.RED
            else PhysicalRegionKind.BLUE_INJURED
        )
        opponent_kinds = (
            {
                PhysicalRegionKind.BLUE_MATERIAL,
                PhysicalRegionKind.BLUE_INJURED,
            }
            if self.team_color is TeamColor.RED
            else {
                PhysicalRegionKind.RED_MATERIAL,
                PhysicalRegionKind.RED_INJURED,
            }
        )
        for region in self.static_map.regions:
            kind: RegionKind | None = None
            if region.kind is PhysicalRegionKind.FIELD:
                kind = RegionKind.FIELD
            elif self.team_color is not TeamColor.UNKNOWN:
                if region.kind is own_material:
                    kind = RegionKind.OWN_MATERIAL
                elif region.kind is own_injured:
                    kind = RegionKind.OWN_INJURED
                elif region.kind in opponent_kinds:
                    kind = RegionKind.OPPONENT_SAFE
            if kind is not None:
                mapped.append(
                    StaticRegion(region.region_id, kind, region.polygon_field)
                )
        return tuple(mapped)

    def build_model(self) -> WorldModel:
        return WorldModel(self.model, self.mission_regions())


@dataclass(frozen=True, slots=True)
class PerceptionConfig:
    detection_threshold: float
    k0_threshold: float
    color_classifier: HsvColorClassifierConfig
    target_ground_geometry: TargetGroundGeometryConfig
    center_cross_refinement: CenterCrossRefinementConfig
    safe_zone_color: SafeZoneColorConfig
    main_gripper_exclusion_polygon_normalized: tuple[tuple[float, float], ...]

    def build_target_ground_geometry_estimator(
        self,
        *,
        max_observation_age_ms: float,
        ground_projector: GroundProjector | None,
    ):
        """按配置创建目标地面几何估计器；禁用时返回 ``None``。"""

        if not self.target_ground_geometry.enabled:
            return None
        if ground_projector is None:
            raise RuntimeError(
                "Enabled target_ground_geometry requires ground mapping."
            )
        from rescue_vision.perception.target_ground_geometry import (
            TargetGroundGeometryEstimator,
        )

        return TargetGroundGeometryEstimator(
            self.target_ground_geometry,
            max_observation_age_ms=max_observation_age_ms,
            ground_projector=ground_projector,
        )


@dataclass(frozen=True, slots=True)
class TensorRTConfig:
    enabled: bool = False
    engine_path: Path | None = None
    manifest_path: Path | None = None
    backend_score_threshold: float = 0.01
    max_detections: int = 100
    use_cuda_graph: bool = True

    def build_backend(self) -> InferenceBackend | None:
        if not self.enabled:
            return None
        from rescue_vision.perception.tensorrt_yolo26_pose import TensorRTYolo26PoseBackend
        return TensorRTYolo26PoseBackend(
            engine_path=self.engine_path, manifest_path=self.manifest_path,
            score_threshold=self.backend_score_threshold, max_detections=self.max_detections,
            use_cuda_graph=self.use_cuda_graph)


@dataclass(frozen=True, slots=True)
class RuntimeGeometry:
    camera_model: CameraModel
    ground_projector: GroundProjector | None


@dataclass(frozen=True, slots=True)
class LocalizationRuntimeConfig:
    center_cross: CenterCrossLocalizerConfig
    static_landmarks: StaticLandmarkTrackingConfig
    safe_zone_corners: SafeZoneCornerLocalizerConfig
    fusion: FusionConfig


@dataclass(frozen=True, slots=True)
class AppConfig:
    camera: CameraConfig
    geometry: GeometryConfig
    recording: RecordingConfig
    processing: ProcessingConfig
    uart: UartConfig
    remote: RemoteConfig
    motion: MotionRuntimeConfig
    match: MatchRuntimeConfig
    tracking: TrackingConfig
    world: WorldRuntimeConfig
    mission: MissionConfig
    perception: PerceptionConfig
    localization: LocalizationRuntimeConfig
    green_grab: GreenGrabRuntimeConfig
    near_field_grasp: NearFieldGraspConfig = NearFieldGraspConfig()
    match_capture: MatchCaptureConfig = MatchCaptureConfig()
    near_camera: CameraConfig | None = None
    opponent_remote: OpponentRemoteConfig = OpponentRemoteConfig()
    tensorrt: TensorRTConfig = TensorRTConfig()
    near_detection: NearDetectionConfig = NearDetectionConfig()

    @property
    def inference_enabled(self) -> bool:
        return self.tensorrt.enabled

    def build_inference_backend(self) -> InferenceBackend | None:
        return self.tensorrt.build_backend()

    def build_camera_model(self) -> CameraModel | None:
        """内参启用时加载并校验与运行分辨率一致的相机模型。"""

        if not self.geometry.intrinsics_enabled:
            return None
        assert self.geometry.intrinsics_path is not None

        calibration = CameraCalibration.from_json(
            self.geometry.intrinsics_path,
            allow_unusable=False,
        )
        if calibration.image_size != self.camera.image_size:
            raise ValueError(
                f"Runtime camera image_size {self.camera.image_size} does not "
                f"match intrinsics {calibration.image_size}."
            )
        if calibration.jetson_binding is not None:
            calibration.validate_capture_binding(configured_jetson_binding(self.camera))
        return CameraModel(calibration)

    def build_geometry(self) -> RuntimeGeometry | None:
        """按独立开关装配相机模型，并可选装配地面映射。"""

        camera_model = self.build_camera_model()
        if camera_model is None:
            return None
        if not self.geometry.ground_mapping_enabled:
            return RuntimeGeometry(camera_model, None)
        assert self.geometry.ground_mapping_path is not None
        projector = GroundProjector.from_json(
            self.geometry.ground_mapping_path,
            camera_calibration=camera_model.calibration,
        )
        return RuntimeGeometry(camera_model, projector)

    def build_target_pose_detector(
        self,
        *,
        ground_projector: GroundProjector | None = None,
        raw_camera_model: CameraModel | None = None,
    ) -> TargetPoseDetector | None:
        """按当前推理后端、类别和 HSV 配置创建任务目标检测器。

        推理关闭时返回 ``None``，不会导入或访问硬件。返回的 detector 接管
        backend 生命周期，调用方必须在退出前调用其 ``close()`` 或使用上下文。
        """

        backend = self.build_inference_backend()
        if backend is None:
            return None
        from rescue_vision.perception import TargetPoseDetector

        return TargetPoseDetector(
            backend,
            raw_camera_model=raw_camera_model,
            detection_threshold=self.perception.detection_threshold,
            k0_threshold=self.perception.k0_threshold,
            color_classifier=self.perception.color_classifier,
            max_observation_age_ms=self.processing.max_observation_age_ms,
            ground_projector=ground_projector,
            center_cross_refinement=self.perception.center_cross_refinement,
            safe_zone_color=self.perception.safe_zone_color,
            main_gripper_exclusion_polygon_normalized=self.perception.main_gripper_exclusion_polygon_normalized,
        )

    def build_center_cross_localizer(
        self,
        *,
        ground_projector: GroundProjector | None,
    ) -> CenterCrossLocalizer | None:
        """Build center-cross localization when all geometric inputs exist."""

        if (
            not self.localization.center_cross.enabled
            or not self.geometry.ground_mapping_enabled
            or ground_projector is None
        ):
            return None
        from rescue_vision.localization import CenterCrossLocalizer

        return CenterCrossLocalizer(
            self.localization.center_cross,
            static_map=self.world.static_map,
            max_observation_age_ms=self.processing.max_observation_age_ms,
        )

    def build_static_field_landmark_tracker(self):
        """Build bounded map-prior tracking for the visual localization path."""

        from rescue_vision.localization import StaticFieldLandmarkTracker

        return StaticFieldLandmarkTracker(
            self.world.static_map,
            self.localization.static_landmarks,
            max_linear_velocity_m_s=self.motion.max_linear_velocity_m_s,
            max_angular_velocity_rad_s=self.motion.max_angular_velocity_rad_s,
        )

    def build_safe_zone_corner_localizer(self):
        """Build safe-zone corner absolute-pose fitting from the static map."""

        from rescue_vision.localization import SafeZoneCornerLocalizer

        return SafeZoneCornerLocalizer(
            self.world.static_map,
            self.localization.safe_zone_corners,
        )

    def build_odometry_imu_fusion(self) -> OdometryImuFusion | None:
        """Build continuous localization without opening UART or camera resources."""

        if not self.localization.fusion.enabled:
            return None
        if not self.motion.enabled or self.motion.wheel_track_m is None:
            raise RuntimeError("Enabled localization fusion requires motion.")
        calibration = self.motion.odometry.build_calibration()
        if calibration is None:
            raise RuntimeError(
                "Enabled localization fusion requires motion.odometry."
            )
        from rescue_vision.localization import OdometryImuFusion

        return OdometryImuFusion(
            self.localization.fusion,
            calibration,
            wheel_track_m=self.motion.wheel_track_m,
        )

    def build_visual_localization_pipeline(
        self,
        *,
        ground_projector: GroundProjector | None,
        fusion: OdometryImuFusion | None,
    ):
        """装配 v3 场地地标消费链；任一门禁关闭时返回 ``None``。"""

        if fusion is None or not self.inference_enabled:
            return None
        center = self.build_center_cross_localizer(ground_projector=ground_projector)
        if center is None:
            return None
        from rescue_vision.localization import VisualLocalizationPipeline

        return VisualLocalizationPipeline(
            center_cross_localizer=center,
            safe_zone_localizer=self.build_safe_zone_corner_localizer(),
            landmark_tracker=self.build_static_field_landmark_tracker(),
            fusion=fusion,
        )

    def build_match_sequence(self) -> MatchSequence:
        """按本配置装配 正式动作策略纯逻辑流程。"""

        if not self.match.enabled:
            raise RuntimeError(
                "match.enabled must be true to build the flow."
            )
        from rescue_vision.app.match import MatchSequence

        return MatchSequence.from_app_config(self)

    def build_grab_transport_sequence(
        self,
    ) -> GrabTransportSequence:
        """装配不含解团的 正式流程 绿色夹取—运输测试流程。"""

        if not self.match.enabled:
            raise RuntimeError(
                "match.enabled must be true to build the flow."
            )
        from rescue_vision.app.grab_transport import (
            GrabTransportSequence,
        )

        return GrabTransportSequence.from_app_config(self)

    def build_match_nb_sequence(self) -> MatchNBSequence:
        """装配当前 match 的简化开场变体。"""

        if not self.match.enabled:
            raise RuntimeError(
                "match.enabled must be true to build the flow."
            )
        from rescue_vision.app.match_nb import MatchNBSequence

        return MatchNBSequence.from_app_config(self)


def load_runtime_config(path: str | Path) -> AppConfig:
    """从 YAML 加载运行配置；未知字段和无效值均视为错误。"""

    config_path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = _mapping(raw, "root")
    if "hailo" in root:
        raise ValueError(
            f"{config_path}: remove the retired hailo section and configure tensorrt "
            "with a Jetson engine_path and manifest_path if inference is needed."
        )
    _reject_unknown(
        root,
        {
            "camera",
            "near_camera",
            "near_detection",
            "geometry",
            "recording",
            "processing",
            "uart",
            "remote",
            "opponent_remote",
            "motion",
            "match",
            "match_capture",
            "near_field_grasp",
            "tracking",
            "world",
            "mission",
            "perception",
            "localization",
            "tensorrt",
            "green_grab",
        },
        "root",
    )

    camera = _parse_camera_config(_required(root, "camera", "root"), "camera", config_path.parent)
    near_camera = (
        _parse_camera_config(root["near_camera"], "near_camera", config_path.parent)
        if "near_camera" in root else None
    )
    if near_camera is not None:
        main_identity = ("jetson", camera.sensor_id) if camera.backend == "jetson" else ("pi", camera.csi_port)
        near_identity = ("jetson", near_camera.sensor_id) if near_camera.backend == "jetson" else ("pi", near_camera.csi_port)
        if main_identity == near_identity:
            raise ValueError(f"camera and near_camera must use different csi_port/sensor_id values, got {main_identity}")


    near_detection_raw = _mapping(root.get("near_detection", {}), "near_detection")
    _reject_unknown(near_detection_raw,
                    {"mode", "model_manifest_path", "supply_vote_required", "supply_vote_window"},
                    "near_detection")
    near_detection_mode = near_detection_raw.get("mode", "hsv")
    if near_detection_mode not in ("hsv", "model"):
        raise ValueError(f"near_detection.mode must be hsv or model, got {near_detection_mode!r}")
    near_detection = NearDetectionConfig(
        mode=near_detection_mode,
        model_manifest_path=_path_or_none(
            near_detection_raw.get("model_manifest_path"), config_path.parent, "near_detection.model_manifest_path",
        ),
        supply_vote_required=near_detection_raw.get("supply_vote_required", 3),
        supply_vote_window=near_detection_raw.get("supply_vote_window", 5),
    )
    if near_detection.mode == "model" and (near_camera is None or near_detection.model_manifest_path is None):
        raise ValueError("near_detection.mode=model requires near_camera and near_detection.model_manifest_path")

    geometry_raw = _mapping(root.get("geometry", {}), "geometry")
    _reject_unknown(
        geometry_raw,
        {
            "intrinsics_enabled",
            "intrinsics_path",
            "ground_mapping_enabled",
            "ground_mapping_path",
        },
        "geometry",
    )
    intrinsics_enabled = geometry_raw.get("intrinsics_enabled", False)
    if not isinstance(intrinsics_enabled, bool):
        raise ValueError("geometry.intrinsics_enabled must be a boolean.")
    ground_mapping_enabled = geometry_raw.get("ground_mapping_enabled", False)
    if not isinstance(ground_mapping_enabled, bool):
        raise ValueError("geometry.ground_mapping_enabled must be a boolean.")
    base_dir = config_path.parent
    intrinsics_path = _path_or_none(
        geometry_raw.get("intrinsics_path"),
        base_dir,
        "geometry.intrinsics_path",
    )
    ground_mapping_path = _path_or_none(
        geometry_raw.get("ground_mapping_path"),
        base_dir,
        "geometry.ground_mapping_path",
    )
    if intrinsics_enabled and intrinsics_path is None:
        raise ValueError(
            "Enabled intrinsics requires geometry.intrinsics_path."
        )
    if ground_mapping_enabled and not intrinsics_enabled:
        raise ValueError(
            "Enabled ground mapping requires geometry.intrinsics_enabled=true."
        )
    if ground_mapping_enabled and ground_mapping_path is None:
        raise ValueError(
            "Enabled ground mapping requires geometry.ground_mapping_path."
        )
    geometry = GeometryConfig(
        intrinsics_enabled,
        intrinsics_path,
        ground_mapping_enabled,
        ground_mapping_path,
    )

    recording_raw = _mapping(root.get("recording", {}), "recording")
    _reject_unknown(recording_raw, {"queue_capacity", "image_format"}, "recording")
    image_format = recording_raw.get("image_format", "jpg")
    if image_format not in {"png", "jpg"}:
        raise ValueError("recording.image_format must be 'png' or 'jpg'.")
    recording = RecordingConfig(
        queue_capacity=_positive_int(
            recording_raw.get("queue_capacity", 8),
            "recording.queue_capacity",
        ),
        image_format=image_format,
    )

    processing_raw = _mapping(
        root.get("processing", {}),
        "processing",
    )
    _reject_unknown(
        processing_raw,
        {"max_observation_age_ms"},
        "processing",
    )
    processing = ProcessingConfig(
        max_observation_age_ms=_finite_float(
            processing_raw.get("max_observation_age_ms", 150.0),
            "processing.max_observation_age_ms",
            minimum=0.001,
        )
    )

    uart_raw = _mapping(root.get("uart", {}), "uart")
    _reject_unknown(
        uart_raw,
        {
            "enabled",
            "device",
            "read_timeout_ms",
            "write_timeout_ms",
            "receive_queue_capacity",
        },
        "uart",
    )
    uart_enabled = uart_raw.get("enabled", False)
    if not isinstance(uart_enabled, bool):
        raise ValueError("uart.enabled must be a boolean.")
    uart_device_raw = uart_raw.get("device")
    uart_device = (
        None
        if uart_device_raw is None
        else _string(uart_device_raw, "uart.device")
    )
    if uart_enabled and uart_device is None:
        raise ValueError("Enabled UART requires uart.device.")
    uart = UartConfig(
        enabled=uart_enabled,
        device=uart_device,
        read_timeout_ms=_finite_float(
            uart_raw.get("read_timeout_ms", 100.0),
            "uart.read_timeout_ms",
            minimum=0.001,
        ),
        write_timeout_ms=_finite_float(
            uart_raw.get("write_timeout_ms", 100.0),
            "uart.write_timeout_ms",
            minimum=0.001,
        ),
        receive_queue_capacity=_positive_int(
            uart_raw.get("receive_queue_capacity", 256),
            "uart.receive_queue_capacity",
        ),
    )

    remote_raw = _mapping(root.get("remote", {}), "remote")
    _reject_unknown(
        remote_raw,
        {
            "enabled",
            "role",
            "host",
            "port",
            "access_mode",
            "connect_timeout_ms",
            "io_timeout_ms",
            "control_queue_capacity",
            "observation_queue_capacity",
            "max_header_bytes",
            "max_payload_bytes",
            "jpeg_quality",
            "observer_image_interval_s",
        },
        "remote",
    )
    remote_enabled = remote_raw.get("enabled", False)
    if not isinstance(remote_enabled, bool):
        raise ValueError("remote.enabled must be a boolean.")
    try:
        remote_role = RemoteRole(remote_raw.get("role", "server"))
    except (TypeError, ValueError) as exc:
        raise ValueError("remote.role must be 'server' or 'client'.") from exc
    try:
        remote_access_mode = RemoteAccessMode(
            remote_raw.get("access_mode", "observe_only")
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "remote.access_mode must be 'observe_only' or 'debug_control'."
        ) from exc
    remote_port = _positive_int(
        remote_raw.get("port", 8765),
        "remote.port",
    )
    if remote_port > 65_535:
        raise ValueError("remote.port must be <= 65535.")
    jpeg_quality = _positive_int(remote_raw.get("jpeg_quality", 80), "remote.jpeg_quality")
    if jpeg_quality > 100:
        raise ValueError(f"remote.jpeg_quality must be <= 100, got {jpeg_quality!r}.")
    observer_image_interval_s = _finite_float(
        remote_raw.get("observer_image_interval_s", 1.0),
        "remote.observer_image_interval_s", minimum=0.0,
    )
    if observer_image_interval_s == 0.0:
        raise ValueError(f"remote.observer_image_interval_s must be positive, got {observer_image_interval_s!r}.")
    remote = RemoteConfig(
        enabled=remote_enabled,
        role=remote_role,
        host=_string(remote_raw.get("host", "0.0.0.0"), "remote.host"),
        port=remote_port,
        access_mode=remote_access_mode,
        connect_timeout_ms=_finite_float(
            remote_raw.get("connect_timeout_ms", 2000.0),
            "remote.connect_timeout_ms",
            minimum=0.001,
        ),
        io_timeout_ms=_finite_float(
            remote_raw.get("io_timeout_ms", 100.0),
            "remote.io_timeout_ms",
            minimum=0.001,
        ),
        control_queue_capacity=_positive_int(
            remote_raw.get("control_queue_capacity", 32),
            "remote.control_queue_capacity",
        ),
        observation_queue_capacity=_positive_int(
            remote_raw.get("observation_queue_capacity", 3),
            "remote.observation_queue_capacity",
        ),
        max_header_bytes=_positive_int(
            remote_raw.get("max_header_bytes", 4096),
            "remote.max_header_bytes",
        ),
        max_payload_bytes=_positive_int(
            remote_raw.get("max_payload_bytes", 2_097_152),
            "remote.max_payload_bytes",
        ),
        jpeg_quality=jpeg_quality,
        observer_image_interval_s=observer_image_interval_s,
    )

    motion_raw = _mapping(root.get("motion", {}), "motion")
    _reject_unknown(
        motion_raw,
        {
            "action_profile",
            "enabled",
            "wheel_track_m",
            "max_linear_velocity_m_s",
            "max_angular_velocity_rad_s",
            "max_wheel_velocity_m_s",
            "max_linear_acceleration_m_s2",
            "max_linear_deceleration_m_s2",
            "max_angular_acceleration_rad_s2",
            "max_angular_deceleration_rad_s2",
            "min_wheel_velocity_m_s",
            "left_wheel_speed_weight",
            "right_wheel_speed_weight",
            "max_remote_command_valid_for_ms",
            "synchronization_timeout_s",
            "stall_guard",
            "gripper",
            "odometry",
            "cluster_breakup",
        },
        "motion",
    )
    motion_enabled = motion_raw.get("enabled", False)
    if not isinstance(motion_enabled, bool):
        raise ValueError("motion.enabled must be a boolean.")
    wheel_track_raw = motion_raw.get("wheel_track_m")
    wheel_track_m = (
        None
        if wheel_track_raw is None
        else _finite_float(
            wheel_track_raw,
            "motion.wheel_track_m",
            minimum=0.001,
        )
    )
    if motion_enabled and wheel_track_m is None:
        raise ValueError("Enabled motion requires motion.wheel_track_m.")
    if motion_enabled and not uart.enabled:
        raise ValueError("Enabled motion requires uart.enabled=true.")
    max_remote_validity = _positive_int(
        motion_raw.get("max_remote_command_valid_for_ms", 500),
        "motion.max_remote_command_valid_for_ms",
    )
    if max_remote_validity > 5_000:
        raise ValueError(
            "motion.max_remote_command_valid_for_ms must be <= 5000."
        )
    synchronization_timeout_s = _finite_float(
        motion_raw.get("synchronization_timeout_s", 1.0),
        "motion.synchronization_timeout_s",
        minimum=0.001,
    )
    stall_guard_raw = _mapping(
        motion_raw.get("stall_guard", {}),
        "motion.stall_guard",
    )
    _reject_unknown(
        stall_guard_raw,
        {
            "enabled",
            "timeout_ms",
            "min_command_speed_m_s",
            "stationary_encoder_delta_count",
        },
        "motion.stall_guard",
    )
    stall_guard_enabled = stall_guard_raw.get("enabled", True)
    if not isinstance(stall_guard_enabled, bool):
        raise ValueError("motion.stall_guard.enabled must be a boolean.")
    stall_guard_timeout_ms = _positive_int(
        stall_guard_raw.get("timeout_ms", 300),
        "motion.stall_guard.timeout_ms",
    )
    if stall_guard_timeout_ms > 5_000:
        raise ValueError("motion.stall_guard.timeout_ms must be <= 5000.")
    stall_guard_min_command_speed_m_s = _finite_float(
        stall_guard_raw.get("min_command_speed_m_s", 0.02),
        "motion.stall_guard.min_command_speed_m_s",
        minimum=0.001,
    )
    stall_guard_stationary_encoder_delta_count = _nonnegative_int(
        stall_guard_raw.get("stationary_encoder_delta_count", 0),
        "motion.stall_guard.stationary_encoder_delta_count",
    )
    gripper_raw = _mapping(
        motion_raw.get("gripper", {}),
        "motion.gripper",
    )
    _reject_unknown(
        gripper_raw,
        {
            "enabled",
            "open_left_angle_deg",
            "open_right_angle_deg",
            "closed_left_angle_deg",
            "closed_right_angle_deg",
            "transport_left_angle_deg",
            "transport_right_angle_deg",
            "parallel_left_angle_deg",
            "parallel_right_angle_deg",
            "full_travel_time_s",
            "angle_sum_deg",
            "max_inward_angle_deg",
        },
        "motion.gripper",
    )
    gripper_enabled = gripper_raw.get("enabled", False)
    if not isinstance(gripper_enabled, bool):
        raise ValueError("motion.gripper.enabled must be a boolean.")
    gripper_values = {
        name: _optional_servo_angle(
            gripper_raw.get(name),
            f"motion.gripper.{name}",
        )
        for name in (
            "open_left_angle_deg",
            "open_right_angle_deg",
            "closed_left_angle_deg",
            "closed_right_angle_deg",
            "transport_left_angle_deg",
            "transport_right_angle_deg",
        )
    }
    travel_time_raw = gripper_raw.get("full_travel_time_s")
    full_travel_time_s = (
        None
        if travel_time_raw is None
        else _finite_float(
            travel_time_raw,
            "motion.gripper.full_travel_time_s",
            minimum=0.001,
        )
    )
    angle_sum_raw = gripper_raw.get("angle_sum_deg")
    angle_sum_deg = (
        None
        if angle_sum_raw is None
        else _finite_float(
            angle_sum_raw,
            "motion.gripper.angle_sum_deg",
            minimum=0.001,
        )
    )
    if angle_sum_deg is not None and angle_sum_deg > 360.0:
        raise ValueError(
            "motion.gripper.angle_sum_deg must be <= 360, "
            f"got {angle_sum_raw!r}."
        )
    if gripper_enabled and not motion_enabled:
        raise ValueError(
            "Enabled motion.gripper requires motion.enabled=true."
        )
    if gripper_enabled and (
        any(value is None for value in gripper_values.values())
        or full_travel_time_s is None
        or angle_sum_deg is None
    ):
        raise ValueError(
            "Enabled motion.gripper requires open, closed and transport "
            "angles plus full_travel_time_s and angle_sum_deg."
        )
    gripper = GripperRuntimeConfig(
        enabled=gripper_enabled,
        open_left_angle_deg=gripper_values["open_left_angle_deg"],
        open_right_angle_deg=gripper_values["open_right_angle_deg"],
        closed_left_angle_deg=gripper_values["closed_left_angle_deg"],
        closed_right_angle_deg=gripper_values["closed_right_angle_deg"],
        transport_left_angle_deg=gripper_values["transport_left_angle_deg"],
        transport_right_angle_deg=gripper_values["transport_right_angle_deg"],
        parallel_left_angle_deg=_optional_servo_angle(
            gripper_raw.get("parallel_left_angle_deg"), "motion.gripper.parallel_left_angle_deg"
        ),
        parallel_right_angle_deg=_optional_servo_angle(
            gripper_raw.get("parallel_right_angle_deg"), "motion.gripper.parallel_right_angle_deg"
        ),
        full_travel_time_s=full_travel_time_s,
        angle_sum_deg=angle_sum_deg,
        max_inward_angle_deg=_finite_float(
            gripper_raw.get("max_inward_angle_deg", 5.0),
            "motion.gripper.max_inward_angle_deg",
            minimum=0.0,
        ),
    )
    if gripper.enabled:
        # Reuse the motion-layer validation for distinct endpoints.
        gripper.build_calibration()
    odometry_raw = _mapping(motion_raw.get("odometry", {}), "motion.odometry")
    _reject_unknown(
        odometry_raw,
        {
            "enabled",
            "encoder_counts_per_revolution",
            "left_wheel_radius_mm",
            "right_wheel_radius_mm",
            "gyro_z_sign",
            "gyro_z_bias_rad_s",
            "gyro_z_noise_std_rad_s",
            "max_consecutive_overrun_samples",
        },
        "motion.odometry",
    )
    odometry_enabled = odometry_raw.get("enabled", False)
    if not isinstance(odometry_enabled, bool):
        raise ValueError("motion.odometry.enabled must be a boolean.")
    encoder_counts_raw = odometry_raw.get("encoder_counts_per_revolution")
    encoder_counts = (
        None
        if encoder_counts_raw is None
        else _positive_int(
            encoder_counts_raw,
            "motion.odometry.encoder_counts_per_revolution",
        )
    )
    odometry_floats: dict[str, float | None] = {}
    for name, minimum in (
        ("left_wheel_radius_mm", 0.001),
        ("right_wheel_radius_mm", 0.001),
    ):
        raw_value = odometry_raw.get(name)
        odometry_floats[name] = (
            None
            if raw_value is None
            else _finite_float(
                raw_value,
                f"motion.odometry.{name}",
                minimum=minimum,
            )
        )
    gyro_z_sign = odometry_raw.get("gyro_z_sign", 1)
    if (
        isinstance(gyro_z_sign, bool)
        or not isinstance(gyro_z_sign, int)
        or gyro_z_sign not in {-1, 1}
    ):
        raise ValueError("motion.odometry.gyro_z_sign must be exactly -1 or 1.")
    overrun_budget_raw = odometry_raw.get("max_consecutive_overrun_samples", 1)
    max_consecutive_overrun_samples = (
        None
        if overrun_budget_raw is None
        else _nonnegative_int(
            overrun_budget_raw,
            "motion.odometry.max_consecutive_overrun_samples",
        )
    )
    if odometry_enabled and (
        not motion_enabled
        or encoder_counts is None
        or any(value is None for value in odometry_floats.values())
    ):
        raise ValueError(
            "Enabled motion.odometry requires enabled motion and all calibration values."
        )
    odometry = OdometryRuntimeConfig(
        enabled=odometry_enabled,
        encoder_counts_per_revolution=encoder_counts,
        left_wheel_radius_mm=odometry_floats["left_wheel_radius_mm"],
        right_wheel_radius_mm=odometry_floats["right_wheel_radius_mm"],
        gyro_z_sign=gyro_z_sign,
        gyro_calibration=GyroZCalibration(
            bias_rad_s=_finite_float(
                odometry_raw.get("gyro_z_bias_rad_s", 0.0),
                "motion.odometry.gyro_z_bias_rad_s", minimum=-float("inf"),
            ),
            noise_std_rad_s=_finite_float(
                odometry_raw.get("gyro_z_noise_std_rad_s", 0.0),
                "motion.odometry.gyro_z_noise_std_rad_s", minimum=0.0,
            ),
        ),
        max_consecutive_overrun_samples=max_consecutive_overrun_samples,
    )
    if odometry.enabled:
        odometry.build_calibration()
    breakup_raw = _mapping(
        motion_raw.get("cluster_breakup", {}),
        "motion.cluster_breakup",
    )
    breakup_keys = {
        "enabled",
        "departure_distance_m",
        "departure_speed_m_s",
        "search_angular_velocity_rad_s",
        "search_timeout_s",
        "cluster_min_detections",
        "cluster_group_gap_ratio",
        "center_tolerance_ratio",
        "center_confirm_frames",
        "center_kp_rad_s",
        "center_max_angular_velocity_rad_s",
        "center_error_filter_alpha",
        "center_reverse_deadband_ratio",
        "center_reverse_confirm_frames",
        "approach_speed_m_s",
        "gripper_open_distance_mm",
        "breakup_speed_m_s",
        "breakup_distance_m",
        "gripper_open_retreat_distance_m",
        "retreat_speed_m_s",
        "retreat_distance_m",
        "scan_green_angular_velocity_rad_s",
        "green_confirm_frames",
        "target_loss_timeout_ms",
        "motion_phase_timeout_s",
        "post_breakup_retreat_enabled",
    }
    _reject_unknown(breakup_raw, breakup_keys, "motion.cluster_breakup")
    breakup_enabled = breakup_raw.get("enabled", False)
    if not isinstance(breakup_enabled, bool):
        raise ValueError("motion.cluster_breakup.enabled must be a boolean.")

    def breakup_float(name: str, default: float) -> float:
        return _finite_float(
            breakup_raw.get(name, default),
            f"motion.cluster_breakup.{name}",
            minimum=0.001,
        )

    def breakup_signed_angular(name: str, default: float) -> float:
        return _signed_angular_velocity(
            breakup_raw.get(name, default),
            f"motion.cluster_breakup.{name}",
        )

    center_tolerance_ratio = breakup_float("center_tolerance_ratio", 0.08)
    if center_tolerance_ratio > 1.0:
        raise ValueError(
            "motion.cluster_breakup.center_tolerance_ratio must be <= 1.0."
        )
    cluster_group_gap_ratio = _finite_float(
        breakup_raw.get("cluster_group_gap_ratio", 0.10),
        "motion.cluster_breakup.cluster_group_gap_ratio",
        minimum=0.0,
    )
    if cluster_group_gap_ratio > 1.0:
        raise ValueError(
            "motion.cluster_breakup.cluster_group_gap_ratio must be <= 1.0."
        )
    cluster_breakup = ClusterBreakupRuntimeConfig(
        enabled=breakup_enabled,
        departure_distance_m=breakup_float("departure_distance_m", 0.55),
        departure_speed_m_s=breakup_float("departure_speed_m_s", 0.15),
        search_angular_velocity_rad_s=breakup_signed_angular(
            "search_angular_velocity_rad_s", 0.45
        ),
        search_timeout_s=breakup_float("search_timeout_s", 12.0),
        cluster_min_detections=_positive_int(
            breakup_raw.get("cluster_min_detections", 2),
            "motion.cluster_breakup.cluster_min_detections",
        ),
        cluster_group_gap_ratio=cluster_group_gap_ratio,
        center_tolerance_ratio=center_tolerance_ratio,
        center_confirm_frames=_positive_int(
            breakup_raw.get("center_confirm_frames", 3),
            "motion.cluster_breakup.center_confirm_frames",
        ),
        center_kp_rad_s=breakup_float("center_kp_rad_s", 1.2),
        center_max_angular_velocity_rad_s=breakup_float(
            "center_max_angular_velocity_rad_s", 0.55
        ),
        center_error_filter_alpha=breakup_float(
            "center_error_filter_alpha", 0.35
        ),
        center_reverse_deadband_ratio=_finite_float(
            breakup_raw.get("center_reverse_deadband_ratio", 0.03),
            "motion.cluster_breakup.center_reverse_deadband_ratio",
            minimum=0.0,
        ),
        center_reverse_confirm_frames=_positive_int(
            breakup_raw.get("center_reverse_confirm_frames", 2),
            "motion.cluster_breakup.center_reverse_confirm_frames",
        ),
        approach_speed_m_s=breakup_float("approach_speed_m_s", 0.12),
        gripper_open_distance_mm=breakup_float(
            "gripper_open_distance_mm", 260.0
        ),
        breakup_speed_m_s=breakup_float("breakup_speed_m_s", 0.25),
        breakup_distance_m=breakup_float("breakup_distance_m", 0.25),
        gripper_open_retreat_distance_m=breakup_float(
            "gripper_open_retreat_distance_m", 0.10
        ),
        retreat_speed_m_s=breakup_float("retreat_speed_m_s", 0.10),
        retreat_distance_m=breakup_float("retreat_distance_m", 0.10),
        scan_green_angular_velocity_rad_s=breakup_signed_angular(
            "scan_green_angular_velocity_rad_s", 0.35
        ),
        green_confirm_frames=_positive_int(
            breakup_raw.get("green_confirm_frames", 2),
            "motion.cluster_breakup.green_confirm_frames",
        ),
        target_loss_timeout_ms=breakup_float(
            "target_loss_timeout_ms", 500.0
        ),
        motion_phase_timeout_s=breakup_float("motion_phase_timeout_s", 10.0),
        post_breakup_retreat_enabled=breakup_raw.get(
            "post_breakup_retreat_enabled", True
        ),
    )
    max_wheel_velocity_m_s = _finite_float(
        motion_raw.get("max_wheel_velocity_m_s", 0.30),
        "motion.max_wheel_velocity_m_s",
        minimum=0.001,
    )
    min_wheel_velocity_m_s = _finite_float(
        motion_raw.get("min_wheel_velocity_m_s", 0.02),
        "motion.min_wheel_velocity_m_s",
        minimum=0.001,
    )
    if min_wheel_velocity_m_s > max_wheel_velocity_m_s:
        raise ValueError(
            "motion.min_wheel_velocity_m_s must not exceed "
            "motion.max_wheel_velocity_m_s, got "
            f"{min_wheel_velocity_m_s!r} > {max_wheel_velocity_m_s!r}."
        )
    action_raw = _mapping(motion_raw.get("action_profile", {}), "motion.action_profile")
    _reject_unknown(action_raw, {item.name for item in fields(RelativeActionProfile)} - {
        "linear_deceleration_m_s2", "angular_deceleration_rad_s2",
    }, "motion.action_profile")
    action_profile = RelativeActionProfile(**action_raw)
    motion = MotionRuntimeConfig(
        action_profile=action_profile,
        enabled=motion_enabled,
        wheel_track_m=wheel_track_m,
        max_linear_velocity_m_s=_finite_float(
            motion_raw.get("max_linear_velocity_m_s", 0.25),
            "motion.max_linear_velocity_m_s",
            minimum=0.001,
        ),
        max_angular_velocity_rad_s=_finite_float(
            motion_raw.get("max_angular_velocity_rad_s", 1.0),
            "motion.max_angular_velocity_rad_s",
            minimum=0.001,
        ),
        max_wheel_velocity_m_s=max_wheel_velocity_m_s,
        max_linear_acceleration_m_s2=_finite_float(
            motion_raw.get("max_linear_acceleration_m_s2", 0.50),
            "motion.max_linear_acceleration_m_s2",
            minimum=0.001,
        ),
        max_linear_deceleration_m_s2=_finite_float(
            motion_raw.get("max_linear_deceleration_m_s2", 0.50),
            "motion.max_linear_deceleration_m_s2",
            minimum=0.001,
        ),
        max_angular_acceleration_rad_s2=_finite_float(
            motion_raw.get("max_angular_acceleration_rad_s2", 4.0),
            "motion.max_angular_acceleration_rad_s2",
            minimum=0.001,
        ),
        max_angular_deceleration_rad_s2=_finite_float(
            motion_raw.get("max_angular_deceleration_rad_s2", 4.0),
            "motion.max_angular_deceleration_rad_s2",
            minimum=0.001,
        ),
        min_wheel_velocity_m_s=min_wheel_velocity_m_s,
        left_wheel_speed_weight=_finite_float(
            motion_raw.get("left_wheel_speed_weight", 1.0),
            "motion.left_wheel_speed_weight",
            minimum=0.001,
        ),
        right_wheel_speed_weight=_finite_float(
            motion_raw.get("right_wheel_speed_weight", 1.0),
            "motion.right_wheel_speed_weight",
            minimum=0.001,
        ),
        max_remote_command_valid_for_ms=max_remote_validity,
        synchronization_timeout_s=synchronization_timeout_s,
        stall_guard_enabled=stall_guard_enabled,
        stall_guard_timeout_ms=stall_guard_timeout_ms,
        stall_guard_min_command_speed_m_s=stall_guard_min_command_speed_m_s,
        stall_guard_stationary_encoder_delta_count=(
            stall_guard_stationary_encoder_delta_count
        ),
        gripper=gripper,
        odometry=odometry,
        cluster_breakup=cluster_breakup,
    )
    if cluster_breakup.enabled:
        if not motion.enabled or not motion.gripper.enabled or not odometry.enabled:
            raise ValueError(
                "Enabled motion.cluster_breakup requires motion, gripper and "
                "odometry to be enabled."
            )
        for name in (
            "departure_speed_m_s",
            "approach_speed_m_s",
            "breakup_speed_m_s",
            "retreat_speed_m_s",
        ):
            if getattr(cluster_breakup, name) > motion.max_linear_velocity_m_s:
                raise ValueError(
                    f"motion.cluster_breakup.{name} exceeds "
                    "motion.max_linear_velocity_m_s."
                )
        for name in (
            "search_angular_velocity_rad_s",
            "center_max_angular_velocity_rad_s",
            "scan_green_angular_velocity_rad_s",
        ):
            if getattr(cluster_breakup, name) > motion.max_angular_velocity_rad_s:
                raise ValueError(
                    f"motion.cluster_breakup.{name} exceeds "
                    "motion.max_angular_velocity_rad_s."
                )

    match_raw = _mapping(
        root.get("match", {}),
        "match",
    )
    match_keys = {
        "raw_inference_enabled",
        "full_frame_undistort_backend",
        "twist_enabled",
        "gate_clearance",
        "d3_delivery",
        "start_area",
        "start_poses",
        "breakup_safe_zone_start_margin_mm",
        "breakup_min_penetration_mm",
        "breakup_retreat_clearance_mm",
        "breakup_push_margin_mm",
        "breakup_braking_margin_mm",
        "breakup_deceleration_m_s2",
        "breakup_max_attempts",
        "breakup_confirmation_frames",
        "breakup_no_plan_reobserve_ms",

        "robot_footprint_radius_mm",
        "safety_margin_mm",
        "safe_zone_path_margin_mm",
        "enabled",
        "startup_turn_angle_rad",
        "startup_turn_angular_velocity_rad_s",
        "startup_turn_settle_time_s",
        "startup_forward_distance_m",
        "startup_forward_speed_m_s",
        "startup_forward_settle_time_s",
        "startup_straight_pid_kp_rad_s_per_m_s",
        "startup_straight_pid_ki_rad_s_per_m",
        "startup_straight_pid_kd_rad_s_per_m_s2",
        "startup_straight_pid_integral_limit",
        "startup_straight_pid_deadband_m_s",
        "startup_straight_pid_max_angular_velocity_rad_s",
        "opening_actions",
        "cluster_search_angular_velocity_rad_s",
        "cluster_search_empty_angular_velocity_rad_s",
        "cluster_search_sweep_angle_rad",
        "cluster_min_detections",
        "cluster_group_ground_mm",
        "cluster_breakup_standoff_mm",
        "cluster_approach_speed_m_s",
        "cluster_align_tolerance_rad",
        "cluster_align_hold_ms",
        "cluster_align_kp_rad_s",
        "cluster_align_max_angular_velocity_rad_s",
        "cluster_relocate_distance_m",
        "cluster_relocate_speed_m_s",
        "opportunistic_single_green_enabled",
        "opportunistic_single_green_clearance_mm",
        "grasp_load_violation_checks_enabled",
        "near_supply_inventory_enabled",
        "supply_entry_overload_enabled",
        "suspend_near_cargo_recovery_en_route",
        "near_detection_max_wheel_speed_m_s",
        "half_clamp_illegal_retreat_distance_m",
        "half_clamp_blue_sweep_threshold_mm",
        "misgrasp_recheck_distance_m",
        "misgrasp_recheck_speed_m_s",
        "misgrasp_backup_distance_m",
        "misgrasp_backup_speed_m_s",
        "misgrasp_breakup_forward_distance_m",
        "misgrasp_breakup_forward_speed_m_s",
        "misgrasp_breakup_backward_distance_m",
        "misgrasp_breakup_backward_speed_m_s",
        "misgrasp_breakup_max_heading_change_rad",
        "breakup_forward_distance_m",
        "breakup_contact_push_distance_mm",
        "breakup_forward_speed_m_s",
        "breakup_backward_distance_m",
        "breakup_max_linear_acceleration_m_s2",
        "breakup_max_linear_deceleration_m_s2",
        "breakup_max_angular_acceleration_rad_s2",
        "breakup_max_angular_deceleration_rad_s2",
        "close_gripper_spin_angular_velocity_rad_s",
        "spin_angle_rad",
        "green_supply_total",
        "black_core_total",
        "orange_injured_total",
        "blue_danger_total",
        "green_path_half_width_mm",
        "green_max_age_ms",
        "safe_zone_target_overlap_min_ratio",
        "safe_zone_opponent_target_exclusion_enabled",
        "green_align_hold_ms",
        "green_alignment_tolerance_mm",
        "orange_alignment_tolerance_mm",
        "green_alignment_hysteresis_mm",
        "grasp_task_timeout_ms",
        "green_alignment_timeout_ms",
        "green_alignment_stable_frames",
        "green_alignment_kp_rad_s",
        "green_alignment_max_angular_velocity_rad_s",
        "green_alignment_min_wheel_velocity_m_s",
        "pickup_cruise_speed_scale",
        "pickup_terminal_speed_gain_s_inv",
        "green_approach_speed_m_s",
        "transport_rotate_angular_velocity_rad_s",
        "safe_zone_key_search_angular_velocity_rad_s",
        "safe_zone_bbox_turn_max_angular_velocity_rad_s",
        "safe_zone_bbox_edge_margin_px",
        "safe_zone_keypoint_reobserve_timeout_s",
        "safe_zone_calibration_attempt_timeout_s",
        "safe_zone_calibration_confirmation_frames",
        "safe_zone_opponent_relocalization_enabled",
        "safe_zone_keypoint_reverse_speed_m_s",
        "safe_zone_keypoint_reverse_max_distance_m",
        "transport_align_tolerance_mm",
        "transport_d2_tolerance_mm",
        "safe_zone_grab_to_d1_speed_m_s",
        "safe_zone_d1_to_d2_speed_m_s",
        "safe_zone_d2_to_final_speed_m_s",
        "safe_zone_d2_to_final_duration_s",
        "safe_zone_d2_to_final_keep_closed",
        "safe_zone_d2_to_final_open_delay_s",
        "safe_zone_orange_d2_to_final_speed_m_s",
        "safe_zone_d2_to_final_braking_distance_reduction_mm",
        "safe_zone_orange_d2_to_final_braking_distance_reduction_mm",
        "safe_zone_d2_to_final_max_linear_acceleration_m_s2",
        "safe_zone_d2_to_final_max_linear_deceleration_m_s2",
        "safe_zone_d2_to_final_max_angular_acceleration_rad_s2",
        "safe_zone_d2_to_final_max_angular_deceleration_rad_s2",
        "breakup_settle_time_s",
        "action_settle_time_s",
        "breakup_field_half_extent_mm",
        "breakup_gripper_offset_mm",
        "safe_zone_fallback_target_field_mm",
        "safe_zone_injured_target_field_mm",
        "safe_zone_d1_fallback_x_mm",
        "safe_zone_d1_injured_x_mm",
        "safe_zone_fallback_heading_tolerance_rad",
        "safe_zone_fallback_heading_kp_rad_s",
        "safe_zone_fallback_max_angular_velocity_rad_s",
        "safe_zone_calibration_min_offset_mm",
        "safe_zone_calibration_start_offset_mm",
        "safe_zone_open_offset_mm",
        "safe_zone_d2_to_final_braking_overrun_mm",
        "safe_zone_orange_d2_to_final_braking_overrun_mm",
        "safe_zone_calibration_stop_speed_threshold_m_s",
        "safe_zone_calibration_stop_confirm_time_s",
        "safe_zone_exit_distance_m",
        "required_transports",
        "return_backup_speed_m_s",
        "nb_opening_actions",
        "nb_opening_gripper_after_action",
        "nb_opening_gripper_left_deg",
        "nb_opening_gripper_right_deg",
        "nb_opening_turn_tolerance_rad",
        "nb_opening_distance_tolerance_m",
        "nb_opening_settle_time_s",
        "nb_opening_turn_timeout_s",
        "nb_opening_heading_tolerance_rad",
    }
    match_keys.add("collision_recovery")
    _reject_unknown(match_raw, match_keys, "match")
    collision_raw = _mapping(match_raw.get("collision_recovery", {}), "match.collision_recovery")
    _reject_unknown(collision_raw, {f.name for f in fields(CollisionRecoveryConfig)}, "match.collision_recovery")
    match_enabled = match_raw.get("enabled", False)
    if not isinstance(match_enabled, bool):
        raise ValueError("match.enabled must be a boolean.")
    match_start_area = _positive_int(
        match_raw.get("start_area", 2),
        "match.start_area",
    )
    if match_start_area not in {1, 2, 3, 4}:
        raise ValueError(
            "match.start_area must be one of 1, 2, 3 or 4, "
            f"got {match_start_area!r}."
        )

    def parse_start_poses() -> tuple[MatchStartPoseConfig, ...]:
        raw_poses = match_raw.get("start_poses")
        if raw_poses is None:
            if match_enabled:
                raise ValueError(
                    "Enabled match requires match.start_poses for areas 1, 2, 3 and 4."
                )
            return ()
        poses = _mapping(raw_poses, "match.start_poses")
        if set(poses) != {"1", "2", "3", "4"}:
            raise ValueError(
                "match.start_poses must define exactly string keys '1', '2', '3' and '4'."
            )
        parsed: list[MatchStartPoseConfig] = []
        for area in range(1, 5):
            location = f"match.start_poses.{area}"
            raw_pose = _mapping(poses[str(area)], location)
            _reject_unknown(
                raw_pose,
                {
                    "x_mm",
                    "y_mm",
                    "heading_deg",
                    "position_uncertainty_mm",
                    "heading_uncertainty_deg",
                    "confidence",
                },
                location,
            )
            confidence = _threshold(
                _required(raw_pose, "confidence", location),
                f"{location}.confidence",
            )
            if confidence > 1.0:
                raise ValueError(f"{location}.confidence must be <= 1.")
            parsed.append(
                MatchStartPoseConfig(
                    area=area,
                    pose=FieldPose2D(
                        FieldPoint(
                            _finite_float(
                                _required(raw_pose, "x_mm", location),
                                f"{location}.x_mm",
                                minimum=-float("inf"),
                            ),
                            _finite_float(
                                _required(raw_pose, "y_mm", location),
                                f"{location}.y_mm",
                                minimum=-float("inf"),
                            ),
                        ),
                        math.radians(
                            _finite_float(
                                _required(raw_pose, "heading_deg", location),
                                f"{location}.heading_deg",
                                minimum=-float("inf"),
                            )
                        ),
                    ),
                    position_uncertainty_mm=_finite_float(
                        _required(raw_pose, "position_uncertainty_mm", location),
                        f"{location}.position_uncertainty_mm",
                        minimum=0.001,
                    ),
                    heading_uncertainty_rad=math.radians(
                        _finite_float(
                            _required(raw_pose, "heading_uncertainty_deg", location),
                            f"{location}.heading_uncertainty_deg",
                            minimum=0.001,
                        )
                    ),
                    confidence=confidence,
                )
            )
        return tuple(parsed)

    match_start_poses = parse_start_poses()
    opportunistic_single_green_enabled = match_raw.get(
        "opportunistic_single_green_enabled", False
    )
    if not isinstance(opportunistic_single_green_enabled, bool):
        raise ValueError(
            "match.opportunistic_single_green_enabled must be "
            "a boolean."
        )

    def match_float(name: str, default: float) -> float:
        return _finite_float(
            match_raw.get(name, default),
            f"match.{name}",
            minimum=0.001,
        )

    def match_nonnegative_float(name: str, default: float) -> float:
        return _finite_float(
            match_raw.get(name, default),
            f"match.{name}",
            minimum=0.0,
        )

    def match_optional_positive_float(
        name: str,
    ) -> float | None:
        value = match_raw.get(name)
        if value is None:
            return None
        return _finite_float(
            value,
            f"match.{name}",
            minimum=0.001,
        )

    fallback_target_value = match_raw.get(
        "safe_zone_fallback_target_field_mm", [-165.0, 1440.0]
    )
    if (
        not isinstance(fallback_target_value, list)
        or len(fallback_target_value) != 2
    ):
        raise ValueError(
            "match.safe_zone_fallback_target_field_mm must be "
            "[x_mm, y_mm]."
        )
    fallback_target_field = FieldPoint(
        _finite_float(
            fallback_target_value[0],
            "match.safe_zone_fallback_target_field_mm[0]",
            minimum=-float("inf"),
        ),
        _finite_float(
            fallback_target_value[1],
            "match.safe_zone_fallback_target_field_mm[1]",
            minimum=-float("inf"),
        ),
    )
    injured_target_value = match_raw.get(
        "safe_zone_injured_target_field_mm", [165.0, 1440.0]
    )
    if not isinstance(injured_target_value, list) or len(injured_target_value) != 2:
        raise ValueError(
            "match.safe_zone_injured_target_field_mm must be [x_mm, y_mm]."
        )
    injured_target_field = FieldPoint(
        _finite_float(
            injured_target_value[0],
            "match.safe_zone_injured_target_field_mm[0]",
            minimum=-float("inf"),
        ),
        _finite_float(
            injured_target_value[1],
            "match.safe_zone_injured_target_field_mm[1]",
            minimum=-float("inf"),
        ),
    )

    def parse_opening_actions() -> tuple[MatchOpeningAction, ...] | None:
        if "opening_actions" not in match_raw:
            return None
        raw_actions = match_raw["opening_actions"]
        if not isinstance(raw_actions, list) or not raw_actions:
            raise ValueError(
                "match.opening_actions must be a non-empty list."
            )
        actions: list[MatchOpeningAction] = []
        for index, raw_action in enumerate(raw_actions, start=1):
            location = f"match.opening_actions[{index - 1}]"
            action = _mapping(raw_action, location)
            action_type = _required(action, "type", location)
            if action_type == "turn":
                _reject_unknown(
                    action,
                    {"type", "angle_rad", "angular_velocity_rad_s", "settle_time_s"},
                    location,
                )
                actions.append(
                    MatchOpeningTurn(
                        _finite_float(
                            _required(action, "angle_rad", location),
                            f"{location}.angle_rad",
                            minimum=-float("inf"),
                        ),
                        _finite_float(
                            _required(action, "angular_velocity_rad_s", location),
                            f"{location}.angular_velocity_rad_s",
                            minimum=0.001,
                        ),
                        action.get("settle_time_s"),
                    )
                )
            elif action_type == "straight":
                _reject_unknown(
                    action,
                    {"type", "distance_m", "speed_m_s", "settle_time_s"},
                    location,
                )
                actions.append(
                    MatchOpeningStraight(
                        _finite_float(
                            _required(action, "distance_m", location),
                            f"{location}.distance_m",
                            minimum=-float("inf"),
                        ),
                        _finite_float(
                            _required(action, "speed_m_s", location),
                            f"{location}.speed_m_s",
                            minimum=0.001,
                        ),
                        action.get("settle_time_s"),
                    )
                )
            else:
                raise ValueError(
                    f"{location}.type must be 'turn' or 'straight', "
                    f"got {action_type!r}."
                )
        return tuple(actions)

    def parse_nb_opening_actions() -> tuple[NBOpeningAction, ...]:
        if "nb_opening_actions" not in match_raw:
            return _DEFAULT_NB_OPENING_ACTIONS
        raw_actions = match_raw["nb_opening_actions"]
        if not isinstance(raw_actions, list) or not raw_actions:
            raise ValueError(
                "match.nb_opening_actions must be a non-empty list."
            )
        actions: list[NBOpeningAction] = []
        for index, raw_action in enumerate(raw_actions, start=1):
            location = f"match.nb_opening_actions[{index - 1}]"
            action = _mapping(raw_action, location)
            action_type = _required(action, "type", location)
            if action_type == "turn":
                _reject_unknown(
                    action,
                    {"type", "angle_rad", "angular_velocity_rad_s", "pivot_wheel", "exit_speed_m_s"},
                    location,
                )
                angle = _finite_float(
                    _required(action, "angle_rad", location),
                    f"{location}.angle_rad",
                    minimum=-float("inf"),
                )
                speed = _finite_float(
                    _required(action, "angular_velocity_rad_s", location),
                    f"{location}.angular_velocity_rad_s",
                    minimum=0.001,
                )
                actions.append(NBOpeningTurn(
                    angle, speed, action.get("pivot_wheel"), action.get("exit_speed_m_s", 0.0),
                ))
            elif action_type == "wheel_turn":
                _reject_unknown(
                    action,
                    {
                        "type", "angle_rad", "right_wheel_speed_m_s",
                        "left_wheel_hold_speed_m_s", "left_wheel_final_speed_m_s",
                        "left_transition_acceleration_m_s2", "post_turn_distance_m",
                    },
                    location,
                )
                actions.append(NBOpeningWheelTurn(
                    _finite_float(_required(action, "angle_rad", location), f"{location}.angle_rad", minimum=0.001),
                    _finite_float(_required(action, "right_wheel_speed_m_s", location), f"{location}.right_wheel_speed_m_s", minimum=0.001),
                    _finite_float(_required(action, "left_wheel_hold_speed_m_s", location), f"{location}.left_wheel_hold_speed_m_s", minimum=0.001),
                    _finite_float(_required(action, "left_wheel_final_speed_m_s", location), f"{location}.left_wheel_final_speed_m_s", minimum=0.001),
                    _finite_float(_required(action, "left_transition_acceleration_m_s2", location), f"{location}.left_transition_acceleration_m_s2", minimum=0.001),
                    _finite_float(_required(action, "post_turn_distance_m", location), f"{location}.post_turn_distance_m", minimum=0.001),
                ))
            elif action_type == "straight":
                _reject_unknown(
                    action,
                    {"type", "distance_m", "speed_m_s", "settle_time_s"},
                    location,
                )
                distance = _finite_float(
                    _required(action, "distance_m", location),
                    f"{location}.distance_m",
                    minimum=-float("inf"),
                )
                speed = _finite_float(
                    _required(action, "speed_m_s", location),
                    f"{location}.speed_m_s",
                    minimum=0.001,
                )
                actions.append(NBOpeningStraight(distance, speed, action.get("settle_time_s")))
            else:
                raise ValueError(
                    f"{location}.type must be 'turn', 'wheel_turn' or 'straight', "
                    f"got {action_type!r}."
                )
        return tuple(actions)

    opening_actions = parse_opening_actions()
    nb_opening_actions = parse_nb_opening_actions()
    gripper_after_action_raw = match_raw.get(
        "nb_opening_gripper_after_action", 2
    )
    nb_opening_gripper_after_action = (
        None
        if gripper_after_action_raw is None
        else _positive_int(
            gripper_after_action_raw,
            "match.nb_opening_gripper_after_action",
        )
    )

    d3_raw = dict(_mapping(match_raw.get("d3_delivery", {}), "match.d3_delivery"))
    d3_point_fields = {"red_material_point_field", "red_material_dogleg_point_field"}
    _reject_unknown(d3_raw, {item.name for item in fields(D3DeliveryConfig)} - d3_point_fields
                    | {f"{name}_mm" for name in d3_point_fields}, "match.d3_delivery")
    for name in sorted(d3_point_fields):
        key = f"{name}_mm"
        if name == "red_material_dogleg_point_field" and key not in d3_raw:
            continue
        point = d3_raw.pop(key, [-630.0, 1310.0])
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(f"match.d3_delivery.{key} must be [x_mm, y_mm], got {point!r}.")
        d3_raw[name] = FieldPoint(*(
            _finite_float(value, f"match.d3_delivery.{key}[{index}]",
                          minimum=-float("inf")) for index, value in enumerate(point)
        ))
    for key in ("red_material_trigger_x_range_mm", "red_injured_trigger_x_range_mm"):
        if key in d3_raw:
            bounds = d3_raw[key]
            if not isinstance(bounds, list):
                raise ValueError(f"match.d3_delivery.{key} must be [min_x_mm, max_x_mm], got {bounds!r}.")
            d3_raw[key] = tuple(bounds)
    gate_raw = _mapping(match_raw.get("gate_clearance", {}), "match.gate_clearance")
    _reject_unknown(gate_raw, {item.name for item in fields(GateClearanceConfig)}, "match.gate_clearance")
    green_alignment_tolerance_mm = match_float(
        "green_alignment_tolerance_mm", 10.0
    )
    orange_alignment_tolerance_mm = match_float(
        "orange_alignment_tolerance_mm", green_alignment_tolerance_mm
    )
    match = MatchRuntimeConfig(
        collision_recovery=CollisionRecoveryConfig(**collision_raw),
        twist_enabled=match_raw.get("twist_enabled", False),
        gate_clearance=GateClearanceConfig(**gate_raw),
        d3_delivery=D3DeliveryConfig(**d3_raw),
        start_area=match_start_area,
        start_poses=match_start_poses,
        breakup_safe_zone_start_margin_mm=match_nonnegative_float("breakup_safe_zone_start_margin_mm", 200.0),
        breakup_min_penetration_mm=match_float("breakup_min_penetration_mm", 10.0),
        breakup_retreat_clearance_mm=match_float("breakup_retreat_clearance_mm", 10.0),
        breakup_push_margin_mm=match_float("breakup_push_margin_mm", 30.0),
        breakup_braking_margin_mm=match_float("breakup_braking_margin_mm", 20.0),
        breakup_deceleration_m_s2=match_float("breakup_deceleration_m_s2", 0.8),
        breakup_max_attempts=_positive_int(match_raw.get("breakup_max_attempts", 2), "match.breakup_max_attempts"),
        breakup_confirmation_frames=_positive_int(
            match_raw.get("breakup_confirmation_frames", 3),
            "match.breakup_confirmation_frames",
        ),
        breakup_no_plan_reobserve_ms=match_float(
            "breakup_no_plan_reobserve_ms", 1_000.0
        ),
        robot_footprint_radius_mm=match_float("robot_footprint_radius_mm", 160.0),
        safety_margin_mm=match_float("safety_margin_mm", 80.0),
        safe_zone_path_margin_mm=match_raw.get("safe_zone_path_margin_mm"),
        enabled=match_enabled,
        startup_turn_angle_rad=match_float(
            "startup_turn_angle_rad", math.radians(45.0)
        ),
        startup_turn_angular_velocity_rad_s=_signed_angular_velocity(
            match_raw.get("startup_turn_angular_velocity_rad_s", -0.30),
            "match.startup_turn_angular_velocity_rad_s",
        ),
        startup_turn_settle_time_s=match_float(
            "startup_turn_settle_time_s", 0.5
        ),
        startup_forward_distance_m=match_float(
            "startup_forward_distance_m", 1.2
        ),
        startup_forward_speed_m_s=match_float(
            "startup_forward_speed_m_s", 0.12
        ),
        startup_forward_settle_time_s=match_float(
            "startup_forward_settle_time_s", 0.5
        ),
        startup_straight_pid_kp_rad_s_per_m_s=match_nonnegative_float(
            "startup_straight_pid_kp_rad_s_per_m_s", 0.0
        ),
        startup_straight_pid_ki_rad_s_per_m=match_nonnegative_float(
            "startup_straight_pid_ki_rad_s_per_m", 0.0
        ),
        startup_straight_pid_kd_rad_s_per_m_s2=match_nonnegative_float(
            "startup_straight_pid_kd_rad_s_per_m_s2", 0.0
        ),
        startup_straight_pid_integral_limit=match_float(
            "startup_straight_pid_integral_limit", 0.10
        ),
        startup_straight_pid_deadband_m_s=match_nonnegative_float(
            "startup_straight_pid_deadband_m_s", 0.0
        ),
        startup_straight_pid_max_angular_velocity_rad_s=match_float(
            "startup_straight_pid_max_angular_velocity_rad_s", 0.12
        ),
        opening_actions=opening_actions,
        cluster_search_angular_velocity_rad_s=_signed_angular_velocity(
            match_raw.get("cluster_search_angular_velocity_rad_s", -0.30),
            "match.cluster_search_angular_velocity_rad_s",
        ),
        cluster_search_empty_angular_velocity_rad_s=_signed_angular_velocity(
            match_raw.get("cluster_search_empty_angular_velocity_rad_s", -0.45),
            "match.cluster_search_empty_angular_velocity_rad_s",
        ),
        cluster_search_sweep_angle_rad=match_float(
            "cluster_search_sweep_angle_rad", 2.0 * math.pi
        ),
        cluster_min_detections=_positive_int(
            match_raw.get("cluster_min_detections", 2),
            "match.cluster_min_detections",
        ),
        cluster_group_ground_mm=match_float(
            "cluster_group_ground_mm", 250.0
        ),
        cluster_breakup_standoff_mm=match_float(
            "cluster_breakup_standoff_mm", 260.0
        ),
        cluster_approach_speed_m_s=match_float(
            "cluster_approach_speed_m_s", 0.12
        ),
        cluster_align_tolerance_rad=match_float(
            "cluster_align_tolerance_rad", 0.10
        ),
        cluster_align_hold_ms=match_float(
            "cluster_align_hold_ms", 500.0
        ),
        cluster_align_kp_rad_s=match_float(
            "cluster_align_kp_rad_s", 1.0
        ),
        cluster_align_max_angular_velocity_rad_s=match_float(
            "cluster_align_max_angular_velocity_rad_s", 0.35
        ),
        cluster_relocate_distance_m=match_float(
            "cluster_relocate_distance_m", 0.30
        ),
        cluster_relocate_speed_m_s=match_float(
            "cluster_relocate_speed_m_s", 0.10
        ),
        opportunistic_single_green_enabled=opportunistic_single_green_enabled,
        raw_inference_enabled=match_raw.get("raw_inference_enabled", False),
        full_frame_undistort_backend=_string(
            match_raw.get("full_frame_undistort_backend", "opencv"),
            "match.full_frame_undistort_backend",
        ),
        grasp_load_violation_checks_enabled=match_raw.get("grasp_load_violation_checks_enabled", True),
        near_supply_inventory_enabled=match_raw.get("near_supply_inventory_enabled", True),
        supply_entry_overload_enabled=match_raw.get("supply_entry_overload_enabled", False),
        suspend_near_cargo_recovery_en_route=match_raw.get("suspend_near_cargo_recovery_en_route", True),
        near_detection_max_wheel_speed_m_s=match_nonnegative_float("near_detection_max_wheel_speed_m_s", 0.02),
        half_clamp_illegal_retreat_distance_m=match_float("half_clamp_illegal_retreat_distance_m", 0.06),
        half_clamp_blue_sweep_threshold_mm=match_nonnegative_float("half_clamp_blue_sweep_threshold_mm", 38.3),
        opportunistic_single_green_clearance_mm=match_float(
            "opportunistic_single_green_clearance_mm", 120.0
        ),
        misgrasp_recheck_distance_m=match_float("misgrasp_recheck_distance_m", 0.06),
        misgrasp_recheck_speed_m_s=match_float("misgrasp_recheck_speed_m_s", 0.10),
        misgrasp_backup_distance_m=match_float("misgrasp_backup_distance_m", 0.25),
        misgrasp_backup_speed_m_s=match_float("misgrasp_backup_speed_m_s", 0.08),
        misgrasp_breakup_forward_distance_m=match_float("misgrasp_breakup_forward_distance_m", 0.30),
        misgrasp_breakup_forward_speed_m_s=match_float("misgrasp_breakup_forward_speed_m_s", 0.40),
        misgrasp_breakup_backward_distance_m=match_float("misgrasp_breakup_backward_distance_m", 0.08),
        misgrasp_breakup_backward_speed_m_s=match_float("misgrasp_breakup_backward_speed_m_s", 0.08),
        misgrasp_breakup_max_heading_change_rad=match_float("misgrasp_breakup_max_heading_change_rad", math.radians(30.0)),
        breakup_forward_distance_m=match_float(
            "breakup_forward_distance_m", 0.5
        ),
        breakup_contact_push_distance_mm=match_nonnegative_float("breakup_contact_push_distance_mm", 0.0),
        breakup_forward_speed_m_s=match_float(
            "breakup_forward_speed_m_s", 0.40
        ),
        breakup_backward_distance_m=match_float("breakup_backward_distance_m", 0.20),
        breakup_max_linear_acceleration_m_s2=match_optional_positive_float(
            "breakup_max_linear_acceleration_m_s2"
        ),
        breakup_max_linear_deceleration_m_s2=match_optional_positive_float(
            "breakup_max_linear_deceleration_m_s2"
        ),
        breakup_max_angular_acceleration_rad_s2=match_optional_positive_float(
            "breakup_max_angular_acceleration_rad_s2"
        ),
        breakup_max_angular_deceleration_rad_s2=match_optional_positive_float(
            "breakup_max_angular_deceleration_rad_s2"
        ),
        close_gripper_spin_angular_velocity_rad_s=_signed_angular_velocity(
            match_raw.get("close_gripper_spin_angular_velocity_rad_s", -0.30),
            "match.close_gripper_spin_angular_velocity_rad_s",
        ),
        spin_angle_rad=match_float("spin_angle_rad", 2.0 * math.pi),
        green_supply_total=_nonnegative_int(match_raw.get("green_supply_total", 8), "match.green_supply_total"),
        black_core_total=_nonnegative_int(match_raw.get("black_core_total", 4), "match.black_core_total"),
        orange_injured_total=_nonnegative_int(match_raw.get("orange_injured_total", 4), "match.orange_injured_total"),
        blue_danger_total=_nonnegative_int(match_raw.get("blue_danger_total", 4), "match.blue_danger_total"),
        green_path_half_width_mm=match_float(
            "green_path_half_width_mm", 50.0
        ),
        green_max_age_ms=match_float("green_max_age_ms", 500.0),
        safe_zone_target_overlap_min_ratio=match_float("safe_zone_target_overlap_min_ratio", 0.60),
        safe_zone_opponent_target_exclusion_enabled=match_raw.get(
            "safe_zone_opponent_target_exclusion_enabled", True
        ),
        green_align_hold_ms=match_float("green_align_hold_ms", 500.0),
        green_alignment_tolerance_mm=green_alignment_tolerance_mm,
        orange_alignment_tolerance_mm=orange_alignment_tolerance_mm,
        green_alignment_hysteresis_mm=match_float(
            "green_alignment_hysteresis_mm", 5.0
        ),
        grasp_task_timeout_ms=match_float("grasp_task_timeout_ms", 20_000.0),
        green_alignment_timeout_ms=match_float(
            "green_alignment_timeout_ms", 8_000.0
        ),
        green_alignment_stable_frames=_positive_int(
            match_raw.get("green_alignment_stable_frames", 3),
            "match.green_alignment_stable_frames",
        ),
        green_alignment_kp_rad_s=match_float(
            "green_alignment_kp_rad_s", 1.0
        ),
        green_alignment_max_angular_velocity_rad_s=match_float(
            "green_alignment_max_angular_velocity_rad_s", 0.35
        ),
        green_alignment_min_wheel_velocity_m_s=match_float(
            "green_alignment_min_wheel_velocity_m_s", 0.01
        ),
        pickup_cruise_speed_scale=match_float("pickup_cruise_speed_scale", 1.0),
        pickup_terminal_speed_gain_s_inv=match_float(
            "pickup_terminal_speed_gain_s_inv", 1.0
        ),
        green_approach_speed_m_s=match_float(
            "green_approach_speed_m_s", 0.08
        ),
        transport_rotate_angular_velocity_rad_s=match_float(
            "transport_rotate_angular_velocity_rad_s", 0.30
        ),
        safe_zone_key_search_angular_velocity_rad_s=match_float(
            "safe_zone_key_search_angular_velocity_rad_s", 0.45
        ),
        safe_zone_bbox_turn_max_angular_velocity_rad_s=match_float(
            "safe_zone_bbox_turn_max_angular_velocity_rad_s", 0.25
        ),
        safe_zone_bbox_edge_margin_px=match_nonnegative_float(
            "safe_zone_bbox_edge_margin_px", 2.0
        ),
        safe_zone_keypoint_reobserve_timeout_s=match_float(
            "safe_zone_keypoint_reobserve_timeout_s", 0.80
        ),
        safe_zone_opponent_relocalization_enabled=match_raw.get(
            "safe_zone_opponent_relocalization_enabled", False
        ),
        safe_zone_calibration_confirmation_frames=_positive_int(
            match_raw.get("safe_zone_calibration_confirmation_frames", 1),
            "match.safe_zone_calibration_confirmation_frames",
        ),
        safe_zone_calibration_attempt_timeout_s=match_float(
            "safe_zone_calibration_attempt_timeout_s", 6.0
        ),
        safe_zone_keypoint_reverse_speed_m_s=match_float(
            "safe_zone_keypoint_reverse_speed_m_s", 0.08
        ),
        safe_zone_keypoint_reverse_max_distance_m=match_float(
            "safe_zone_keypoint_reverse_max_distance_m", 0.10
        ),
        transport_d2_tolerance_mm=match_float("transport_d2_tolerance_mm", 20.0),
        noncontact_distance_tolerance_m=match_float("noncontact_distance_tolerance_m", 0.02),
        noncontact_heading_tolerance_rad=match_float("noncontact_heading_tolerance_rad", 0.03),
        transport_align_tolerance_mm=match_float(
            "transport_align_tolerance_mm", 30.0
        ),
        safe_zone_grab_to_d1_speed_m_s=match_float(
            "safe_zone_grab_to_d1_speed_m_s", 0.08
        ),
        safe_zone_d1_to_d2_speed_m_s=match_float(
            "safe_zone_d1_to_d2_speed_m_s", 0.08
        ),
        safe_zone_d2_to_final_speed_m_s=match_float(
            "safe_zone_d2_to_final_speed_m_s", 0.08
        ),
        safe_zone_d2_to_final_duration_s=match_float(
            "safe_zone_d2_to_final_duration_s", 1.1
        ),
        safe_zone_d2_to_final_keep_closed=match_raw.get(
            "safe_zone_d2_to_final_keep_closed", False
        ),
        safe_zone_d2_to_final_open_delay_s=match_nonnegative_float(
            "safe_zone_d2_to_final_open_delay_s", 0.0
        ),
        safe_zone_orange_d2_to_final_speed_m_s=match_float(
            "safe_zone_orange_d2_to_final_speed_m_s", 0.08
        ),
        safe_zone_d2_to_final_braking_distance_reduction_mm=_finite_float(
            match_raw.get("safe_zone_d2_to_final_braking_distance_reduction_mm", 0.0),
            "match.safe_zone_d2_to_final_braking_distance_reduction_mm",
            minimum=0.0,
        ),
        safe_zone_orange_d2_to_final_braking_distance_reduction_mm=(
            None if match_raw.get("safe_zone_orange_d2_to_final_braking_distance_reduction_mm") is None
            else match_nonnegative_float("safe_zone_orange_d2_to_final_braking_distance_reduction_mm", 0.0)
        ),
        safe_zone_d2_to_final_max_linear_acceleration_m_s2=match_optional_positive_float(
            "safe_zone_d2_to_final_max_linear_acceleration_m_s2"
        ),
        safe_zone_d2_to_final_max_linear_deceleration_m_s2=match_optional_positive_float(
            "safe_zone_d2_to_final_max_linear_deceleration_m_s2"
        ),
        safe_zone_d2_to_final_max_angular_acceleration_rad_s2=match_optional_positive_float(
            "safe_zone_d2_to_final_max_angular_acceleration_rad_s2"
        ),
        safe_zone_d2_to_final_max_angular_deceleration_rad_s2=match_optional_positive_float(
            "safe_zone_d2_to_final_max_angular_deceleration_rad_s2"
        ),
        breakup_settle_time_s=match_float(
            "breakup_settle_time_s", 0.5
        ),
        action_settle_time_s=match_nonnegative_float(
            "action_settle_time_s", 0.0
        ),
        breakup_field_half_extent_mm=match_float(
            "breakup_field_half_extent_mm", 1500.0
        ),
        breakup_gripper_offset_mm=match_float(
            "breakup_gripper_offset_mm", 200.0
        ),
        safe_zone_fallback_target_field=fallback_target_field,
        safe_zone_injured_target_field=injured_target_field,
        safe_zone_d1_fallback_x_mm=_finite_float(
            match_raw.get("safe_zone_d1_fallback_x_mm", -fallback_target_field.x),
            "match.safe_zone_d1_fallback_x_mm", minimum=-float("inf"),
        ),
        safe_zone_d1_injured_x_mm=_finite_float(
            match_raw.get("safe_zone_d1_injured_x_mm", -injured_target_field.x),
            "match.safe_zone_d1_injured_x_mm", minimum=-float("inf"),
        ),
        safe_zone_fallback_heading_tolerance_rad=match_float(
            "safe_zone_fallback_heading_tolerance_rad", 0.20
        ),
        safe_zone_fallback_heading_kp_rad_s=match_float(
            "safe_zone_fallback_heading_kp_rad_s", 1.0
        ),
        safe_zone_fallback_max_angular_velocity_rad_s=match_float(
            "safe_zone_fallback_max_angular_velocity_rad_s", 0.30
        ),
        safe_zone_calibration_min_offset_mm=match_float(
            "safe_zone_calibration_min_offset_mm", 300.0
        ),
        safe_zone_calibration_start_offset_mm=match_float(
            "safe_zone_calibration_start_offset_mm", 500.0
        ),
        safe_zone_open_offset_mm=match_float(
            "safe_zone_open_offset_mm", 137.0
        ),
        safe_zone_d2_to_final_braking_overrun_mm=_finite_float(
            match_raw.get("safe_zone_d2_to_final_braking_overrun_mm", 0.0),
            "match.safe_zone_d2_to_final_braking_overrun_mm",
            minimum=0.0,
        ),
        safe_zone_orange_d2_to_final_braking_overrun_mm=_finite_float(
            match_raw.get(
                "safe_zone_orange_d2_to_final_braking_overrun_mm", 0.0
            ),
            "match.safe_zone_orange_d2_to_final_braking_overrun_mm",
            minimum=0.0,
        ),
        safe_zone_calibration_stop_speed_threshold_m_s=match_float(
            "safe_zone_calibration_stop_speed_threshold_m_s", 0.02
        ),
        safe_zone_calibration_stop_confirm_time_s=match_float(
            "safe_zone_calibration_stop_confirm_time_s", 0.03
        ),
        safe_zone_exit_distance_m=match_float(
            "safe_zone_exit_distance_m", 0.30
        ),
        required_transports=_positive_int(
            match_raw.get("required_transports", 4),
            "match.required_transports",
        ),
        return_backup_speed_m_s=match_float(
            "return_backup_speed_m_s", 0.08
        ),
        nb_opening_actions=nb_opening_actions,
        nb_opening_gripper_after_action=nb_opening_gripper_after_action,
        nb_opening_gripper_left_deg=match_float("nb_opening_gripper_left_deg", 50.0),
        nb_opening_gripper_right_deg=match_float("nb_opening_gripper_right_deg", 130.0),
        nb_opening_turn_tolerance_rad=match_float(
            "nb_opening_turn_tolerance_rad", 0.08
        ),
        nb_opening_distance_tolerance_m=match_float(
            "nb_opening_distance_tolerance_m", 0.03
        ),
        nb_opening_settle_time_s=match_nonnegative_float(
            "nb_opening_settle_time_s", 0.30
        ),
        nb_opening_turn_timeout_s=match_float("nb_opening_turn_timeout_s", 8.0),
        nb_opening_heading_tolerance_rad=match_float(
            "nb_opening_heading_tolerance_rad", 0.03
        ),
    )
    if match.enabled:
        if match.opening_actions is not None:
            for index, action in enumerate(match.opening_actions, start=1):
                if isinstance(action, MatchOpeningTurn):
                    if action.angular_velocity_rad_s > motion.max_angular_velocity_rad_s:
                        raise ValueError(
                            f"match.opening_actions[{index - 1}] angular speed "
                            "exceeds motion.max_angular_velocity_rad_s."
                        )
                    wheel_speed = (
                        action.angular_velocity_rad_s
                        * motion.wheel_track_m
                        / 2.0
                        * max(
                            motion.left_wheel_speed_weight,
                            motion.right_wheel_speed_weight,
                        )
                    )
                else:
                    if action.speed_m_s > motion.max_linear_velocity_m_s:
                        raise ValueError(
                            f"match.opening_actions[{index - 1}] linear speed "
                            "exceeds motion.max_linear_velocity_m_s."
                        )
                    wheel_speed = action.speed_m_s * max(
                        motion.left_wheel_speed_weight,
                        motion.right_wheel_speed_weight,
                    )
                if wheel_speed > motion.max_wheel_velocity_m_s:
                    raise ValueError(
                        f"match.opening_actions[{index - 1}] requires wheel speed "
                        f"{wheel_speed:g} m/s, above motion.max_wheel_velocity_m_s."
                    )
        for index, action in enumerate(match.nb_opening_actions, start=1):
            if isinstance(action, NBOpeningTurn):
                if action.angular_velocity_rad_s > motion.max_angular_velocity_rad_s:
                    raise ValueError(
                        f"match.nb_opening_actions[{index - 1}] angular speed "
                        "exceeds motion.max_angular_velocity_rad_s."
                    )
                wheel_speed = (
                    action.angular_velocity_rad_s
                    * motion.wheel_track_m
                    / (1.0 if action.pivot_wheel else 2.0)
                    * max(
                        motion.left_wheel_speed_weight,
                        motion.right_wheel_speed_weight,
                    )
                )
                if action.pivot_wheel:
                    if action.angular_velocity_rad_s * motion.wheel_track_m / 2.0 > motion.max_linear_velocity_m_s:
                        raise ValueError("Pivot linear speed exceeds motion.max_linear_velocity_m_s.")
                    if action.exit_speed_m_s > action.angular_velocity_rad_s * motion.wheel_track_m:
                        raise ValueError("Pivot exit_speed_m_s exceeds right-wheel cruise speed.")
                    if action.exit_speed_m_s > motion.max_linear_velocity_m_s:
                        raise ValueError("Pivot exit_speed_m_s exceeds motion.max_linear_velocity_m_s.")
            elif isinstance(action, NBOpeningWheelTurn):
                wheel_speed = max(
                    action.right_wheel_speed_m_s,
                    action.left_wheel_final_speed_m_s,
                    action.left_wheel_hold_speed_m_s,
                )
                turn_rate = (
                    action.right_wheel_speed_m_s
                    - action.left_wheel_hold_speed_m_s
                ) / motion.wheel_track_m
                if turn_rate > motion.max_angular_velocity_rad_s:
                    raise ValueError(
                        f"match.nb_opening_actions[{index - 1}] wheel-turn angular "
                        f"speed {turn_rate:g} rad/s exceeds motion.max_angular_velocity_rad_s."
                    )
            else:
                if action.speed_m_s > motion.max_linear_velocity_m_s:
                    raise ValueError(
                        f"match.nb_opening_actions[{index - 1}] linear speed "
                        "exceeds motion.max_linear_velocity_m_s."
                    )
                wheel_speed = action.speed_m_s * max(
                    motion.left_wheel_speed_weight,
                    motion.right_wheel_speed_weight,
                )
            if wheel_speed > motion.max_wheel_velocity_m_s:
                raise ValueError(
                    f"match.nb_opening_actions[{index - 1}] requires wheel speed "
                    f"{wheel_speed:g} m/s, above motion.max_wheel_velocity_m_s."
                )
        for name in ("green_approach_speed_m_s", "safe_zone_grab_to_d1_speed_m_s"):
            scaled = getattr(match, name) * match.pickup_cruise_speed_scale
            if scaled > min(motion.max_linear_velocity_m_s, motion.max_wheel_velocity_m_s):
                raise ValueError(f"match.{name} scaled speed {scaled!r} exceeds motion limits.")
        for name in (
            "startup_forward_speed_m_s",
            "breakup_forward_speed_m_s",
            "cluster_approach_speed_m_s",
            "cluster_relocate_speed_m_s",
            "green_approach_speed_m_s",
            "safe_zone_grab_to_d1_speed_m_s",
            "safe_zone_d1_to_d2_speed_m_s",
            "safe_zone_d2_to_final_speed_m_s",
            "safe_zone_orange_d2_to_final_speed_m_s",
        ):
            if getattr(match, name) > motion.max_linear_velocity_m_s:
                raise ValueError(
                    f"match.{name} exceeds "
                    "motion.max_linear_velocity_m_s."
                )
        for name in (
            "startup_turn_angular_velocity_rad_s",
            "cluster_search_angular_velocity_rad_s",
            "cluster_search_empty_angular_velocity_rad_s",
            "close_gripper_spin_angular_velocity_rad_s",
            "startup_straight_pid_max_angular_velocity_rad_s",
            "cluster_align_max_angular_velocity_rad_s",
            "green_alignment_max_angular_velocity_rad_s",
            "transport_rotate_angular_velocity_rad_s",
            "safe_zone_key_search_angular_velocity_rad_s",
            "safe_zone_bbox_turn_max_angular_velocity_rad_s",
            "safe_zone_fallback_max_angular_velocity_rad_s",
        ):
            if abs(getattr(match, name)) > motion.max_angular_velocity_rad_s:
                raise ValueError(
                    f"match.{name} exceeds "
                    "motion.max_angular_velocity_rad_s."
                )

    green_grab_raw = _mapping(root.get("green_grab", {}), "green_grab")
    _reject_unknown(
        green_grab_raw,
        {
            "enabled",
            "search_angular_velocity_rad_s",
            "approach_speed_m_s",
            "align_tolerance_ratio",
            "align_kp_rad_s",
            "align_max_angular_velocity_rad_s",
            "engage_bottom_fraction",
            "confirm_frames",
            "target_loss_timeout_ms",
        },
        "green_grab",
    )
    green_grab_enabled = green_grab_raw.get("enabled", False)
    if not isinstance(green_grab_enabled, bool):
        raise ValueError("green_grab.enabled must be a boolean.")

    def green_grab_float(name: str, default: float) -> float:
        return _finite_float(
            green_grab_raw.get(name, default),
            f"green_grab.{name}",
            minimum=0.001,
        )

    green_grab = GreenGrabRuntimeConfig(
        enabled=green_grab_enabled,
        search_angular_velocity_rad_s=_signed_angular_velocity(
            green_grab_raw.get("search_angular_velocity_rad_s", 0.30),
            "green_grab.search_angular_velocity_rad_s",
        ),
        approach_speed_m_s=green_grab_float("approach_speed_m_s", 0.08),
        align_tolerance_ratio=green_grab_float("align_tolerance_ratio", 0.06),
        align_kp_rad_s=green_grab_float("align_kp_rad_s", 1.2),
        align_max_angular_velocity_rad_s=green_grab_float(
            "align_max_angular_velocity_rad_s", 0.35
        ),
        engage_bottom_fraction=green_grab_float(
            "engage_bottom_fraction", 0.85
        ),
        confirm_frames=_positive_int(
            green_grab_raw.get("confirm_frames", 3),
            "green_grab.confirm_frames",
        ),
        target_loss_timeout_ms=green_grab_float(
            "target_loss_timeout_ms", 500.0
        ),
    )
    if green_grab.enabled:
        if green_grab.approach_speed_m_s > motion.max_linear_velocity_m_s:
            raise ValueError(
                "green_grab.approach_speed_m_s exceeds "
                "motion.max_linear_velocity_m_s."
            )
        for name in (
            "search_angular_velocity_rad_s",
            "align_max_angular_velocity_rad_s",
        ):
            if getattr(green_grab, name) > motion.max_angular_velocity_rad_s:
                raise ValueError(
                    f"green_grab.{name} exceeds "
                    "motion.max_angular_velocity_rad_s."
                )

    tracking_raw = _mapping(
        root.get("tracking", {}),
        "tracking",
    )
    _reject_unknown(
        tracking_raw,
        {
            "confirmation_hits",
            "max_association_ground_mm",
            "min_association_iou",
            "max_coast_ms",
            "confidence_decay_per_second",
            "min_confidence",
        },
        "tracking",
    )
    tracking = TrackingConfig(
        confirmation_hits=_positive_int(
            tracking_raw.get("confirmation_hits", 2),
            "tracking.confirmation_hits",
        ),
        max_association_ground_mm=_finite_float(
            tracking_raw.get("max_association_ground_mm", 250.0),
            "tracking.max_association_ground_mm",
            minimum=0.001,
        ),
        min_association_iou=_threshold(
            tracking_raw.get("min_association_iou", 0.10),
            "tracking.min_association_iou",
        ),
        max_coast_ms=_finite_float(
            tracking_raw.get("max_coast_ms", 600.0),
            "tracking.max_coast_ms",
            minimum=0.001,
        ),
        confidence_decay_per_second=_finite_float(
            tracking_raw.get("confidence_decay_per_second", 0.8),
            "tracking.confidence_decay_per_second",
            minimum=0.001,
        ),
        min_confidence=_threshold(
            tracking_raw.get("min_confidence", 0.15),
            "tracking.min_confidence",
        ),
    )

    world_raw = _mapping(root.get("world", {}), "world")
    _reject_unknown(
        world_raw,
        {
            "max_visual_age_ms",
            "opponent_max_age_ms",
            "danger_confirm_threshold",
            "danger_suspect_threshold",
            "team_color",
            "static_map",
        },
        "world",
    )
    world_model = WorldModelConfig(
        max_visual_age_ms=_finite_float(
            world_raw.get("max_visual_age_ms", 250.0),
            "world.max_visual_age_ms",
            minimum=0.001,
        ),
        opponent_max_age_ms=_finite_float(
            world_raw.get("opponent_max_age_ms", 500.0),
            "world.opponent_max_age_ms",
            minimum=0.001,
        ),
        danger_confirm_threshold=_threshold(
            world_raw.get("danger_confirm_threshold", 0.60),
            "world.danger_confirm_threshold",
        ),
        danger_suspect_threshold=_threshold(
            world_raw.get("danger_suspect_threshold", 0.15),
            "world.danger_suspect_threshold",
        ),
    )
    try:
        team_color = TeamColor(
            _string(world_raw.get("team_color", "unknown"), "world.team_color")
        )
    except ValueError as exc:
        raise ValueError(
            "world.team_color must be red, blue or unknown."
        ) from exc

    static_map_raw = _mapping(world_raw.get("static_map", {}), "world.static_map")
    _reject_unknown(
        static_map_raw,
        {"center_cross", "safe_zone_landmarks", "regions"},
        "world.static_map",
    )
    default_map = default_static_field_map()
    center_raw = _mapping(
        static_map_raw.get("center_cross", {}),
        "world.static_map.center_cross",
    )
    _reject_unknown(
        center_raw,
        {"intersection_field_mm", "terminals"},
        "world.static_map.center_cross",
    )
    intersection_value = center_raw.get("intersection_field_mm", [0.0, 0.0])
    if not isinstance(intersection_value, list) or len(intersection_value) != 2:
        raise ValueError(
            "world.static_map.center_cross.intersection_field_mm must be "
            "[x_mm, y_mm]."
        )
    intersection_field = FieldPoint(
        _finite_float(
            intersection_value[0],
            "world.static_map.center_cross.intersection_field_mm[0]",
            minimum=-float("inf"),
        ),
        _finite_float(
            intersection_value[1],
            "world.static_map.center_cross.intersection_field_mm[1]",
            minimum=-float("inf"),
        ),
    )
    default_terminals = {
        item.ray.value: item.kind.value
        for item in default_map.center_cross.terminals
    }
    terminals_raw = _mapping(
        center_raw.get("terminals", default_terminals),
        "world.static_map.center_cross.terminals",
    )
    expected_rays = {ray.value for ray in CenterCrossRay}
    if set(terminals_raw) != expected_rays:
        raise ValueError(
            "world.static_map.center_cross.terminals keys must exactly be "
            f"{sorted(expected_rays)!r}."
        )
    terminals: list[CenterCrossTerminal] = []
    for ray in CenterCrossRay:
        location = f"world.static_map.center_cross.terminals.{ray.value}"
        try:
            terminal_kind = CenterLineTerminalKind(
                _string(terminals_raw[ray.value], location)
            )
        except ValueError as exc:
            raise ValueError(
                f"{location} must be red_safe_zone, blue_safe_zone, "
                "plain_boundary or unknown."
            ) from exc
        terminals.append(CenterCrossTerminal(ray, terminal_kind))
    center_cross_map = StaticCenterCross(
        intersection_field=intersection_field,
        terminals=tuple(terminals),
    )

    safe_landmarks_value = static_map_raw.get("safe_zone_landmarks", [])
    if not isinstance(safe_landmarks_value, list):
        raise ValueError("world.static_map.safe_zone_landmarks must be a list.")
    safe_zone_landmarks: list[StaticSafeZoneLandmarks] = []

    def parse_field_point(value: object, location: str) -> FieldPoint:
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"{location} must be [x_mm, y_mm].")
        return FieldPoint(
            _finite_float(value[0], f"{location}[0]", minimum=-float("inf")),
            _finite_float(value[1], f"{location}[1]", minimum=-float("inf")),
        )

    for index, value in enumerate(safe_landmarks_value):
        location = f"world.static_map.safe_zone_landmarks[{index}]"
        item = _mapping(value, location)
        _reject_unknown(
            item,
            {"color", "ground_anchor_field_mm", "near_field_corners_mm", "measured", "usable"},
            location,
        )
        try:
            color = TeamColor(_string(_required(item, "color", location), f"{location}.color"))
        except ValueError as exc:
            raise ValueError(f"{location}.color must be red or blue.") from exc
        corners = _required(item, "near_field_corners_mm", location)
        if not isinstance(corners, list) or len(corners) != 2:
            raise ValueError(f"{location}.near_field_corners_mm must contain two points.")
        measured = _required(item, "measured", location)
        usable = _required(item, "usable", location)
        if not isinstance(measured, bool) or not isinstance(usable, bool):
            raise ValueError(f"{location}.measured and usable must be booleans.")
        safe_zone_landmarks.append(StaticSafeZoneLandmarks(
            color,
            parse_field_point(_required(item, "ground_anchor_field_mm", location), f"{location}.ground_anchor_field_mm"),
            parse_field_point(corners[0], f"{location}.near_field_corners_mm[0]"),
            parse_field_point(corners[1], f"{location}.near_field_corners_mm[1]"),
            measured,
            usable,
        ))

    regions_value = static_map_raw.get("regions", [])
    if not isinstance(regions_value, list):
        raise ValueError("world.static_map.regions must be a list.")
    physical_regions: list[PhysicalStaticRegion] = []
    for index, value in enumerate(regions_value):
        location = f"world.static_map.regions[{index}]"
        region_raw = _mapping(value, location)
        _reject_unknown(
            region_raw,
            {"region_id", "kind", "polygon_field_mm"},
            location,
        )
        try:
            kind = PhysicalRegionKind(
                _string(
                    _required(region_raw, "kind", location),
                    f"{location}.kind",
                )
            )
        except ValueError as exc:
            raise ValueError(
                f"{location}.kind must be field, red_material, red_injured, "
                "blue_material, blue_injured or start_zone."
            ) from exc
        polygon_value = _required(
            region_raw,
            "polygon_field_mm",
            location,
        )
        if not isinstance(polygon_value, list):
            raise ValueError(f"{location}.polygon_field_mm must be a list.")
        polygon: list[FieldPoint] = []
        for point_index, point_value in enumerate(polygon_value):
            point_location = (
                f"{location}.polygon_field_mm[{point_index}]"
            )
            if not isinstance(point_value, list) or len(point_value) != 2:
                raise ValueError(f"{point_location} must be [x_mm, y_mm].")
            polygon.append(
                FieldPoint(
                    _finite_float(
                        point_value[0],
                        f"{point_location}[0]",
                        minimum=-float("inf"),
                    ),
                    _finite_float(
                        point_value[1],
                        f"{point_location}[1]",
                        minimum=-float("inf"),
                    ),
                )
            )
        physical_regions.append(
            PhysicalStaticRegion(
                region_id=_string(
                    _required(region_raw, "region_id", location),
                    f"{location}.region_id",
                ),
                kind=kind,
                polygon_field=tuple(polygon),
            )
        )
    world = WorldRuntimeConfig(
        world_model,
        team_color,
        StaticFieldMap(
            center_cross_map,
            tuple(physical_regions),
            tuple(safe_zone_landmarks),
        ),
    )

    mission_raw = _mapping(
        root.get("mission", {}),
        "mission",
    )
    _reject_unknown(
        mission_raw,
        {
            "match_duration_s",
            "no_motion_timeout_s",
            "opponent_contact_timeout_s",
            "target_priority",
        },
        "mission",
    )
    priority_value = mission_raw.get(
        "target_priority",
        ["orange_injured", "black_core", "green_supply"],
    )
    if not isinstance(priority_value, list):
        raise ValueError("mission.target_priority must be a list.")
    try:
        target_priority = tuple(
            TargetClass(
                _string(
                    value,
                    f"mission.target_priority[{index}]",
                )
            )
            for index, value in enumerate(priority_value)
        )
    except ValueError as exc:
        raise ValueError(
            "mission.target_priority values must be green_supply, "
            "black_core or orange_injured."
        ) from exc
    mission = MissionConfig(
        match_duration_s=_finite_float(
            mission_raw.get("match_duration_s", 180.0),
            "mission.match_duration_s",
            minimum=0.001,
        ),
        no_motion_timeout_s=_finite_float(
            mission_raw.get("no_motion_timeout_s", 15.0),
            "mission.no_motion_timeout_s",
            minimum=0.001,
        ),
        opponent_contact_timeout_s=_finite_float(
            mission_raw.get("opponent_contact_timeout_s", 10.0),
            "mission.opponent_contact_timeout_s",
            minimum=0.001,
        ),
        target_priority=target_priority,
    )

    perception_overrides = _mapping(
        root.get("perception", {}),
        "perception",
    )
    perception_raw = _merge_defaults(
        _perception_defaults(),
        perception_overrides,
    )
    _reject_unknown(
        perception_raw,
        {
            "detection_threshold",
            "k0_threshold",
            "main_gripper_exclusion_polygon_normalized",
            "center_cross_refinement",
            "safe_zone_color",
            "color_classifier",
            "target_ground_geometry",
        },
        "perception",
    )
    detection_threshold = _threshold(
        _required(
            perception_raw,
            "detection_threshold",
            "perception",
        ),
        "perception.detection_threshold",
    )
    exclusion_location = "perception.main_gripper_exclusion_polygon_normalized"
    exclusion_raw = perception_raw["main_gripper_exclusion_polygon_normalized"]
    if not isinstance(exclusion_raw, list) or (exclusion_raw and len(exclusion_raw) < 3):
        raise ValueError(f"{exclusion_location} must be an empty list or at least 3 vertices, got {exclusion_raw!r}.")
    exclusion_polygon: list[tuple[float, float]] = []
    for index, vertex in enumerate(exclusion_raw):
        location = f"{exclusion_location}[{index}]"
        if not isinstance(vertex, list) or len(vertex) != 2:
            raise ValueError(f"{location} must be [u, v], got {vertex!r}.")
        u = _threshold(vertex[0], f"{location}.u")
        v = _threshold(vertex[1], f"{location}.v")
        if u > 1.0 or v > 1.0:
            raise ValueError(f"{location} must be normalized to [0, 1], got {vertex!r}.")
        exclusion_polygon.append((u, v))
    k0_threshold = _threshold(
        _required(perception_raw, "k0_threshold", "perception"),
        "perception.k0_threshold",
    )
    for location, value in (
        ("perception.detection_threshold", detection_threshold),
        ("perception.k0_threshold", k0_threshold),
    ):
        if value > 1.0:
            raise ValueError(f"{location} must be <= 1.0.")

    cross_refinement_raw = _mapping(
        perception_raw["center_cross_refinement"],
        "perception.center_cross_refinement",
    )
    _reject_unknown(
        cross_refinement_raw,
        {
            "enabled", "canny_low", "canny_high", "hough_threshold",
            "min_line_length_px", "max_line_gap_px",
            "max_intersection_distance_px", "min_axis_angle_deg",
        },
        "perception.center_cross_refinement",
    )
    refinement_enabled = cross_refinement_raw["enabled"]
    if not isinstance(refinement_enabled, bool):
        raise ValueError("perception.center_cross_refinement.enabled must be a boolean.")
    canny_low = _nonnegative_int(cross_refinement_raw["canny_low"], "perception.center_cross_refinement.canny_low")
    canny_high = _positive_int(cross_refinement_raw["canny_high"], "perception.center_cross_refinement.canny_high")
    if canny_low >= canny_high or canny_high > 255:
        raise ValueError("center-cross Canny thresholds must satisfy 0 <= low < high <= 255.")
    center_cross_refinement = CenterCrossRefinementConfig(
        enabled=refinement_enabled,
        canny_low=canny_low,
        canny_high=canny_high,
        hough_threshold=_positive_int(cross_refinement_raw["hough_threshold"], "perception.center_cross_refinement.hough_threshold"),
        min_line_length_px=_finite_float(cross_refinement_raw["min_line_length_px"], "perception.center_cross_refinement.min_line_length_px", minimum=0.001),
        max_line_gap_px=_finite_float(cross_refinement_raw["max_line_gap_px"], "perception.center_cross_refinement.max_line_gap_px", minimum=0.0),
        max_intersection_distance_px=_finite_float(cross_refinement_raw["max_intersection_distance_px"], "perception.center_cross_refinement.max_intersection_distance_px", minimum=0.001),
        min_axis_angle_deg=_finite_float(cross_refinement_raw["min_axis_angle_deg"], "perception.center_cross_refinement.min_axis_angle_deg", minimum=0.001),
    )
    if center_cross_refinement.min_axis_angle_deg > 90.0:
        raise ValueError("perception.center_cross_refinement.min_axis_angle_deg must be <= 90.")

    safe_color_raw = _mapping(perception_raw["safe_zone_color"], "perception.safe_zone_color")
    _reject_unknown(safe_color_raw, {
        "enabled", "red_hsv_ranges", "blue_hsv_ranges", "min_fraction", "min_margin",
        "fence_purple_hsv_ranges", "fence_purple_min_fraction",
        "fence_near_side_width_fraction", "fence_near_side_height_fraction",
    }, "perception.safe_zone_color")
    safe_color_enabled = safe_color_raw["enabled"]
    if not isinstance(safe_color_enabled, bool):
        raise ValueError("perception.safe_zone_color.enabled must be a boolean.")

    def parse_safe_ranges(name: str) -> tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...]:
        values = safe_color_raw[name]
        if not isinstance(values, list):
            raise ValueError(f"perception.safe_zone_color.{name} must be a list.")
        parsed = []
        for index, value in enumerate(values):
            item = _mapping(value, f"perception.safe_zone_color.{name}[{index}]")
            _reject_unknown(item, {"lower", "upper"}, f"perception.safe_zone_color.{name}[{index}]")
            hsv_range = HsvRange(
                _hsv_triplet(item.get("lower"), f"perception.safe_zone_color.{name}[{index}].lower"),
                _hsv_triplet(item.get("upper"), f"perception.safe_zone_color.{name}[{index}].upper"),
            )
            parsed.append((hsv_range.lower, hsv_range.upper))
        return tuple(parsed)

    red_safe_ranges = parse_safe_ranges("red_hsv_ranges")
    blue_safe_ranges = parse_safe_ranges("blue_hsv_ranges")
    fence_purple_ranges = parse_safe_ranges("fence_purple_hsv_ranges")
    if safe_color_enabled and (not red_safe_ranges or not blue_safe_ranges):
        raise ValueError("enabled safe-zone color classification requires red and blue HSV ranges.")
    safe_zone_color = SafeZoneColorConfig(
        enabled=safe_color_enabled,
        red_hsv_ranges=red_safe_ranges,
        blue_hsv_ranges=blue_safe_ranges,
        min_fraction=_threshold(safe_color_raw["min_fraction"], "perception.safe_zone_color.min_fraction"),
        min_margin=_threshold(safe_color_raw["min_margin"], "perception.safe_zone_color.min_margin"),
        fence_purple_hsv_ranges=fence_purple_ranges,
        fence_purple_min_fraction=_threshold(
            safe_color_raw["fence_purple_min_fraction"],
            "perception.safe_zone_color.fence_purple_min_fraction",
        ),
        fence_near_side_width_fraction=_threshold(
            safe_color_raw["fence_near_side_width_fraction"],
            "perception.safe_zone_color.fence_near_side_width_fraction",
        ),
        fence_near_side_height_fraction=_threshold(
            safe_color_raw["fence_near_side_height_fraction"],
            "perception.safe_zone_color.fence_near_side_height_fraction",
        ),
    )

    color_raw = _mapping(
        _required(
            perception_raw,
            "color_classifier",
            "perception",
        ),
        "perception.color_classifier",
    )
    _reject_unknown(
        color_raw,
        {
            "ranges",
            "min_color_fraction",
            "morphology_kernel_size",
            "open_iterations",
            "close_iterations",
            "min_component_area_fraction",
        },
        "perception.color_classifier",
    )
    ranges_raw = _mapping(
        _required(
            color_raw,
            "ranges",
            "perception.color_classifier",
        ),
        "perception.color_classifier.ranges",
    )
    expected_color_names = {
        target_class.value for target_class in COLOR_TARGET_CLASSES
    }
    if set(ranges_raw) != expected_color_names:
        raise ValueError(
            "perception.color_classifier.ranges keys must exactly be "
            f"{sorted(expected_color_names)!r}."
        )
    parsed_ranges: dict[TargetClass, tuple[HsvRange, ...]] = {}
    for target_class in COLOR_TARGET_CLASSES:
        range_values = ranges_raw[target_class.value]
        range_location = (
            "perception.color_classifier.ranges."
            f"{target_class.value}"
        )
        parsed_ranges[target_class] = _hsv_ranges(range_values, range_location)

    color_classifier = HsvColorClassifierConfig(
        green_supply=parsed_ranges[TargetClass.GREEN_SUPPLY],
        black_core=parsed_ranges[TargetClass.BLACK_CORE],
        orange_injured=parsed_ranges[TargetClass.ORANGE_INJURED],
        blue_danger=parsed_ranges[TargetClass.BLUE_DANGER],
        min_color_fraction=_threshold(
            _required(
                color_raw,
                "min_color_fraction",
                "perception.color_classifier",
            ),
            "perception.color_classifier.min_color_fraction",
        ),
        morphology_kernel_size=_positive_int(
            _required(
                color_raw,
                "morphology_kernel_size",
                "perception.color_classifier",
            ),
            "perception.color_classifier.morphology_kernel_size",
        ),
        open_iterations=_nonnegative_int(
            _required(
                color_raw,
                "open_iterations",
                "perception.color_classifier",
            ),
            "perception.color_classifier.open_iterations",
        ),
        close_iterations=_nonnegative_int(
            _required(
                color_raw,
                "close_iterations",
                "perception.color_classifier",
            ),
            "perception.color_classifier.close_iterations",
        ),
        min_component_area_fraction=_threshold(
            _required(
                color_raw,
                "min_component_area_fraction",
                "perception.color_classifier",
            ),
            "perception.color_classifier.min_component_area_fraction",
        ),
    )
    target_geometry_raw = _mapping(
        _required(
            perception_raw,
            "target_ground_geometry",
            "perception",
        ),
        "perception.target_ground_geometry",
    )
    _reject_unknown(
        target_geometry_raw,
        {"enabled", "objects", "fitting"},
        "perception.target_ground_geometry",
    )
    target_geometry_enabled = _required(
        target_geometry_raw,
        "enabled",
        "perception.target_ground_geometry",
    )
    if not isinstance(target_geometry_enabled, bool):
        raise ValueError(
            "perception.target_ground_geometry.enabled must be a boolean."
        )
    target_objects_raw = _mapping(
        _required(
            target_geometry_raw,
            "objects",
            "perception.target_ground_geometry",
        ),
        "perception.target_ground_geometry.objects",
    )
    expected_target_geometry_names = {
        item.value for item in COLOR_TARGET_CLASSES
    }
    if set(target_objects_raw) != expected_target_geometry_names:
        raise ValueError(
            "perception.target_ground_geometry.objects keys must exactly "
            f"be {sorted(expected_target_geometry_names)!r}."
        )
    target_geometries = {
        target_class: _target_geometry(
            target_objects_raw[target_class.value],
            "perception.target_ground_geometry.objects."
            f"{target_class.value}",
        )
        for target_class in COLOR_TARGET_CLASSES
    }
    target_fitting_raw = _mapping(
        _required(
            target_geometry_raw,
            "fitting",
            "perception.target_ground_geometry",
        ),
        "perception.target_ground_geometry.fitting",
    )
    target_fitting_names = {
        "coarse_center_step_mm",
        "coarse_yaw_step_deg",
        "refine_center_step_mm",
        "refine_center_radius_mm",
        "refine_top_candidates",
        "refine_yaw_step_deg",
        "refine_yaw_radius_deg",
        "search_radius_margin_mm",
        "silhouette_weight",
        "contour_weight",
        "contact_weight",
        "contour_distance_scale_px",
        "contact_distance_scale_px",
        "max_contact_residual_px",
        "ambiguity_score_delta",
        "max_center_uncertainty_mm",
        "min_fit_score",
        "min_silhouette_iou",
    }
    _reject_unknown(
        target_fitting_raw,
        target_fitting_names,
        "perception.target_ground_geometry.fitting",
    )
    target_ground_geometry = TargetGroundGeometryConfig(
        enabled=target_geometry_enabled,
        green_supply=target_geometries[TargetClass.GREEN_SUPPLY],
        black_core=target_geometries[TargetClass.BLACK_CORE],
        orange_injured=target_geometries[TargetClass.ORANGE_INJURED],
        blue_danger=target_geometries[TargetClass.BLUE_DANGER],
        coarse_center_step_mm=_finite_float(
            _required(
                target_fitting_raw,
                "coarse_center_step_mm",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "coarse_center_step_mm",
            minimum=0.001,
        ),
        coarse_yaw_step_deg=_finite_float(
            _required(
                target_fitting_raw,
                "coarse_yaw_step_deg",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "coarse_yaw_step_deg",
            minimum=0.001,
        ),
        refine_center_step_mm=_finite_float(
            _required(
                target_fitting_raw,
                "refine_center_step_mm",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "refine_center_step_mm",
            minimum=0.001,
        ),
        refine_center_radius_mm=_finite_float(
            _required(
                target_fitting_raw,
                "refine_center_radius_mm",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "refine_center_radius_mm",
            minimum=0.001,
        ),
        refine_top_candidates=_positive_int(
            _required(
                target_fitting_raw,
                "refine_top_candidates",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "refine_top_candidates",
        ),
        refine_yaw_step_deg=_finite_float(
            _required(
                target_fitting_raw,
                "refine_yaw_step_deg",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "refine_yaw_step_deg",
            minimum=0.001,
        ),
        refine_yaw_radius_deg=_finite_float(
            _required(
                target_fitting_raw,
                "refine_yaw_radius_deg",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "refine_yaw_radius_deg",
            minimum=0.001,
        ),
        search_radius_margin_mm=_finite_float(
            _required(
                target_fitting_raw,
                "search_radius_margin_mm",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "search_radius_margin_mm",
            minimum=0.001,
        ),
        silhouette_weight=_threshold(
            _required(
                target_fitting_raw,
                "silhouette_weight",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "silhouette_weight",
        ),
        contour_weight=_threshold(
            _required(
                target_fitting_raw,
                "contour_weight",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting.contour_weight",
        ),
        contact_weight=_threshold(
            _required(
                target_fitting_raw,
                "contact_weight",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting.contact_weight",
        ),
        contour_distance_scale_px=_finite_float(
            _required(
                target_fitting_raw,
                "contour_distance_scale_px",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "contour_distance_scale_px",
            minimum=0.001,
        ),
        contact_distance_scale_px=_finite_float(
            _required(
                target_fitting_raw,
                "contact_distance_scale_px",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "contact_distance_scale_px",
            minimum=0.001,
        ),
        max_contact_residual_px=_finite_float(
            _required(
                target_fitting_raw,
                "max_contact_residual_px",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "max_contact_residual_px",
            minimum=0.001,
        ),
        ambiguity_score_delta=_threshold(
            _required(
                target_fitting_raw,
                "ambiguity_score_delta",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "ambiguity_score_delta",
        ),
        max_center_uncertainty_mm=_finite_float(
            _required(
                target_fitting_raw,
                "max_center_uncertainty_mm",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "max_center_uncertainty_mm",
            minimum=0.001,
        ),
        min_fit_score=_threshold(
            _required(
                target_fitting_raw,
                "min_fit_score",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting.min_fit_score",
        ),
        min_silhouette_iou=_threshold(
            _required(
                target_fitting_raw,
                "min_silhouette_iou",
                "perception.target_ground_geometry.fitting",
            ),
            "perception.target_ground_geometry.fitting."
            "min_silhouette_iou",
        ),
    )
    perception = PerceptionConfig(
        detection_threshold=detection_threshold,
        k0_threshold=k0_threshold,
        color_classifier=color_classifier,
        target_ground_geometry=target_ground_geometry,
        center_cross_refinement=center_cross_refinement,
        safe_zone_color=safe_zone_color,
        main_gripper_exclusion_polygon_normalized=tuple(exclusion_polygon),
    )

    localization_overrides = _mapping(root.get("localization", {}), "localization")
    if match.enabled and "initial_pose" in _mapping(
        localization_overrides.get("fusion", {}), "localization.fusion"
    ):
        raise ValueError(
            "Enabled match uses match.start_poses; remove "
            "localization.fusion.initial_pose from YAML."
        )
    localization_raw = _merge_defaults(
        _localization_defaults(),
        localization_overrides,
    )
    _reject_unknown(
        localization_raw,
        {
            "enabled",
            "ray_min_forward_distance_mm",
            "ray_max_forward_distance_mm",
            "ray_max_lateral_distance_mm",
            "ray_angle_tolerance_deg",
            "min_anchor_confidence",
            "max_prior_heading_innovation_deg",
            "position_uncertainty_floor_mm",
            "heading_uncertainty_floor_deg",
            "static_landmarks",
            "safe_zone_corners",
            "fusion",
        },
        "localization",
    )
    localization_enabled = _required(localization_raw, "enabled", "localization")
    if not isinstance(localization_enabled, bool):
        raise ValueError("localization.enabled must be a boolean.")
    min_anchor_confidence = _threshold(
        _required(
            localization_raw,
            "min_anchor_confidence",
            "localization",
        ),
        "localization.min_anchor_confidence",
    )
    if min_anchor_confidence > 1.0:
        raise ValueError("localization.min_anchor_confidence must be <= 1.0.")
    center_cross_localization = CenterCrossLocalizerConfig(
        enabled=localization_enabled,
        ray_min_forward_distance_mm=_finite_float(
            _required(
                localization_raw,
                "ray_min_forward_distance_mm",
                "localization",
            ),
            "localization.ray_min_forward_distance_mm",
            minimum=0.0,
        ),
        ray_max_forward_distance_mm=_finite_float(
            _required(
                localization_raw,
                "ray_max_forward_distance_mm",
                "localization",
            ),
            "localization.ray_max_forward_distance_mm",
            minimum=0.001,
        ),
        ray_max_lateral_distance_mm=_finite_float(
            _required(
                localization_raw,
                "ray_max_lateral_distance_mm",
                "localization",
            ),
            "localization.ray_max_lateral_distance_mm",
            minimum=0.0,
        ),
        ray_angle_tolerance_deg=_finite_float(
            _required(
                localization_raw,
                "ray_angle_tolerance_deg",
                "localization",
            ),
            "localization.ray_angle_tolerance_deg",
            minimum=0.001,
        ),
        min_anchor_confidence=min_anchor_confidence,
        max_prior_heading_innovation_deg=_finite_float(
            _required(
                localization_raw,
                "max_prior_heading_innovation_deg",
                "localization",
            ),
            "localization.max_prior_heading_innovation_deg",
            minimum=0.001,
        ),
        position_uncertainty_floor_mm=_finite_float(
            _required(
                localization_raw,
                "position_uncertainty_floor_mm",
                "localization",
            ),
            "localization.position_uncertainty_floor_mm",
            minimum=0.001,
        ),
        heading_uncertainty_floor_deg=_finite_float(
            _required(
                localization_raw,
                "heading_uncertainty_floor_deg",
                "localization",
            ),
            "localization.heading_uncertainty_floor_deg",
            minimum=0.001,
        ),
    )
    static_landmarks_raw = _mapping(
        localization_raw["static_landmarks"],
        "localization.static_landmarks",
    )
    static_landmark_names = {
        "max_track_age_ms",
        "max_prior_position_uncertainty_mm",
        "max_prior_heading_uncertainty_deg",
        "cross_base_radius_mm",
        "safe_zone_base_margin_mm",
        "confirmation_hits",
        "max_confirmation_age_ms",
        "confirmation_ground_tolerance_mm",
        "confirmation_axis_tolerance_deg",
    }
    _reject_unknown(
        static_landmarks_raw,
        static_landmark_names,
        "localization.static_landmarks",
    )
    static_landmarks = StaticLandmarkTrackingConfig(
        max_track_age_ms=_finite_float(
            static_landmarks_raw["max_track_age_ms"],
            "localization.static_landmarks.max_track_age_ms",
            minimum=0.001,
        ),
        max_prior_position_uncertainty_mm=_finite_float(
            static_landmarks_raw["max_prior_position_uncertainty_mm"],
            "localization.static_landmarks.max_prior_position_uncertainty_mm",
            minimum=0.001,
        ),
        max_prior_heading_uncertainty_deg=_finite_float(
            static_landmarks_raw["max_prior_heading_uncertainty_deg"],
            "localization.static_landmarks.max_prior_heading_uncertainty_deg",
            minimum=0.001,
        ),
        cross_base_radius_mm=_finite_float(
            static_landmarks_raw["cross_base_radius_mm"],
            "localization.static_landmarks.cross_base_radius_mm",
            minimum=0.001,
        ),
        safe_zone_base_margin_mm=_finite_float(
            static_landmarks_raw["safe_zone_base_margin_mm"],
            "localization.static_landmarks.safe_zone_base_margin_mm",
            minimum=0.001,
        ),
        confirmation_hits=_positive_int(
            static_landmarks_raw["confirmation_hits"],
            "localization.static_landmarks.confirmation_hits",
        ),
        max_confirmation_age_ms=_finite_float(
            static_landmarks_raw["max_confirmation_age_ms"],
            "localization.static_landmarks.max_confirmation_age_ms",
            minimum=0.001,
        ),
        confirmation_ground_tolerance_mm=_finite_float(
            static_landmarks_raw["confirmation_ground_tolerance_mm"],
            "localization.static_landmarks.confirmation_ground_tolerance_mm",
            minimum=0.001,
        ),
        confirmation_axis_tolerance_deg=_finite_float(
            static_landmarks_raw["confirmation_axis_tolerance_deg"],
            "localization.static_landmarks.confirmation_axis_tolerance_deg",
            minimum=0.001,
        ),
    )
    safe_zone_corners_raw = _mapping(
        localization_raw["safe_zone_corners"],
        "localization.safe_zone_corners",
    )
    safe_zone_corner_names = {
        "max_observation_age_ms",
        "min_baseline_mm",
        "max_k0_corner_distance_error_mm",
        "max_fit_residual_mm",
        "position_uncertainty_floor_mm",
        "heading_uncertainty_floor_deg",
    }
    _reject_unknown(
        safe_zone_corners_raw,
        safe_zone_corner_names,
        "localization.safe_zone_corners",
    )
    safe_zone_corners = SafeZoneCornerLocalizerConfig(
        max_observation_age_ms=_finite_float(
            safe_zone_corners_raw["max_observation_age_ms"],
            "localization.safe_zone_corners.max_observation_age_ms",
            minimum=0.001,
        ),
        min_baseline_mm=_finite_float(
            safe_zone_corners_raw["min_baseline_mm"],
            "localization.safe_zone_corners.min_baseline_mm",
            minimum=0.001,
        ),
        max_k0_corner_distance_error_mm=_finite_float(
            safe_zone_corners_raw["max_k0_corner_distance_error_mm"],
            "localization.safe_zone_corners.max_k0_corner_distance_error_mm",
            minimum=0.001,
        ),
        max_fit_residual_mm=_finite_float(
            safe_zone_corners_raw["max_fit_residual_mm"],
            "localization.safe_zone_corners.max_fit_residual_mm",
            minimum=0.001,
        ),
        position_uncertainty_floor_mm=_finite_float(
            safe_zone_corners_raw["position_uncertainty_floor_mm"],
            "localization.safe_zone_corners.position_uncertainty_floor_mm",
            minimum=0.001,
        ),
        heading_uncertainty_floor_deg=_finite_float(
            safe_zone_corners_raw["heading_uncertainty_floor_deg"],
            "localization.safe_zone_corners.heading_uncertainty_floor_deg",
            minimum=0.001,
        ),
    )
    fusion_raw = _mapping(localization_raw["fusion"], "localization.fusion")
    _reject_unknown(
        fusion_raw,
        {
            "enabled",
            "initial_pose",
            "imu_calibration",
            "encoder_distance_noise_fraction",
            "encoder_heading_noise_std_deg",
            "gyro_noise_std_rad_s",
            "gyro_bias_random_walk_std_rad_s_per_sqrt_s",
            "stationary_gyro_noise_std_rad_s",
            "stationary_encoder_delta_count",
            "allow_wheel_only",
            "wheel_only_covariance_scale",
            "dropped_sample_covariance_scale",
            "max_interpolated_overrun_samples",
            "max_sample_interval_ms",
            "max_telemetry_age_ms",
            "max_encoder_speed_mm_s",
            "max_visual_alignment_error_ms",
            "visual_innovation_gate",
            "history_duration_ms",
            "max_tilt_deg",
            "impact_accel_threshold_mm_s2",
        },
        "localization.fusion",
    )
    fusion_enabled = _required(fusion_raw, "enabled", "localization.fusion")
    allow_wheel_only = _required(
        fusion_raw, "allow_wheel_only", "localization.fusion"
    )
    if not isinstance(fusion_enabled, bool) or not isinstance(allow_wheel_only, bool):
        raise ValueError(
            "localization.fusion enabled flags must be booleans."
        )
    initial_pose_raw = _mapping(
        _required(fusion_raw, "initial_pose", "localization.fusion"),
        "localization.fusion.initial_pose",
    )
    _reject_unknown(
        initial_pose_raw,
        {
            "x_mm",
            "y_mm",
            "heading_deg",
            "position_uncertainty_mm",
            "heading_uncertainty_deg",
            "confidence",
        },
        "localization.fusion.initial_pose",
    )
    initial_confidence = _threshold(
        _required(
            initial_pose_raw,
            "confidence",
            "localization.fusion.initial_pose",
        ),
        "localization.fusion.initial_pose.confidence",
    )
    if initial_confidence > 1.0:
        raise ValueError(
            "localization.fusion.initial_pose.confidence must be <= 1."
        )
    imu_raw = _mapping(
        _required(fusion_raw, "imu_calibration", "localization.fusion"),
        "localization.fusion.imu_calibration",
    )
    _reject_unknown(
        imu_raw,
        {
            "reference_temperature_c",
            "gyro_bias_rad_s",
            "gyro_bias_temperature_coefficient_rad_s_per_c",
            "gyro_cross_axis_scale",
            "accel_bias_mm_s2",
            "accel_bias_temperature_coefficient_mm_s2_per_c",
            "accel_cross_axis_scale",
            "sensor_to_robot_rotation",
        },
        "localization.fusion.imu_calibration",
    )
    imu_location = "localization.fusion.imu_calibration"
    try:
        imu_frame_calibration = ImuFrameCalibration(
            reference_temperature_c=_finite_float(
                _required(imu_raw, "reference_temperature_c", imu_location),
                f"{imu_location}.reference_temperature_c",
                minimum=-float("inf"),
            ),
            gyro_bias_rad_s=_float_vector3(
                _required(imu_raw, "gyro_bias_rad_s", imu_location),
                f"{imu_location}.gyro_bias_rad_s",
            ),
            gyro_bias_temperature_coefficient_rad_s_per_c=_float_vector3(
                _required(
                    imu_raw,
                    "gyro_bias_temperature_coefficient_rad_s_per_c",
                    imu_location,
                ),
                f"{imu_location}.gyro_bias_temperature_coefficient_rad_s_per_c",
            ),
            gyro_cross_axis_scale=_float_matrix3(
                _required(imu_raw, "gyro_cross_axis_scale", imu_location),
                f"{imu_location}.gyro_cross_axis_scale",
            ),
            accel_bias_mm_s2=_float_vector3(
                _required(imu_raw, "accel_bias_mm_s2", imu_location),
                f"{imu_location}.accel_bias_mm_s2",
            ),
            accel_bias_temperature_coefficient_mm_s2_per_c=_float_vector3(
                _required(
                    imu_raw,
                    "accel_bias_temperature_coefficient_mm_s2_per_c",
                    imu_location,
                ),
                f"{imu_location}.accel_bias_temperature_coefficient_mm_s2_per_c",
            ),
            accel_cross_axis_scale=_float_matrix3(
                _required(imu_raw, "accel_cross_axis_scale", imu_location),
                f"{imu_location}.accel_cross_axis_scale",
            ),
            sensor_to_robot_rotation=_float_matrix3(
                _required(imu_raw, "sensor_to_robot_rotation", imu_location),
                f"{imu_location}.sensor_to_robot_rotation",
            ),
        )
    except ValueError as exc:
        raise ValueError(
            f"{imu_location} is invalid: {exc}"
        ) from exc
    fusion = FusionConfig(
        enabled=fusion_enabled,
        initial_pose=FieldPose2D(
            FieldPoint(
                _finite_float(
                    _required(initial_pose_raw, "x_mm", "localization.fusion.initial_pose"),
                    "localization.fusion.initial_pose.x_mm",
                    minimum=-float("inf"),
                ),
                _finite_float(
                    _required(initial_pose_raw, "y_mm", "localization.fusion.initial_pose"),
                    "localization.fusion.initial_pose.y_mm",
                    minimum=-float("inf"),
                ),
            ),
            math.radians(
                _finite_float(
                    _required(
                        initial_pose_raw,
                        "heading_deg",
                        "localization.fusion.initial_pose",
                    ),
                    "localization.fusion.initial_pose.heading_deg",
                    minimum=-float("inf"),
                )
            ),
        ),
        initial_position_uncertainty_mm=_finite_float(
            _required(
                initial_pose_raw,
                "position_uncertainty_mm",
                "localization.fusion.initial_pose",
            ),
            "localization.fusion.initial_pose.position_uncertainty_mm",
            minimum=0.001,
        ),
        initial_heading_uncertainty_rad=math.radians(
            _finite_float(
                _required(
                    initial_pose_raw,
                    "heading_uncertainty_deg",
                    "localization.fusion.initial_pose",
                ),
                "localization.fusion.initial_pose.heading_uncertainty_deg",
                minimum=0.001,
            )
        ),
        initial_confidence=initial_confidence,
        imu_frame_calibration=imu_frame_calibration,
        encoder_distance_noise_fraction=_finite_float(
            fusion_raw["encoder_distance_noise_fraction"],
            "localization.fusion.encoder_distance_noise_fraction",
            minimum=0.0,
        ),
        encoder_heading_noise_std_rad=math.radians(
            _finite_float(
                fusion_raw["encoder_heading_noise_std_deg"],
                "localization.fusion.encoder_heading_noise_std_deg",
                minimum=0.001,
            )
        ),
        gyro_noise_std_rad_s=_finite_float(
            fusion_raw["gyro_noise_std_rad_s"],
            "localization.fusion.gyro_noise_std_rad_s",
            minimum=0.001,
        ),
        gyro_bias_random_walk_std_rad_s_per_sqrt_s=_finite_float(
            fusion_raw["gyro_bias_random_walk_std_rad_s_per_sqrt_s"],
            "localization.fusion.gyro_bias_random_walk_std_rad_s_per_sqrt_s",
            minimum=0.000001,
        ),
        stationary_gyro_noise_std_rad_s=_finite_float(
            fusion_raw["stationary_gyro_noise_std_rad_s"],
            "localization.fusion.stationary_gyro_noise_std_rad_s",
            minimum=0.000001,
        ),
        stationary_encoder_delta_count=_nonnegative_int(
            fusion_raw["stationary_encoder_delta_count"],
            "localization.fusion.stationary_encoder_delta_count",
        ),
        allow_wheel_only=allow_wheel_only,
        wheel_only_covariance_scale=_finite_float(
            fusion_raw["wheel_only_covariance_scale"],
            "localization.fusion.wheel_only_covariance_scale",
            minimum=1.0,
        ),
        dropped_sample_covariance_scale=_finite_float(
            fusion_raw["dropped_sample_covariance_scale"],
            "localization.fusion.dropped_sample_covariance_scale",
            minimum=1.0,
        ),
        max_interpolated_overrun_samples=_nonnegative_int(
            fusion_raw["max_interpolated_overrun_samples"],
            "localization.fusion.max_interpolated_overrun_samples",
        ),
        max_sample_interval_ms=_finite_float(
            fusion_raw["max_sample_interval_ms"],
            "localization.fusion.max_sample_interval_ms",
            minimum=0.001,
        ),
        max_telemetry_age_ms=_finite_float(
            fusion_raw["max_telemetry_age_ms"],
            "localization.fusion.max_telemetry_age_ms",
            minimum=0.001,
        ),
        max_encoder_speed_mm_s=_finite_float(
            fusion_raw["max_encoder_speed_mm_s"],
            "localization.fusion.max_encoder_speed_mm_s",
            minimum=0.001,
        ),
        max_visual_alignment_error_ms=_finite_float(
            fusion_raw["max_visual_alignment_error_ms"],
            "localization.fusion.max_visual_alignment_error_ms",
            minimum=0.001,
        ),
        visual_innovation_gate=_finite_float(
            fusion_raw["visual_innovation_gate"],
            "localization.fusion.visual_innovation_gate",
            minimum=0.001,
        ),
        history_duration_ms=_finite_float(
            fusion_raw["history_duration_ms"],
            "localization.fusion.history_duration_ms",
            minimum=0.001,
        ),
        max_tilt_deg=_finite_float(
            fusion_raw["max_tilt_deg"],
            "localization.fusion.max_tilt_deg",
            minimum=0.001,
        ),
        impact_accel_threshold_mm_s2=_finite_float(
            fusion_raw["impact_accel_threshold_mm_s2"],
            "localization.fusion.impact_accel_threshold_mm_s2",
            minimum=0.001,
        ),
    )
    if fusion.enabled and (
        not motion.enabled
        or motion.wheel_track_m is None
        or not motion.odometry.enabled
        or not uart.enabled
    ):
        raise ValueError(
            "Enabled localization.fusion requires motion with wheel_track_m, "
            "UART and motion.odometry; visual field features and ground mapping "
            "are only required by the visual localization path."
        )
    localization = LocalizationRuntimeConfig(
        center_cross_localization,
        static_landmarks,
        safe_zone_corners,
        fusion,
    )
    if match.enabled:
        start_pose = match.start_pose(match.start_area)
        localization = replace(
            localization,
            fusion=replace(
                localization.fusion,
                initial_pose=start_pose.pose,
                initial_position_uncertainty_mm=(
                    start_pose.position_uncertainty_mm
                ),
                initial_heading_uncertainty_rad=(
                    start_pose.heading_uncertainty_rad
                ),
                initial_confidence=start_pose.confidence,
            ),
        )

    trt_raw = _mapping(root.get("tensorrt", {}), "tensorrt")
    _reject_unknown(trt_raw, {item.name for item in fields(TensorRTConfig)}, "tensorrt")
    for key in ("enabled", "use_cuda_graph"):
        if key in trt_raw and not isinstance(trt_raw[key], bool):
            raise ValueError(f"tensorrt.{key} must be a boolean")
    trt_score = _threshold(trt_raw.get("backend_score_threshold", 0.01), "tensorrt.backend_score_threshold")
    if trt_score > 1 or trt_score > detection_threshold:
        raise ValueError("tensorrt.backend_score_threshold must be <= perception.detection_threshold and <= 1")
    tensorrt = TensorRTConfig(
        enabled=trt_raw.get("enabled", False),
        engine_path=_path_or_none(trt_raw.get("engine_path"), base_dir, "tensorrt.engine_path"),
        manifest_path=_path_or_none(trt_raw.get("manifest_path"), base_dir, "tensorrt.manifest_path"),
        backend_score_threshold=trt_score,
        max_detections=_positive_int(trt_raw.get("max_detections", 100), "tensorrt.max_detections"),
        use_cuda_graph=trt_raw.get("use_cuda_graph", True))
    if tensorrt.enabled and (tensorrt.engine_path is None or tensorrt.manifest_path is None):
        raise ValueError("Enabled tensorrt requires engine_path and manifest_path")
    if cluster_breakup.enabled and (
        not tensorrt.enabled or not geometry.ground_mapping_enabled
    ):
        raise ValueError(
            "Enabled motion.cluster_breakup requires TensorRT inference and ground mapping."
        )
    if match.enabled:
        if not motion.enabled or not motion.odometry.enabled:
            raise ValueError(
                "Enabled match requires motion and "
                "motion.odometry."
            )
        if not motion.gripper.enabled:
            raise ValueError(
                "Enabled match requires motion.gripper.enabled=true."
            )
        if not tensorrt.enabled or not geometry.ground_mapping_enabled:
            raise ValueError(
                "Enabled match requires TensorRT inference and ground mapping."
            )
        if remote.enabled and (
            remote.role is not RemoteRole.SERVER
            or remote.access_mode is not RemoteAccessMode.OBSERVE_ONLY
        ):
            raise ValueError(
                "match remote access must be a server in "
                "observe_only mode."
            )

    near_raw = _mapping(root.get("near_field_grasp", {}), "near_field_grasp")
    # 兼容仍含旧黑块专用字段的部署配置。
    near_raw.pop("black_grasp_servo_offset_deg", None)
    near_raw.pop("single_black_extra_open_deg", None)
    _reject_unknown(near_raw, {item.name for item in fields(NearFieldGraspConfig)}, "near_field_grasp")
    near_field_grasp = NearFieldGraspConfig(**near_raw)

    capture_raw = dict(_mapping(root.get("match_capture", {}), "match_capture"))
    _reject_unknown(capture_raw, {item.name for item in fields(MatchCaptureConfig)}, "match_capture")
    capture_raw["output_dir"] = _path_or_none(
        capture_raw.get("output_dir"), config_path.parent, "match_capture.output_dir"
    )
    match_capture = MatchCaptureConfig(**capture_raw)

    opponent_raw = _mapping(root.get("opponent_remote", {}), "opponent_remote")
    _reject_unknown(opponent_raw, {item.name for item in fields(OpponentRemoteConfig)}, "opponent_remote")
    opponent_remote = OpponentRemoteConfig(**opponent_raw)
    if opponent_remote.enabled and not geometry.intrinsics_enabled:
        raise ValueError("opponent_remote.enabled requires geometry.intrinsics_enabled=true")

    return AppConfig(
        camera,
        geometry,
        recording,
        processing,
        uart,
        remote,
        motion,
        match,
        tracking,
        world,
        mission,
        perception,
        localization,
        green_grab,
        near_field_grasp,
        match_capture,
        near_camera,
        opponent_remote,
        tensorrt,
        near_detection,
    )
