from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from rescue_vision.config.runtime import load_runtime_config
from rescue_vision.geometry.camera_model import CameraCalibration, CameraModelType
from rescue_vision.geometry.ground_projector import BevConfig, GroundProjector
from rescue_vision.geometry.types import FieldPoint, robot_frame_metadata
from rescue_vision.world import (
    PhysicalRegionKind,
    PhysicalStaticRegion,
    RegionKind,
    StaticFieldMap,
    TeamColor,
)


@pytest.mark.parametrize("name,extra_mm", [
    ("runtime.match.yaml", 150),
    ("runtime.jetson.match.yaml", 50),
])
def test_formal_breakup_distances(name, extra_mm):
    config = load_runtime_config(Path("configs") / name).match
    assert config.breakup_forward_distance_m == 0.275
    assert config.breakup_contact_push_distance_mm == 100
    assert config.breakup_forward_extra_mm == extra_mm


@pytest.mark.parametrize("name,extra_mm", [
    ("runtime.match.yaml", 150),
    ("runtime.jetson.match.yaml", 50),
])
def test_formal_short_breakup_extras(name, extra_mm):
    config = load_runtime_config(Path("configs") / name).match
    assert config.misgrasp_breakup_forward_extra_mm == extra_mm
    assert config.orange_breakup_forward_extra_mm == extra_mm


@pytest.mark.parametrize("name", ["runtime.match.yaml", "runtime.jetson.match.yaml"])
def test_formal_opening_turn_offset_is_eight_degrees(name):
    path = Path("configs") / name
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["match"]["opening_turn_offset_deg"] == 8
    assert load_runtime_config(path).match.opening_turn_offset_deg == 8


@pytest.mark.parametrize("offset_deg", [None, 3.5])
def test_opening_turn_offset_loads_yaml_or_default(tmp_path, offset_deg):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    if offset_deg is None:
        raw["match"].pop("opening_turn_offset_deg")
    else:
        raw["match"]["opening_turn_offset_deg"] = offset_deg
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    config = load_runtime_config(path)
    assert config.build_match_sequence().config.opening_turn_offset_deg == (
        8 if offset_deg is None else offset_deg
    )


@pytest.mark.parametrize("offset_deg", [-2, True, float("inf")])
def test_opening_turn_offset_requires_positive_finite_degrees(offset_deg):
    config = load_runtime_config("configs/runtime.match.yaml")
    with pytest.raises(ValueError, match="opening_turn_offset_deg"):
        replace(config.match, opening_turn_offset_deg=offset_deg)


@pytest.mark.parametrize("contact_push,extra_mm", [(None, None), (0, 0), (85, 35.5)])
def test_custom_breakup_distances_load_into_match(tmp_path, contact_push, extra_mm):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    raw["match"]["breakup_forward_distance_m"] = 0.24
    if contact_push is None:
        raw["match"].pop("breakup_contact_push_distance_mm")
    else:
        raw["match"]["breakup_contact_push_distance_mm"] = contact_push
    if extra_mm is None:
        raw["match"].pop("breakup_forward_extra_mm")
    else:
        raw["match"]["breakup_forward_extra_mm"] = extra_mm
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_runtime_config(path).build_match_sequence().config
    assert config.breakup_forward_distance_m == 0.24
    assert config.breakup_contact_push_distance_mm == (0 if contact_push is None else contact_push)
    assert config.breakup_forward_extra_mm == (0 if extra_mm is None else extra_mm)


@pytest.mark.parametrize("release_mm,orange_mm", [(None, None), (0, 40), (25.5, 0)])
def test_short_breakup_extras_load_independently(tmp_path, release_mm, orange_mm):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    for key, extra_mm in (("misgrasp_breakup_forward_extra_mm", release_mm),
                          ("orange_breakup_forward_extra_mm", orange_mm)):
        if extra_mm is None:
            del raw["match"][key]
        else:
            raw["match"][key] = extra_mm
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_runtime_config(path).build_match_sequence().config
    assert config.misgrasp_breakup_forward_extra_mm == (0 if release_mm is None else release_mm)
    assert config.orange_breakup_forward_extra_mm == (0 if orange_mm is None else orange_mm)


@pytest.mark.parametrize("key", [
    "breakup_contact_push_distance_mm", "breakup_forward_extra_mm",
    "misgrasp_breakup_forward_extra_mm", "orange_breakup_forward_extra_mm",
])
@pytest.mark.parametrize("value", [-1, True, float("inf")])
def test_breakup_distance_requires_finite_nonnegative_mm(key, value):
    with pytest.raises(ValueError, match=key):
        replace(load_runtime_config("configs/runtime.match.yaml").match, **{key: value})


def test_formal_opponent_relocalization_is_disabled():
    config = load_runtime_config(Path("configs/runtime.match.yaml"))
    assert config.match.safe_zone_opponent_relocalization_enabled is False


@pytest.mark.parametrize("enabled", [None, False, True])
def test_opponent_relocalization_loads_default_and_explicit_switch(tmp_path, enabled):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    if enabled is None:
        raw["match"].pop("safe_zone_opponent_relocalization_enabled")
    else:
        raw["match"]["safe_zone_opponent_relocalization_enabled"] = enabled
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_runtime_config(path)
    expected = False if enabled is None else enabled
    assert config.match.safe_zone_opponent_relocalization_enabled is expected
    assert config.build_match_sequence().config.safe_zone_opponent_relocalization_enabled is expected


@pytest.mark.parametrize("invalid", ["false", 0, 1, None])
def test_opponent_relocalization_rejects_non_boolean_values(tmp_path, invalid):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    raw["match"]["safe_zone_opponent_relocalization_enabled"] = invalid
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="safe_zone_opponent_relocalization_enabled"):
        load_runtime_config(path)


@pytest.mark.parametrize("path", ["runtime.match.yaml", "runtime.jetson.match.yaml"])
def test_safe_zone_color_profiles_use_five_percent_threshold(path):
    config=load_runtime_config(Path("configs")/path)
    assert config.perception.safe_zone_color.min_fraction==.05
    assert config.perception.safe_zone_color.min_margin==.03


def test_match_safe_zone_fence_color_uses_zone_purple_not_gripper_magenta():
    config = load_runtime_config("configs/runtime.match.yaml").perception.safe_zone_color
    assert config.fence_purple_hsv_ranges == (((120, 80, 35), (145, 255, 255)),)
    assert config.fence_purple_min_fraction == 0.05
    assert config.fence_near_side_width_fraction == 0.70
    assert config.fence_near_side_height_fraction == 0.30


@pytest.mark.parametrize("path", ["runtime.match.yaml", "runtime.jetson.match.yaml"])
def test_d2_final_duration_reaches_assembled_match(path):
    path = Path("configs") / path
    configured_duration_s = yaml.safe_load(path.read_text())["match"]["safe_zone_d2_to_final_duration_s"]
    match = load_runtime_config(path).build_match_sequence()
    assert match.config.safe_zone_d2_to_final_duration_s == configured_duration_s


@pytest.mark.parametrize("duration_s", [None, 0.8, 1.35])
def test_d2_final_duration_loads_yaml_or_default(tmp_path, duration_s):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    if duration_s is None:
        raw["match"].pop("safe_zone_d2_to_final_duration_s")
    else:
        raw["match"]["safe_zone_d2_to_final_duration_s"] = duration_s
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_runtime_config(path)
    assert config.match.safe_zone_d2_to_final_duration_s == (1.1 if duration_s is None else duration_s)
    assert config.build_match_sequence().config.safe_zone_d2_to_final_duration_s == config.match.safe_zone_d2_to_final_duration_s


@pytest.mark.parametrize("duration_s", [0.0, -1.0, float("nan"), float("inf"), True])
def test_d2_final_duration_rejects_invalid_yaml_values(tmp_path, duration_s):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    raw["match"]["safe_zone_d2_to_final_duration_s"] = duration_s
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="safe_zone_d2_to_final_duration_s"):
        load_runtime_config(path)


@pytest.mark.parametrize(("section", "key", "value"), [
    ("match", "safe_zone_d2_to_final_keep_closed", False),
    ("match", "safe_zone_d2_to_final_open_delay_s", .6),
    ("retry", "open_delay_s", .6),
])
def test_d2_rejects_removed_mid_push_gripper_options(tmp_path, section, key, value):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    target = raw["match"] if section == "match" else raw["pre_match_features"]["safe_zone_d2_retry"]
    target[key] = value
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_runtime_config(path)


@pytest.mark.parametrize("path", ["configs/runtime.match.yaml", "configs/runtime.jetson.match.yaml"])
def test_formal_d2_exit_loads_open_loop_reverse_distance(path):
    config = load_runtime_config(path)

    assert config.match.safe_zone_exit_distance_m == 2.0
    assert config.match.return_backup_speed_m_s == 1.5


def test_d2_exit_rejects_removed_forward_distance_key(tmp_path):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    raw["match"]["safe_zone_exit_forward_distance_m"] = 1.0
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown keys in match:.*safe_zone_exit_forward_distance_m"):
        load_runtime_config(path)


@pytest.mark.parametrize("reverse, heading_deg", [(None, 123.0), (False, 123.0), (True, -57.0)])
def test_match_start_pose_uses_selected_yaml_area(tmp_path, reverse, heading_deg) -> None:
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    raw["match"]["start_area"] = 4
    raw["match"]["start_poses"]["4"].update(x_mm=1199.0, heading_deg=123.0)
    if reverse is None:
        raw["match"].pop("opening_reverse_enabled")
    else:
        raw["match"]["opening_reverse_enabled"] = reverse
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    loaded = load_runtime_config(path)

    assert loaded.match.start_area == 4
    assert loaded.match.opening_reverse_enabled is bool(reverse)
    assert loaded.localization.fusion.initial_pose.position == FieldPoint(
        1199.0, -1350.0
    )
    assert loaded.localization.fusion.initial_pose.heading_rad == pytest.approx(
        np.deg2rad(heading_deg)
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda raw: raw["match"]["start_poses"].pop("3"), "exactly string keys"),
        (
            lambda raw: raw["match"]["start_poses"]["2"].update(
                heading_deg=float("nan")
            ),
            "heading_deg",
        ),
        (lambda raw: raw["match"].update(start_area=5), "match.start_area"),
        (
            lambda raw: raw["localization"].setdefault("fusion", {}).update(initial_pose={}),
            "remove localization.fusion.initial_pose",
        ),
    ],
)
def test_enabled_match_rejects_ambiguous_or_invalid_start_pose(
    tmp_path, change, message: str
) -> None:
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    change(raw)
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_runtime_config(path)


def write_intrinsics(path, *, usable: bool = True) -> CameraCalibration:
    calibration = CameraCalibration(
        calibration_id="test",
        model=CameraModelType.PINHOLE,
        image_size=(32, 24),
        K=np.eye(3),
        D=np.zeros(5),
        new_K=np.eye(3),
    )
    path.write_text(
        json.dumps(
            {
                "calibration_id": calibration.calibration_id,
                "model_type": "pinhole",
                "image_size": [32, 24],
                "camera_matrix": calibration.K.tolist(),
                "distortion": calibration.D.reshape(-1).tolist(),
                "new_camera_matrix": calibration.new_K.tolist(),
                "quality": {"usable": usable},
            }
        ),
        encoding="utf-8",
    )
    return calibration


def config_text(
    *,
    image_size: str = "[32, 24]",
    intrinsics_enabled: bool = True,
    ground_mapping_enabled: bool = True,
    extra: str = "",
) -> str:
    return f"""camera:
  backend: rpicam_vid
  image_size: {image_size}
  fps: 20
  lens_position: 1.0
geometry:
  intrinsics_enabled: {str(intrinsics_enabled).lower()}
  intrinsics_path: intrinsics.json
  ground_mapping_enabled: {str(ground_mapping_enabled).lower()}
  ground_mapping_path: ground.json
recording:
  queue_capacity: 4
  image_format: png
processing:
  max_observation_age_ms: 150.0
uart:
  enabled: false
  device: null
  read_timeout_ms: 100.0
  write_timeout_ms: 100.0
  receive_queue_capacity: 256
remote:
  enabled: false
  role: server
  host: 0.0.0.0
  port: 8765
  access_mode: observe_only
  connect_timeout_ms: 2000.0
  io_timeout_ms: 100.0
  control_queue_capacity: 32
  observation_queue_capacity: 2
  max_header_bytes: 4096
  max_payload_bytes: 2097152
motion:
  enabled: false
  wheel_track_m: null
  max_linear_velocity_m_s: 0.25
  max_angular_velocity_rad_s: 1.0
  max_wheel_velocity_m_s: 0.30
  max_linear_acceleration_m_s2: 0.50
  max_linear_deceleration_m_s2: 0.75
  max_angular_acceleration_rad_s2: 4.0
  max_angular_deceleration_rad_s2: 6.0
  min_wheel_velocity_m_s: 0.02
  max_remote_command_valid_for_ms: 500
  synchronization_timeout_s: 1.0
  gripper:
    enabled: false
    open_left_angle_deg: null
    open_right_angle_deg: null
    closed_left_angle_deg: null
    closed_right_angle_deg: null
    transport_left_angle_deg: null
    transport_right_angle_deg: null
    full_travel_time_s: null
    angle_sum_deg: null
tracking:
  confirmation_hits: 2
  max_association_ground_mm: 250.0
  min_association_iou: 0.1
  max_coast_ms: 600.0
  confidence_decay_per_second: 0.8
  min_confidence: 0.15
world:
  max_visual_age_ms: 250.0
  opponent_max_age_ms: 500.0
  danger_confirm_threshold: 0.6
  danger_suspect_threshold: 0.15
  team_color: unknown
  static_map:
    center_cross:
      intersection_field_mm: [0.0, 0.0]
      terminals:
        positive_x: plain_boundary
        negative_x: plain_boundary
        positive_y: red_safe_zone
        negative_y: blue_safe_zone
    regions:
      - region_id: red-material
        kind: red_material
        polygon_field_mm: [[-100.0, 500.0], [0.0, 500.0], [0.0, 600.0], [-100.0, 600.0]]
      - region_id: red-injured
        kind: red_injured
        polygon_field_mm: [[0.0, 500.0], [100.0, 500.0], [100.0, 600.0], [0.0, 600.0]]
      - region_id: blue-material
        kind: blue_material
        polygon_field_mm: [[0.0, -600.0], [100.0, -600.0], [100.0, -500.0], [0.0, -500.0]]
      - region_id: blue-injured
        kind: blue_injured
        polygon_field_mm: [[-100.0, -600.0], [0.0, -600.0], [0.0, -500.0], [-100.0, -500.0]]
      - region_id: start-1
        kind: start_zone
        polygon_field_mm: [[-600.0, 540.0], [-540.0, 540.0], [-540.0, 600.0], [-600.0, 600.0]]
mission:
  match_duration_s: 180.0
  no_motion_timeout_s: 15.0
  opponent_contact_timeout_s: 10.0
  target_priority: [orange_injured, black_core, green_supply]
perception:
  detection_threshold: 0.25
  k0_threshold: 0.5
  color_classifier:
    ranges:
      green_supply:
        - lower: [35, 70, 71]
          upper: [84, 255, 255]
      black_core:
        - lower: [0, 0, 0]
          upper: [179, 255, 70]
      orange_injured:
        - lower: [0, 90, 80]
          upper: [20, 255, 255]
        - lower: [170, 90, 80]
          upper: [179, 255, 255]
      blue_danger:
        - lower: [85, 50, 71]
          upper: [110, 255, 255]
    min_color_fraction: 0.15
    morphology_kernel_size: 3
    open_iterations: 1
    close_iterations: 1
    min_component_area_fraction: 0.002
  target_ground_geometry:
    enabled: false
    objects:
      green_supply:
        shape: box
        length_mm: 40.0
        width_mm: 40.0
        height_mm: 40.0
      black_core:
        shape: regular_tetrahedron
        edge_mm: 40.0
      orange_injured:
        shape: box
        length_mm: 80.0
        width_mm: 40.0
        height_mm: 40.0
      blue_danger:
        shape: box
        length_mm: 40.0
        width_mm: 40.0
        height_mm: 40.0
    fitting:
      coarse_center_step_mm: 5.0
      coarse_yaw_step_deg: 10.0
      refine_center_step_mm: 1.0
      refine_center_radius_mm: 6.0
      refine_top_candidates: 3
      refine_yaw_step_deg: 2.0
      refine_yaw_radius_deg: 10.0
      search_radius_margin_mm: 8.0
      silhouette_weight: 0.65
      contour_weight: 0.25
      contact_weight: 0.10
      contour_distance_scale_px: 4.0
      contact_distance_scale_px: 6.0
      max_contact_residual_px: 12.0
      ambiguity_score_delta: 0.03
      max_center_uncertainty_mm: 12.0
      min_fit_score: 0.60
      min_silhouette_iou: 0.45
tensorrt:
  enabled: false
  engine_path: null
  manifest_path: null
  backend_score_threshold: 0.01
  max_detections: 100
{extra}"""


def test_strict_config_and_geometry_build(tmp_path) -> None:
    calibration = write_intrinsics(tmp_path / "intrinsics.json")
    (tmp_path / "ground.json").write_text(
        json.dumps(
            {
                "quality": {
                    "usable": True,
                    "physically_valid": True,
                },
                "image_size": [32, 24],
                "model_type": "pinhole",
                "calibration_id": calibration.calibration_id,
                "coordinate_frame": robot_frame_metadata(),
                "image_to_ground": np.eye(3).tolist(),
            }
        ),
        encoding="utf-8",
    )
    path = tmp_path / "runtime.yaml"
    path.write_text(config_text(), encoding="utf-8")
    config = load_runtime_config(path)
    assert not config.motion.cluster_breakup.enabled
    geometry = config.build_geometry()
    assert geometry is not None
    assert geometry.camera_model.image_size == (32, 24)
    assert geometry.ground_projector is not None


def test_camera_model_rejects_jetson_focus_change(tmp_path) -> None:
    path = tmp_path / "intrinsics.json"
    write_intrinsics(path)
    document = json.loads(path.read_text())
    document.update(camera_backend="jetson", sensor_id=1, sensor_mode=1,
                    rotation_deg=180, focus_position=410)
    path.write_text(json.dumps(document))
    config = load_runtime_config("configs/runtime.match.yaml")
    camera = replace(config.camera, backend="jetson", image_size=(32, 24),
                     sensor_id=1, sensor_mode=1, rotation_deg=180, focus_position=410)
    config = replace(config, camera=camera, geometry=replace(config.geometry, intrinsics_path=path))

    assert config.build_camera_model().calibration.jetson_binding.focus_position == 410
    with pytest.raises(ValueError, match="focus_position=420"):
        replace(config, camera=replace(camera, focus_position=420)).build_camera_model()


def test_center_cross_localizer_requires_enabled_and_ground_mapping(
    tmp_path,
) -> None:
    calibration = write_intrinsics(tmp_path / "intrinsics.json")
    (tmp_path / "ground.json").write_text(
        json.dumps(
            {
                "quality": {"usable": True, "physically_valid": True},
                "image_size": [32, 24],
                "model_type": "pinhole",
                "calibration_id": calibration.calibration_id,
                "coordinate_frame": robot_frame_metadata(),
                "image_to_ground": np.eye(3).tolist(),
            }
        ),
        encoding="utf-8",
    )
    localization = """
localization:
  enabled: true
  ray_min_forward_distance_mm: 500.0
  ray_max_forward_distance_mm: 1800.0
  ray_max_lateral_distance_mm: 120.0
  ray_angle_tolerance_deg: 10.0
  min_anchor_confidence: 0.25
  max_prior_heading_innovation_deg: 20.0
  position_uncertainty_floor_mm: 20.0
  heading_uncertainty_floor_deg: 3.0
"""
    enabled_text = config_text(extra=localization)
    path = tmp_path / "runtime.yaml"
    path.write_text(enabled_text, encoding="utf-8")
    loaded = load_runtime_config(path)
    geometry = loaded.build_geometry()
    assert geometry is not None
    assert loaded.build_center_cross_localizer(
        ground_projector=geometry.ground_projector
    ) is not None
    tracker = loaded.build_static_field_landmark_tracker()
    corner_localizer = loaded.build_safe_zone_corner_localizer()
    assert tracker.config.confirmation_hits == 2
    assert corner_localizer.config.min_baseline_mm == pytest.approx(150.0)
    assert loaded.build_center_cross_localizer(ground_projector=None) is None

    disabled_localization_path = tmp_path / "disabled_localization.yaml"
    disabled_localization_path.write_text(
        config_text(
            extra=localization.replace(
                "  enabled: true",
                "  enabled: false",
                1,
            )
        ),
        encoding="utf-8",
    )
    disabled_localization = load_runtime_config(disabled_localization_path)
    assert disabled_localization.build_center_cross_localizer(
        ground_projector=geometry.ground_projector
    ) is None

    disabled_ground_path = tmp_path / "disabled_ground.yaml"
    disabled_ground_path.write_text(
        enabled_text.replace(
            "  ground_mapping_enabled: true",
            "  ground_mapping_enabled: false",
        ),
        encoding="utf-8",
    )
    disabled_ground = load_runtime_config(disabled_ground_path)
    assert disabled_ground.build_center_cross_localizer(
        ground_projector=geometry.ground_projector
    ) is None


def test_odometry_imu_fusion_builds_from_single_motion_calibration(tmp_path) -> None:
    text = config_text(
        extra="""
localization:
  enabled: true
  fusion:
    enabled: true
    imu_calibration:
      gyro_bias_rad_s: [0.001, -0.002, 0.01]
      sensor_to_robot_rotation:
        - [0.0, 0.0, -1.0]
        - [0.0, 1.0, 0.0]
        - [1.0, 0.0, 0.0]
    initial_pose:
      x_mm: 10.0
      y_mm: -20.0
      heading_deg: 90.0
      position_uncertainty_mm: 50.0
      heading_uncertainty_deg: 5.0
      confidence: 0.6
"""
    )
    text = text.replace("uart:\n  enabled: false", "uart:\n  enabled: true")
    text = text.replace("  device: null", "  device: /dev/ttyAMA0", 1)
    text = text.replace(
        "motion:\n  enabled: false\n  wheel_track_m: null",
        """motion:
  enabled: true
  wheel_track_m: 0.2
  odometry:
    enabled: true
    encoder_counts_per_revolution: 4096
    left_wheel_radius_mm: 32.0
    right_wheel_radius_mm: 31.8
    gyro_z_sign: -1""",
    )
    path = tmp_path / "runtime.yaml"
    path.write_text(text, encoding="utf-8")

    loaded = load_runtime_config(path)
    estimator = loaded.build_odometry_imu_fusion()

    assert estimator is not None
    assert estimator.calibration.encoder_counts_per_revolution == 4096
    assert estimator.calibration.gyro_z_sign == -1
    assert estimator.config.imu_frame_calibration.gyro_bias_rad_s == (
        0.001,
        -0.002,
        0.01,
    )
    assert estimator.config.imu_frame_calibration.sensor_to_robot_rotation == (
        (0.0, 0.0, -1.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
    )
    assert estimator.config.initial_pose.position == FieldPoint(10.0, -20.0)
    assert estimator.config.initial_pose.heading_rad == pytest.approx(np.pi / 2)


def test_odometry_imu_fusion_can_build_without_visual_localization(tmp_path) -> None:
    text = config_text(
        ground_mapping_enabled=False,
        extra="""
localization:
  enabled: false
  fusion:
    enabled: true
    initial_pose:
      x_mm: -1350.0
      y_mm: -1350.0
      heading_deg: 90.0
      position_uncertainty_mm: 100.0
      heading_uncertainty_deg: 10.0
      confidence: 0.5
""",
    )
    text = text.replace("uart:\n  enabled: false", "uart:\n  enabled: true")
    text = text.replace("  device: null", "  device: /dev/ttyAMA0", 1)
    text = text.replace(
        "motion:\n  enabled: false\n  wheel_track_m: null",
        """motion:
  enabled: true
  wheel_track_m: 0.2
  odometry:
    enabled: true
    encoder_counts_per_revolution: 4096
    left_wheel_radius_mm: 32.0
    right_wheel_radius_mm: 31.8
    gyro_z_sign: -1""",
    )
    path = tmp_path / "runtime-wheel-imu.yaml"
    path.write_text(text, encoding="utf-8")

    loaded = load_runtime_config(path)

    assert not loaded.localization.center_cross.enabled
    assert loaded.build_odometry_imu_fusion() is not None


def test_enabled_fusion_requires_odometry_calibration(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text(extra="localization:\n  enabled: true\n  fusion:\n    enabled: true\n"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="motion.odometry"):
        load_runtime_config(path)


def test_motion_odometry_overrun_budget_parsing(tmp_path) -> None:
    def write_config(overrun_line: str, name: str) -> Path:
        text = config_text()
        text = text.replace("uart:\n  enabled: false", "uart:\n  enabled: true")
        text = text.replace("  device: null", "  device: /dev/ttyAMA0", 1)
        text = text.replace(
            "motion:\n  enabled: false\n  wheel_track_m: null",
            f"""motion:
  enabled: true
  wheel_track_m: 0.2
  odometry:
    enabled: true
    encoder_counts_per_revolution: 4096
    left_wheel_radius_mm: 32.0
    right_wheel_radius_mm: 31.8
    gyro_z_sign: -1{overrun_line}""",
        )
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path

    loaded = load_runtime_config(write_config("", "default.yaml"))
    assert loaded.motion.odometry.max_consecutive_overrun_samples == 1

    loaded = load_runtime_config(
        write_config("\n    max_consecutive_overrun_samples: 3", "budget.yaml")
    )
    assert loaded.motion.odometry.max_consecutive_overrun_samples == 3

    loaded = load_runtime_config(
        write_config(
            "\n    max_consecutive_overrun_samples: null",
            "disabled.yaml",
        )
    )
    assert loaded.motion.odometry.max_consecutive_overrun_samples is None

    with pytest.raises(
        ValueError,
        match="max_consecutive_overrun_samples",
    ):
        load_runtime_config(write_config("\n    max_consecutive_overrun_samples: -1", "invalid.yaml"))


def test_disabled_tensorrt_does_not_create_target_pose_detector(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text(
            intrinsics_enabled=False,
            ground_mapping_enabled=False,
        ),
        encoding="utf-8",
    )

    config = load_runtime_config(path)

    assert config.build_target_pose_detector() is None


def test_intrinsics_can_be_enabled_without_ground_mapping(tmp_path) -> None:
    write_intrinsics(tmp_path / "intrinsics.json")
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text(ground_mapping_enabled=False),
        encoding="utf-8",
    )

    config = load_runtime_config(path)
    camera_model = config.build_camera_model()
    geometry = config.build_geometry()

    assert camera_model is not None
    assert geometry is not None
    assert geometry.camera_model.image_size == (32, 24)
    assert geometry.ground_projector is None


def test_ground_mapping_requires_enabled_intrinsics(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text(intrinsics_enabled=False, ground_mapping_enabled=True),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requires.*intrinsics_enabled=true"):
        load_runtime_config(path)


def test_both_geometry_stages_can_be_disabled(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text(
            intrinsics_enabled=False,
            ground_mapping_enabled=False,
        ),
        encoding="utf-8",
    )
    config = load_runtime_config(path)
    assert config.build_camera_model() is None
    assert config.build_geometry() is None


def test_unknown_config_key_is_rejected(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(config_text(extra="unexpected: true\n"), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys"):
        load_runtime_config(path)


@pytest.mark.parametrize("removed_key", ["min_color_dominance", "min_dominance_margin"])
def test_removed_color_comparison_threshold_is_rejected(tmp_path, removed_key) -> None:
    path = tmp_path / "runtime.yaml"
    text = config_text().replace(
        "    min_color_fraction: 0.15\n",
        f"    min_color_fraction: 0.15\n    {removed_key}: 0.70\n",
    )
    assert removed_key in text
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=removed_key):
        load_runtime_config(path)


def test_runtime_resolution_mismatch_is_rejected(tmp_path) -> None:
    write_intrinsics(tmp_path / "intrinsics.json")
    (tmp_path / "ground.json").write_text("{}", encoding="utf-8")
    path = tmp_path / "runtime.yaml"
    path.write_text(config_text(image_size="[64, 48]"), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match intrinsics"):
        load_runtime_config(path).build_geometry()


def test_unusable_intrinsics_fail_at_startup(tmp_path) -> None:
    write_intrinsics(tmp_path / "intrinsics.json", usable=False)
    (tmp_path / "ground.json").write_text("{}", encoding="utf-8")
    path = tmp_path / "runtime.yaml"
    path.write_text(config_text(), encoding="utf-8")
    with pytest.raises(ValueError, match="marked unusable"):
        load_runtime_config(path).build_geometry()


@pytest.mark.parametrize("enabled", [False, True])
def test_retired_hailo_config_names_tensorrt_migration(tmp_path, enabled) -> None:
    path = tmp_path / "runtime.yaml"
    source = config_text() + f"\nhailo:\n  enabled: {str(enabled).lower()}\n"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match=r"runtime.yaml: remove the retired hailo section.*tensorrt"):
        load_runtime_config(path)


def test_backend_threshold_must_not_hide_detector_candidates(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "  backend_score_threshold: 0.01",
            "  backend_score_threshold: 0.30",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="backend_score_threshold"):
        load_runtime_config(path)


def test_color_classifier_config_is_loaded_from_perception(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(config_text(), encoding="utf-8")

    config = load_runtime_config(path)

    assert config.perception.detection_threshold == pytest.approx(0.25)
    assert config.perception.k0_threshold == pytest.approx(0.5)
    classifier = config.perception.color_classifier
    assert classifier.green_supply[0].lower == (35, 70, 71)
    assert len(classifier.orange_injured) == 2
    assert classifier.morphology_kernel_size == 3
    target_geometry = config.perception.target_ground_geometry
    assert target_geometry.enabled is False
    assert target_geometry.green_supply.length_mm == pytest.approx(40.0)
    assert target_geometry.black_core.edge_mm == pytest.approx(40.0)
    assert target_geometry.orange_injured.length_mm == pytest.approx(80.0)
    assert config.world.static_map.safe_zone_dimensions_mm(
        TeamColor.RED
    ) == pytest.approx((200.0, 100.0))
    assert config.world.static_map.start_zone_dimensions_mm() == (
        (60.0, 60.0),
    )


def test_target_ground_geometry_estimator_is_strictly_configured(
    tmp_path,
) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(config_text(), encoding="utf-8")
    disabled = load_runtime_config(path)
    assert (
        disabled.perception.build_target_ground_geometry_estimator(
            max_observation_age_ms=150.0,
            ground_projector=None,
        )
        is None
    )

    path.write_text(
        config_text().replace(
            "  target_ground_geometry:\n    enabled: false",
            "  target_ground_geometry:\n    enabled: true",
        ),
        encoding="utf-8",
    )
    enabled = load_runtime_config(path)
    with pytest.raises(RuntimeError, match="requires ground mapping"):
        enabled.perception.build_target_ground_geometry_estimator(
            max_observation_age_ms=150.0,
            ground_projector=None,
        )

    camera_matrix = np.array(
        [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]]
    )
    rotation = np.array(
        [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
    )
    projector = GroundProjector(
        np.eye(3),
        new_camera_matrix=camera_matrix,
        rotation_robot_to_camera=rotation,
        translation_robot_to_camera_mm=np.asarray((0.0, 0.0, 500.0)),
    )
    estimator = enabled.perception.build_target_ground_geometry_estimator(
        max_observation_age_ms=150.0,
        ground_projector=projector,
    )
    assert estimator is not None
    assert estimator.config.black_core.edge_mm == pytest.approx(40.0)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "        edge_mm: 40.0",
            "        edge_mm: 0.0",
            "edge_mm",
        ),
        (
            "        shape: regular_tetrahedron",
            "        shape: sphere",
            "shape",
        ),
        (
            "      silhouette_weight: 0.65",
            "      silhouette_weight: 0.70",
            "must equal",
        ),
        (
            "      refine_center_step_mm: 1.0",
            "      refine_center_step_mm: 10.0",
            "must not exceed",
        ),
    ],
)
def test_target_ground_geometry_config_rejects_invalid_values(
    tmp_path,
    old,
    new,
    message,
) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(config_text().replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_runtime_config(path)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            """      blue_danger:
        - lower: [85, 50, 71]
          upper: [110, 255, 255]
""",
            """      unexpected_color:
        - lower: [85, 50, 71]
          upper: [110, 255, 255]
""",
            "ranges keys",
        ),
        ("lower: [35, 70, 71]", "lower: [180, 70, 71]", "HSV component"),
        (
            """      blue_danger:
        - lower: [85, 50, 71]
          upper: [110, 255, 255]""",
            """      blue_danger:
        - lower: [35, 70, 71]
          upper: [84, 255, 255]""",
            "must not overlap",
        ),
        (
            "    morphology_kernel_size: 3",
            "    morphology_kernel_size: 4",
            "positive odd",
        ),
    ],
)
def test_color_classifier_rejects_invalid_schema(
    tmp_path,
    old: str,
    new: str,
    message: str,
) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(config_text().replace(old, new), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_runtime_config(path)


def test_tensorrt_rejects_unknown_semantic_threshold(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "  backend_score_threshold: 0.01",
            "  backend_score_threshold: 0.01\n  semantic_threshold: 0.5",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="semantic_threshold"):
        load_runtime_config(path)


def test_optional_sections_use_safe_defaults(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        "camera:\n"
        "  backend: rpicam_vid\n"
        "  image_size: [32, 24]\n"
        "  fps: 20\n"
        "  lens_position: 1.0\n",
        encoding="utf-8",
    )

    config = load_runtime_config(path)

    assert not config.uart.enabled
    assert not config.remote.enabled
    assert not config.motion.enabled
    assert not config.inference_enabled
    assert not config.perception.target_ground_geometry.enabled
    assert config.perception.detection_threshold == pytest.approx(0.25)


def test_perception_supports_partial_nested_overrides(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        "camera:\n"
        "  backend: rpicam_vid\n"
        "  image_size: [32, 24]\n"
        "  fps: 20\n"
        "  lens_position: 1.0\n"
        "perception:\n"
        "  detection_threshold: 0.4\n"
        "  color_classifier:\n"
        "    min_color_fraction: 0.22\n",
        encoding="utf-8",
    )

    config = load_runtime_config(path)

    assert config.perception.detection_threshold == pytest.approx(0.4)
    assert config.perception.k0_threshold == pytest.approx(0.5)
    assert config.perception.color_classifier.min_color_fraction == pytest.approx(0.22)
    assert config.perception.color_classifier.morphology_kernel_size == 3


def test_uart_config_builds_channel_without_opening_device(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "  enabled: false\n  device: null",
            "  enabled: true\n  device: /dev/serial0",
            1,
        ),
        encoding="utf-8",
    )

    config = load_runtime_config(path)
    channel = config.uart.build_channel()

    assert channel is not None
    assert channel.device == "/dev/serial0"
    assert channel.baudrate == 230400
    assert channel.max_frame_bytes == 64
    assert not channel.started


def test_uart_fixed_protocol_parameters_are_not_runtime_schema(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "  read_timeout_ms: 100.0",
            "  baudrate: 57600\n  read_timeout_ms: 100.0",
            1,
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unknown keys in uart.*baudrate"):
        load_runtime_config(path)


def test_enabled_uart_requires_device(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "uart:\n  enabled: false",
            "uart:\n  enabled: true",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="requires uart.device"):
        load_runtime_config(path)


def test_motion_config_builds_controller_without_opening_uart(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text()
        .replace(
            "uart:\n  enabled: false\n  device: null",
            "uart:\n  enabled: true\n  device: /dev/serial0",
        )
        .replace(
            "motion:\n  enabled: false\n  wheel_track_m: null",
            "motion:\n  enabled: true\n  wheel_track_m: 0.2",
        )
        .replace(
            """  gripper:
    enabled: false
    open_left_angle_deg: null
    open_right_angle_deg: null
    closed_left_angle_deg: null
    closed_right_angle_deg: null
    transport_left_angle_deg: null
    transport_right_angle_deg: null
    full_travel_time_s: null
    angle_sum_deg: null""",
            """  gripper:
    enabled: true
    open_left_angle_deg: 20.0
    open_right_angle_deg: 180.0
    closed_left_angle_deg: 90.0
    closed_right_angle_deg: 110.0
    transport_left_angle_deg: 50.0
    transport_right_angle_deg: 150.0
    full_travel_time_s: 1.5
    angle_sum_deg: 200.0""",
        ),
        encoding="utf-8",
    )

    config = load_runtime_config(path)
    channel = config.uart.build_channel()
    controller = config.motion.build_controller(channel)
    executor = config.motion.build_remote_executor(controller)
    gripper_executor = config.motion.build_remote_gripper_executor(controller)

    assert channel is not None
    assert not channel.started
    assert controller is not None
    assert controller.limits.wheel_track_m == pytest.approx(0.2)
    assert controller.limits.max_linear_acceleration_m_s2 == pytest.approx(0.5)
    assert controller.limits.max_linear_deceleration_m_s2 == pytest.approx(0.75)
    assert controller.limits.max_angular_acceleration_rad_s2 == pytest.approx(4.0)
    assert controller.limits.max_angular_deceleration_rad_s2 == pytest.approx(6.0)
    assert controller.limits.min_wheel_velocity_m_s == pytest.approx(0.02)
    assert controller.limits.left_wheel_speed_weight == pytest.approx(1.0)
    assert controller.limits.right_wheel_speed_weight == pytest.approx(1.0)
    assert controller.limits.stall_guard_enabled is True
    assert controller.limits.stall_guard_timeout_ms == 300
    assert controller.limits.stall_guard_min_command_speed_m_s == pytest.approx(
        0.02
    )
    assert controller.limits.stall_guard_stationary_encoder_delta_count == 0
    assert config.motion.synchronization_timeout_s == pytest.approx(1.0)
    assert executor is not None
    assert executor.controller is controller
    assert gripper_executor is not None
    assert gripper_executor.controller is controller
    assert gripper_executor.calibration.full_travel_time_s == pytest.approx(1.5)
    assert gripper_executor.calibration.angle_sum_deg == pytest.approx(200.0)
    assert gripper_executor.calibration.transport_angles_deg == pytest.approx(
        (50.0, 150.0)
    )


@pytest.mark.parametrize("angles,expected", [
    ((43.0, 136.5), (43.0, 136.5)),
    ((None, None), (40.0, 140.0)),
])
def test_parallel_gripper_uses_configured_or_fixed_default_angles(tmp_path, angles, expected):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    gripper = raw["motion"]["gripper"]
    gripper["parallel_left_angle_deg"], gripper["parallel_right_angle_deg"] = angles
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    calibration = load_runtime_config(path).motion.gripper.build_calibration()

    assert calibration is not None
    assert calibration.parallel_angles_deg == pytest.approx(expected)


@pytest.mark.parametrize("angles,error", [
    ((43.0, None), "requires both angles"),
    ((180.0, 136.5), "parallel_left_angle_deg=180 is outside"),
    ((43.0, 0.0), "parallel_right_angle_deg=0 is outside"),
])
def test_parallel_gripper_requires_a_pair_within_the_calibrated_endpoints(tmp_path, angles, error):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    gripper = raw["motion"]["gripper"]
    gripper["parallel_left_angle_deg"], gripper["parallel_right_angle_deg"] = angles
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        load_runtime_config(path)


@pytest.mark.parametrize("name,offsets,open_angles,closed_angles,transport_angles,parallel_angles", [
    ("runtime.match.yaml", (0, 0), (6, 162), (86, 82), (69, 99), (46, 122)),
    ("runtime.match.yaml", (2.5, -3), (8.5, 159), (88.5, 79), (71.5, 96), (48.5, 119)),
    ("runtime.jetson.match.yaml", (-4, 1), (0, 177), (76, 101), (59, 118), (36, 141)),
    ("runtime.jetson.match.yaml", (1, 4), (5, 180), (81, 104), (64, 121), (41, 144)),
])
def test_gripper_offsets_are_used_by_match(
    tmp_path, name, offsets, open_angles, closed_angles, transport_angles, parallel_angles,
):
    raw = yaml.safe_load((Path("configs") / name).read_text(encoding="utf-8"))
    gripper = raw["motion"]["gripper"]
    gripper["left_offset_deg"], gripper["right_offset_deg"] = offsets
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    config = load_runtime_config(path)
    calibration = config.motion.gripper.build_calibration()
    assert calibration is not None
    assert (calibration.open_left_angle_deg, calibration.open_right_angle_deg) == open_angles
    assert (calibration.closed_left_angle_deg, calibration.closed_right_angle_deg) == closed_angles
    assert calibration.transport_angles_deg == transport_angles
    assert calibration.parallel_angles_deg == parallel_angles
    assert calibration.angle_sum_deg == sum(closed_angles) == sum(open_angles)

    sequence = config.build_match_sequence()
    assert sequence._near_field_pickup.closed_angles == closed_angles
    assert sequence._near_field_pickup._release_open_servo_angles_deg == open_angles
    assert sequence._near_adjust_half_open_angles_deg == transport_angles


def test_motion_synchronization_timeout_is_configurable(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "  synchronization_timeout_s: 1.0",
            "  synchronization_timeout_s: 2.5",
        ),
        encoding="utf-8",
    )

    config = load_runtime_config(path)

    assert config.motion.synchronization_timeout_s == pytest.approx(2.5)


def test_motion_synchronization_timeout_defaults_to_one_second(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace("  synchronization_timeout_s: 1.0\n", ""),
        encoding="utf-8",
    )

    config = load_runtime_config(path)

    assert config.motion.synchronization_timeout_s == pytest.approx(1.0)


def test_motion_synchronization_timeout_must_be_positive(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "  synchronization_timeout_s: 1.0",
            "  synchronization_timeout_s: 0.0",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="motion.synchronization_timeout_s"):
        load_runtime_config(path)


@pytest.mark.parametrize(
    "name",
    [
        "max_linear_acceleration_m_s2",
        "max_linear_deceleration_m_s2",
        "max_angular_acceleration_rad_s2",
        "max_angular_deceleration_rad_s2",
    ],
)
def test_motion_acceleration_limits_must_be_positive(
    tmp_path,
    name: str,
) -> None:
    configured_values = {
        "max_linear_acceleration_m_s2": "0.50",
        "max_linear_deceleration_m_s2": "0.75",
        "max_angular_acceleration_rad_s2": "4.0",
        "max_angular_deceleration_rad_s2": "6.0",
    }
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            f"  {name}: {configured_values[name]}",
            f"  {name}: 0.0",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=name):
        load_runtime_config(path)


def test_motion_config_rejects_removed_wheel_acceleration_key(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "  max_linear_acceleration_m_s2: 0.50",
            "  max_wheel_acceleration_m_s2: 0.50",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="max_wheel_acceleration_m_s2"):
        load_runtime_config(path)


def test_motion_min_wheel_velocity_must_not_exceed_max(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "  max_wheel_velocity_m_s: 0.30",
            "  max_wheel_velocity_m_s: 0.01",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="min_wheel_velocity_m_s"):
        load_runtime_config(path)


def test_motion_wheel_speed_weights_are_parsed(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text()
        .replace(
            "  max_linear_acceleration_m_s2: 0.50",
            "  max_linear_acceleration_m_s2: 0.50\n"
            "  left_wheel_speed_weight: 1.05\n"
            "  right_wheel_speed_weight: 0.95",
        ),
        encoding="utf-8",
    )

    config = load_runtime_config(path)

    assert config.motion.left_wheel_speed_weight == pytest.approx(1.05)
    assert config.motion.right_wheel_speed_weight == pytest.approx(0.95)


def test_motion_wheel_speed_weight_must_be_positive(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "  max_linear_acceleration_m_s2: 0.50",
            "  max_linear_acceleration_m_s2: 0.50\n"
            "  left_wheel_speed_weight: 0.0",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="motion.left_wheel_speed_weight"):
        load_runtime_config(path)


def test_gripper_angle_sum_must_be_within_servo_range(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "    angle_sum_deg: null",
            "    angle_sum_deg: 360.1",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="motion.gripper.angle_sum_deg"):
        load_runtime_config(path)


def test_enabled_motion_requires_uart_and_real_wheel_track(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "motion:\n  enabled: false",
            "motion:\n  enabled: true",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="wheel_track"):
        load_runtime_config(path)

    path.write_text(
        config_text()
        .replace(
            "motion:\n  enabled: false\n  wheel_track_m: null",
            "motion:\n  enabled: true\n  wheel_track_m: 0.2",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="uart.enabled=true"):
        load_runtime_config(path)


def test_remote_server_config_builds_without_opening_network(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "remote:\n  enabled: false",
            "remote:\n  enabled: true",
        ),
        encoding="utf-8",
    )

    config = load_runtime_config(path)
    server = config.remote.build_server()

    assert server is not None
    assert server.host == "0.0.0.0"
    assert server.port == 8765
    assert not server.started
    assert config.remote.access_mode.value == "observe_only"


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        ("authentication_key_path", "remote.key"),
        ("handshake_timeout_ms", "2000.0"),
    ],
)
def test_removed_remote_security_fields_are_rejected(
    tmp_path,
    field_name: str,
    field_value: str,
) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "  connect_timeout_ms: 2000.0",
            "  connect_timeout_ms: 2000.0\n"
            f"  {field_name}: {field_value}",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unknown keys"):
        load_runtime_config(path)


def test_remote_access_mode_is_strict(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "  access_mode: observe_only",
            "  access_mode: competition_control",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="access_mode"):
        load_runtime_config(path)


def test_p1_config_builds_algorithms_and_regions(tmp_path) -> None:
    text = config_text().replace("  team_color: unknown", "  team_color: red")
    path = tmp_path / "runtime.yaml"
    path.write_text(text, encoding="utf-8")

    config = load_runtime_config(path)

    assert config.tracking.build_tracker().tracks == ()
    assert config.world.build_model().update(
        timestamp_ns=0,
        visual_timestamp_ns=0,
        tracks=[],
    ).regions[0].region_id == "red-material"
    assert config.mission.build_state_machine().phase.value == "wait_start"


def test_static_physical_regions_derive_team_relative_mission_regions(
    tmp_path,
) -> None:
    text = config_text().replace("  team_color: unknown", "  team_color: blue")
    path = tmp_path / "runtime.yaml"
    path.write_text(text, encoding="utf-8")

    config = load_runtime_config(path)
    mapped = {region.region_id: region.kind for region in config.world.mission_regions()}

    assert config.world.team_color is TeamColor.BLUE
    assert mapped == {
        "red-material": RegionKind.OPPONENT_SAFE,
        "red-injured": RegionKind.OPPONENT_SAFE,
        "blue-material": RegionKind.OWN_MATERIAL,
        "blue-injured": RegionKind.OWN_INJURED,
    }


def test_legacy_world_regions_and_nonzero_center_origin_are_rejected(
    tmp_path,
) -> None:
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text(
        config_text().replace(
            "  team_color: unknown",
            "  regions: []\n  team_color: unknown",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown keys in world"):
        load_runtime_config(legacy)

    shifted = tmp_path / "shifted.yaml"
    shifted.write_text(
        config_text().replace(
            "intersection_field_mm: [0.0, 0.0]",
            "intersection_field_mm: [1.0, 0.0]",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="field frame origin"):
        load_runtime_config(shifted)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "  min_association_iou: 0.1",
            "  min_association_iou: 1.1",
            "min_association_iou",
        ),
        (
            "  danger_suspect_threshold: 0.15",
            "  danger_suspect_threshold: 0.7",
            "must not exceed",
        ),
        (
            "  target_priority: [orange_injured, black_core, green_supply]",
            "  target_priority: [green_supply]",
            "target_priority",
        ),
    ],
)
def test_p1_config_rejects_invalid_values(
    tmp_path,
    old: str,
    new: str,
    message: str,
) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(config_text().replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_runtime_config(path)


def test_near_field_grasp_forward_extras_load_independently(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(config_text(), encoding="utf-8")
    defaults = load_runtime_config(path).near_field_grasp
    assert defaults.target_forward_extra_mm == defaults.planned_forward_extra_mm == 0.0

    path.write_text(config_text(extra=(
        "near_field_grasp:\n"
        "  target_forward_extra_mm: 12.5\n"
        "  planned_forward_extra_mm: 7\n"
    )), encoding="utf-8")
    config = load_runtime_config(path).near_field_grasp
    assert config.target_forward_extra_mm == 12.5
    assert config.planned_forward_extra_mm == 7


def test_near_field_grasp_config_weights_and_strict_keys(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(config_text(extra="near_field_grasp:\n  orange_priority_weight: 0.7\n  target_final_x_mm: 105\n  greedy_target_final_x_mm: 95\n"), encoding="utf-8")
    config = load_runtime_config(path)
    assert config.near_field_grasp.orange_priority_weight == 0.7
    assert config.near_field_grasp.target_final_x_mm == 105
    assert config.near_field_grasp.greedy_target_final_x_mm == 95
    assert config.near_field_grasp.orange_target_final_x_mm == 88.8
    assert config.near_field_grasp.extra_open_deg == 7
    assert config.near_field_grasp.max_targets == 3
    assert config.near_field_grasp.stopped_scene_new_target_max_bbox_iou == 0.2
    path.write_text(
        config_text(
            extra=(
                "near_field_grasp:\n"
                "  stopped_scene_new_target_max_bbox_iou: 1.01\n"
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="stopped_scene_new_target_max_bbox_iou"):
        load_runtime_config(path)
    path.write_text(config_text(extra="near_field_grasp:\n  typo_weight: 1\n"), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys"):
        load_runtime_config(path)


def test_pickup_terminal_speed_gain_is_configurable_and_positive(tmp_path) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text(extra="match:\n  pickup_terminal_speed_gain_s_inv: 0.5\n"),
        encoding="utf-8",
    )
    assert load_runtime_config(path).match.pickup_terminal_speed_gain_s_inv == 0.5

    path.write_text(
        config_text(extra="match:\n  pickup_terminal_speed_gain_s_inv: 0\n"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pickup_terminal_speed_gain_s_inv"):
        load_runtime_config(path)


@pytest.mark.parametrize(
    "removed_key",
    (
        "opportunistic_single_green_realign_standoff_mm",
        "green_grab_offset_mm",
        "green_preclose_recheck_range_mm",
        "green_preclose_recheck_hold_ms",
        "green_preclose_max_carried_blocks",
    ),
)
def test_removed_match_near_field_keys_are_rejected(tmp_path, removed_key) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(
        config_text().replace(
            "tracking:\n",
            f"match:\n  {removed_key}: 1\ntracking:\n",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown keys"):
        load_runtime_config(path)


def test_match_capture_defaults_and_relative_output(tmp_path):
    path = tmp_path / 'runtime.yaml'
    base = config_text(intrinsics_enabled=False, ground_mapping_enabled=False)
    path.write_text(base)
    assert load_runtime_config(path).match_capture.frequency_hz == 1.0
    path.write_text(base + '\nmatch_capture:\n  output_dir: ../captures\n  frequency_hz: 2.5\n  max_linear_speed_m_s: 0\n')
    config = load_runtime_config(path).match_capture
    assert config.output_dir == (tmp_path / '../captures').resolve()
    assert config.frequency_hz == 2.5
    assert config.max_linear_speed_m_s == 0


@pytest.mark.parametrize('value', [
    'frequency_hz: 0', 'frequency_hz: true', 'frequency_hz: .nan',
    'frequency_hz: .inf', 'enabled: true', 'max_linear_speed_m_s: -0.1',
    'max_angular_speed_rad_s: -0.1', 'max_telemetry_gap_ms: 0',
    'output_dir: 42', 'unknown_field: true',
])
def test_match_capture_rejects_invalid_yaml(tmp_path, value):
    path = tmp_path / 'runtime.yaml'
    path.write_text(config_text(intrinsics_enabled=False, ground_mapping_enabled=False)
                    + f'\nmatch_capture:\n  {value}\n')
    with pytest.raises(ValueError, match='match_capture'):
        load_runtime_config(path)


def test_camera_physical_ports_and_fixed_focus_near_camera_load(tmp_path) -> None:
    raw = yaml.safe_load(config_text(intrinsics_enabled=False, ground_mapping_enabled=False))
    raw["near_camera"] = {"backend": "picamera2", "image_size": [820, 616], "fps": 20, "lens_position": None}
    raw['camera']['csi_port'] = 1
    raw['near_camera']['csi_port'] = 0
    path = tmp_path / 'cameras.yaml'
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path)
    assert config.camera.csi_port == 1
    assert config.near_camera.csi_port == 0
    assert config.near_camera.image_size == (820, 616)
    assert config.near_camera.lens_position is None


@pytest.mark.parametrize('main_port,near_port', [(0, 0), (2, 1), (True, 1)])
def test_camera_yaml_rejects_shared_or_invalid_physical_ports(tmp_path, main_port, near_port) -> None:
    raw = yaml.safe_load(config_text(intrinsics_enabled=False, ground_mapping_enabled=False))
    raw["near_camera"] = {"backend": "picamera2", "image_size": [820, 616], "fps": 20, "lens_position": None}
    raw['camera']['csi_port'] = main_port
    raw['near_camera']['csi_port'] = near_port
    path = tmp_path / 'cameras.yaml'
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match='csi_port'):
        load_runtime_config(path)


@pytest.mark.parametrize('inward_deg', [0.0, 3.0, 5.0, 8.0])
def test_gripper_inward_travel_is_loaded_into_calibration(tmp_path, inward_deg):
    raw = yaml.safe_load(Path('configs/runtime.match.yaml').read_text(encoding='utf-8'))
    raw['motion']['gripper']['max_inward_angle_deg'] = inward_deg
    path = tmp_path / 'match.yaml'
    path.write_text(yaml.safe_dump(raw), encoding='utf-8')
    config = load_runtime_config(path)
    assert config.motion.gripper.max_inward_angle_deg == inward_deg
    assert config.motion.gripper.build_calibration().max_inward_angle_deg == inward_deg
    from rescue_vision.app.match import MatchSequence
    assert MatchSequence.from_app_config(config)._near_field_pickup.max_inward_angle_deg == inward_deg


@pytest.mark.parametrize('inward_deg', [-1.0, True, float('nan'), 60.0])
def test_gripper_inward_travel_rejects_invalid_values(tmp_path, inward_deg):
    raw = yaml.safe_load(Path('configs/runtime.match.yaml').read_text(encoding='utf-8'))
    raw['motion']['gripper']['max_inward_angle_deg'] = inward_deg
    path = tmp_path / 'match.yaml'
    path.write_text(yaml.safe_dump(raw), encoding='utf-8')
    with pytest.raises(ValueError, match='max_inward_angle_deg'):
        load_runtime_config(path)


@pytest.mark.parametrize("profile", ["match", "jetson.match"])
def test_runtime_profiles_remove_half_clamp_mixed_prediction_config(profile):
    path = Path(f"configs/runtime.{profile}.yaml")
    assert "half_clamp_mixed_check_distance_mm" not in yaml.safe_load(path.read_text())["match"]
    config = load_runtime_config(path)
    assert not hasattr(config.match, "half_clamp_mixed_check_distance_mm")
    if config.match.enabled:
        assert not hasattr(config.build_match_sequence().config, "half_clamp_mixed_check_distance_mm")


def test_removed_half_clamp_mixed_prediction_config_is_rejected(tmp_path):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"]["half_clamp_mixed_check_distance_mm"] = 0.0
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="half_clamp_mixed_check_distance_mm"):
        load_runtime_config(path)


@pytest.mark.parametrize("key", ["breakup_backward_distance_m", "breakup_backward_speed_m_s"])
def test_removed_normal_breakup_retreat_keys_are_rejected(tmp_path, key):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    raw["match"][key] = 0.3
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_runtime_config(path)


@pytest.mark.parametrize("removed_key", [
    "twist_enabled",
    "gate_clearance",
    "nb_opening_actions",
    "cluster_relocate_distance_m",
    "transport_rotate_angular_velocity_rad_s",
    "safe_zone_orange_d2_to_final_speed_m_s",
    "safe_zone_d2_to_final_braking_distance_reduction_mm",
    "safe_zone_orange_d2_to_final_braking_distance_reduction_mm",
    "safe_zone_d2_to_final_braking_overrun_mm",
    "safe_zone_orange_d2_to_final_braking_overrun_mm",
])
def test_runtime_rejects_removed_match_options(tmp_path, removed_key):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"][removed_key] = 1
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))

    with pytest.raises(ValueError, match=f"Unknown keys.*{removed_key}"):
        load_runtime_config(path)
