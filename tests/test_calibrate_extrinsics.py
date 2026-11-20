from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import cv2

import rescue_vision.calibration.calibrate_extrinsics_ground as ground_module
from rescue_vision.calibration.calibrate_extrinsics_ground import (
    BoardImageSpec,
    estimate_planar_pose,
    field_points_to_robot_ground,
    fit_station_robust_homography,
    ground_calibration_frame_metadata,
    load_configured_intrinsics,
    load_board_calibration,
    load_intrinsics,
    pose_ground_homography,
    validate_capture_session,
)
from rescue_vision.calibration.charuco_board import charuco_points_field_mm, create_charuco_board
from rescue_vision.geometry.camera_model import (
    CameraCalibration,
    CameraModelType,
)


@pytest.mark.parametrize(
    ("model", "distortion"),
    [
        ("pinhole", [0, 0, 0, 0, 0]),
        ("pinhole_rational", [0] * 8),
        ("fisheye", [0, 0, 0, 0]),
    ],
)
def test_ground_calibration_loads_all_intrinsic_models(
    tmp_path, model: str, distortion: list[int]
) -> None:
    document = {
        "calibration_id": "test",
        "model_type": model,
        "image_size": [32, 24],
        "camera_matrix": np.eye(3).tolist(),
        "distortion": distortion,
        "new_camera_matrix": np.eye(3).tolist(),
        "quality": {"usable": True},
    }
    path = tmp_path / "intrinsics.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    loaded, original = load_intrinsics(path)
    assert loaded.model is CameraModelType(model)
    assert original == document


def test_ground_calibration_rejects_unusable_intrinsics(tmp_path) -> None:
    document = {
        "calibration_id": "test",
        "model_type": "pinhole",
        "image_size": [32, 24],
        "camera_matrix": np.eye(3).tolist(),
        "distortion": [0, 0, 0, 0, 0],
        "new_camera_matrix": np.eye(3).tolist(),
        "quality": {"usable": False},
    }
    path = tmp_path / "intrinsics.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="marked unusable"):
        load_intrinsics(path)


def test_ground_calibration_uses_intrinsics_path_from_runtime_config(
    tmp_path,
) -> None:
    intrinsics_document = {
        "calibration_id": "runtime-selected",
        "model_type": "pinhole",
        "image_size": [32, 24],
        "camera_matrix": np.eye(3).tolist(),
        "distortion": [0, 0, 0, 0, 0],
        "new_camera_matrix": np.eye(3).tolist(),
        "quality": {"usable": True},
    }
    intrinsics_path = tmp_path / "selected_calibration.json"
    intrinsics_path.write_text(
        json.dumps(intrinsics_document),
        encoding="utf-8",
    )
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(
        "camera:\n"
        "  backend: rpicam_vid\n"
        "  image_size: [32, 24]\n"
        "  fps: 20\n"
        "  lens_position: 1.0\n"
        "geometry:\n"
        "  intrinsics_enabled: true\n"
        "  intrinsics_path: selected_calibration.json\n",
        encoding="utf-8",
    )

    resolved_path, camera_model, loaded_document = load_configured_intrinsics(
        config_path
    )

    assert resolved_path == intrinsics_path.resolve()
    assert camera_model.calibration.calibration_id == "runtime-selected"
    assert camera_model.image_size == (32, 24)
    assert loaded_document == intrinsics_document


def test_ground_calibration_rejects_disabled_runtime_intrinsics(tmp_path) -> None:
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(
        "camera:\n"
        "  backend: rpicam_vid\n"
        "  image_size: [32, 24]\n"
        "  fps: 20\n"
        "  lens_position: 1.0\n"
        "geometry:\n"
        "  intrinsics_enabled: false\n"
        "  intrinsics_path: null\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="intrinsics_enabled=false"):
        load_configured_intrinsics(config_path)


def test_planar_pose_and_homography_recover_known_geometry() -> None:
    ground = np.array(
        [[-200.0, -150.0], [200.0, -150.0], [200.0, 150.0], [-200.0, 150.0]]
    )
    camera_matrix = np.array(
        [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]]
    )
    rotation = np.diag([1.0, -1.0, -1.0])
    rvec, _ = cv2.Rodrigues(rotation)
    translation = np.array([[0.0], [0.0], [1000.0]])
    objects = np.column_stack((ground, np.zeros(len(ground))))
    pixels, _ = cv2.projectPoints(
        objects,
        rvec,
        translation,
        camera_matrix,
        np.zeros((4, 1)),
    )

    _, estimated_t, estimated_r, camera_position, rmse = estimate_planar_pose(
        ground,
        pixels.reshape(-1, 2),
        camera_matrix,
    )
    assert rmse < 2e-6
    assert camera_position[2, 0] > 0.0
    ground_to_image, image_to_ground = pose_ground_homography(
        estimated_r,
        estimated_t,
        camera_matrix,
    )
    assert ground_to_image @ image_to_ground == pytest.approx(np.eye(3))


def test_planar_pose_rejects_all_physically_invalid_candidates(
    monkeypatch,
) -> None:
    def invalid_pose(*_args, **_kwargs):
        return (
            True,
            [np.zeros((3, 1))],
            [np.array([[0.0], [0.0], [1000.0]])],
            None,
        )

    monkeypatch.setattr(ground_module.cv2, "solvePnPGeneric", invalid_pose)
    with pytest.raises(RuntimeError, match="physically invalid"):
        estimate_planar_pose(
            np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float),
            np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float),
            np.eye(3),
        )


def test_pose_homography_rejects_zero_normalization_scale() -> None:
    with pytest.raises(ValueError, match="normalization scale"):
        pose_ground_homography(
            np.eye(3),
            np.array([1.0, 2.0, 0.0]),
            np.eye(3),
        )


def _board_calibration_document() -> dict:
    coordinates = [(100.0, 200.0), (300.0, 200.0), (100.0, 400.0), (200.0, 300.0)]
    return {
        "coordinate_frame": ground_calibration_frame_metadata(),
        "board": {
            "board_type": "charuco",
            "chessboard_size_squares": [7, 5],
            "marker_size_mm": 10.0,
            "dictionary": "DICT_4X4_100",
            "printed_face": "camera",
            "board_rotation_degrees": 0,
            "square_size_mm": 15.0,
            "reference": "opencv_board_origin_outer_corner",
            "edge_margin_mm": {
                "left": 20.0,
                "right": 20.0,
                "bottom": 18.0,
                "top": 18.0,
            },
        },
        "images": [
            {
                "name": f"station_{index}",
                "image": f"images/board_{index}.png",
                "board_origin_outer_corner_global_mm": [
                    coordinates[index - 1][0],
                    coordinates[index - 1][1],
                ],
                "role": "holdout" if index == 4 else "fit",
            }
            for index in range(1, 5)
        ],
    }


def test_board_calibration_loads_global_positions_and_margins(tmp_path) -> None:
    path = tmp_path / "board_calibration.json"
    document = _board_calibration_document()
    path.write_text(json.dumps(document), encoding="utf-8")

    loaded = load_board_calibration(path)

    assert loaded.square_size_mm == pytest.approx(15.0)
    assert loaded.edge_margin_mm == pytest.approx((20.0, 20.0, 18.0, 18.0))
    assert len(loaded.images) == 4
    assert loaded.images[0].image_path == (tmp_path / "images/board_1.png").resolve()
    assert loaded.images[-1].role == "holdout"


@pytest.mark.parametrize("board_type", [None, "chessboard"])
def test_ground_solver_requires_charuco_board(tmp_path, board_type) -> None:
    path = tmp_path / "board_calibration.json"
    document = _board_calibration_document()
    if board_type is None:
        del document["board"]["board_type"]
    else:
        document["board"]["board_type"] = board_type
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="require board.board_type='charuco'"):
        load_board_calibration(path)


def test_board_calibration_rejects_collinear_fit_stations(tmp_path) -> None:
    path = tmp_path / "board_calibration.json"
    document = _board_calibration_document()
    for index, item in enumerate(document["images"][:3]):
        item["board_origin_outer_corner_global_mm"] = [float(index * 100), 200.0]
    document["images"][3]["board_origin_outer_corner_global_mm"] = [50.0, 200.0]
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="span two field dimensions"):
        load_board_calibration(path)


def test_field_to_robot_mapping_preserves_declared_right_handed_axes() -> None:
    field = np.array([[100.0, 200.0], [-50.0, 0.0]])

    robot = field_points_to_robot_ground(field)

    assert np.allclose(robot, [[200.0, -100.0], [0.0, 50.0]])


def test_multiple_board_positions_recover_known_pose() -> None:
    camera_matrix = np.array(
        [[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]]
    )
    rotation = np.diag([1.0, -1.0, -1.0])
    rvec, _ = cv2.Rodrigues(rotation)
    translation = np.array([[0.0], [0.0], [1800.0]])

    field_references = [
        (-600.0, 500.0),
        (300.0, 500.0),
        (-600.0, 1100.0),
        (300.0, 1100.0),
    ]
    board = create_charuco_board((7, 5), 15.0, 10.0, "DICT_4X4_100")
    robot_points = np.concatenate(
        [
            field_points_to_robot_ground(
                charuco_points_field_mm(board, range(24), reference, (0.0, 0.0, 0.0, 0.0), 0)
            )
            for reference in field_references
        ],
        axis=0,
    )
    object_points = np.column_stack(
        (robot_points, np.zeros(len(robot_points), dtype=np.float64))
    )
    pixels, _ = cv2.projectPoints(
        object_points,
        rvec,
        translation,
        camera_matrix,
        np.zeros((4, 1)),
    )
    pixels = pixels.reshape(-1, 2)

    _, estimated_t, estimated_r, camera_position, rmse = estimate_planar_pose(
        robot_points,
        pixels,
        camera_matrix,
        prefer_iterative=True,
    )

    assert estimated_t == pytest.approx(translation, abs=1e-6)
    assert estimated_r == pytest.approx(rotation, abs=1e-6)
    assert camera_position.reshape(3) == pytest.approx(
        [0.0, 0.0, 1800.0], abs=1e-6
    )
    assert rmse < 1e-6


def _synthetic_observation(
    name: str,
    origin: tuple[float, float],
    ground_to_image: np.ndarray,
    *,
    corrupt: bool = False,
) -> ground_module.BoardObservation:
    local = np.asarray(
        [[x, y] for y in np.linspace(0.0, 120.0, 4) for x in np.linspace(0.0, 160.0, 5)],
        dtype=np.float64,
    )
    ground = local + np.asarray(origin, dtype=np.float64)
    pixels = ground_module.transform_points(ground, ground_to_image)
    if corrupt:
        pixels = pixels + np.column_stack(
            (np.linspace(80.0, 180.0, len(pixels)), np.linspace(-120.0, 90.0, len(pixels)))
        )
    spec = BoardImageSpec(
        image_path=Path(f"/{name}.png"),
        role="fit",
        name=name,
        reference_corner_field_mm=origin,
    )
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    return ground_module.BoardObservation(
        spec=spec,
        image=image,
        undistorted_image=image,
        raw_pixels=pixels.copy(),
        undistorted_pixels=pixels,
        field_points_mm=ground.copy(),
        robot_points_mm=ground,
        sharpness=100.0,
        corner_ids=np.arange(len(pixels)),
    )


def test_station_robust_fit_rejects_one_systematically_bad_station() -> None:
    ground_to_image = np.array(
        [[0.7, 0.03, 500.0], [-0.02, 0.65, 300.0], [0.00002, 0.00004, 1.0]],
        dtype=np.float64,
    )
    observations = [
        _synthetic_observation("left", (-500.0, 400.0), ground_to_image),
        _synthetic_observation("right", (300.0, 400.0), ground_to_image),
        _synthetic_observation("far", (-100.0, 1200.0), ground_to_image),
        _synthetic_observation("bad", (0.0, 800.0), ground_to_image, corrupt=True),
    ]

    result = fit_station_robust_homography(
        observations,
        threshold_px=2.0,
        maximum_corners_per_station=12,
    )

    assert set(result.valid_station_names) == {"left", "right", "far"}
    assert result.station_metrics["bad"]["valid"] is False
    assert len(result.pose_ground_points_mm) <= 36
    assert result.worst_leave_one_out_mean_error_mm < 1e-3


@pytest.mark.parametrize("good_count", [0, 1, 3, 7, 11])
@pytest.mark.parametrize("maximum_corners", [12, 20])
def test_station_robust_fit_retains_each_qualified_point(
    good_count: int, maximum_corners: int,
) -> None:
    ground_to_image = np.array(
        [[0.7, 0.03, 500.0], [-0.02, 0.65, 300.0], [0.00002, 0.00004, 1.0]],
        dtype=np.float64,
    )
    partial = _synthetic_observation("near", (0.0, 100.0), ground_to_image)
    partial.undistorted_pixels[good_count:] += [100.0, -80.0]
    observations = [
        partial,
        _synthetic_observation("left", (-500.0, 400.0), ground_to_image),
        _synthetic_observation("right", (300.0, 400.0), ground_to_image),
        _synthetic_observation("far", (-100.0, 1200.0), ground_to_image),
    ]

    result = fit_station_robust_homography(
        observations,
        threshold_px=2.0,
        maximum_corners_per_station=maximum_corners,
    )

    assert result.full_inliers[:20].tolist() == (
        [True] * good_count + [False] * (20 - good_count)
    )
    assert result.station_metrics["near"]["inlier_count"] == good_count
    assert result.station_metrics["near"]["valid"] is (good_count > 0)
    assert ("near" in result.valid_station_names) is (good_count > 0)
    assert len(result.pose_ground_points_mm) == 3 * maximum_corners + good_count
    assert result.worst_leave_one_out_mean_error_mm < 1e-3


def test_station_robust_fit_reconsiders_points_after_refinement(monkeypatch) -> None:
    ground_to_image = np.array(
        [[0.7, 0.03, 500.0], [-0.02, 0.65, 300.0], [0.00002, 0.00004, 1.0]],
        dtype=np.float64,
    )
    observations = [
        _synthetic_observation("near", (0.0, 100.0), ground_to_image),
        _synthetic_observation("left", (-500.0, 400.0), ground_to_image),
        _synthetic_observation("right", (300.0, 400.0), ground_to_image),
        _synthetic_observation("middle", (0.0, 450.0), ground_to_image),
    ]
    initial_model = ground_to_image.copy()
    initial_model[0, 1] += 0.01
    initial_model[0, 2] -= 6.0
    find_homography = cv2.findHomography

    def initial_then_refine(*args, **kwargs):
        if kwargs.get("method") == cv2.RANSAC:
            return initial_model, None
        return find_homography(*args, **kwargs)

    monkeypatch.setattr(ground_module.cv2, "findHomography", initial_then_refine)
    initial_errors = np.linalg.norm(
        ground_module.transform_points(observations[0].robot_points_mm, initial_model)
        - observations[0].undistorted_pixels,
        axis=1,
    )
    assert np.all(initial_errors > 2.0)

    result = fit_station_robust_homography(
        observations,
        threshold_px=2.0,
        maximum_corners_per_station=20,
    )

    assert np.all(result.full_inliers)
    assert result.station_metrics["near"]["inlier_count"] == 20
    assert "near" in result.valid_station_names
    assert len(result.pose_ground_points_mm) == 80


def test_capture_session_rejects_lens_position_mismatch(tmp_path) -> None:
    path = tmp_path / "board_calibration.json"
    document = _board_calibration_document()
    path.write_text(json.dumps(document), encoding="utf-8")
    board = load_board_calibration(path)
    (tmp_path / "session.json").write_text(
        json.dumps(
            {
                "image_size": [640, 480],
                "lens_position": 1.5,
                "pixel_format": "RGB888",
                "camera_model": "imx708_wide",
                "sensor_pixel_array_size": [4608, 2592],
                "scaler_crop": [0, 0, 4608, 2592],
                "square_size_mm": 15.0,
                "long_margin_mm": 20.0,
                "short_margin_mm": 18.0,
                "board_type": "charuco",
                "chessboard_size_squares": [7, 5],
                "marker_size_mm": 10.0,
                "dictionary": "DICT_4X4_100",
                "minimum_charuco_corners": 8,
                "board_rotation_degrees": 0,
                "printed_face": "camera",
            }
        ),
        encoding="utf-8",
    )
    calibration = CameraCalibration(
        calibration_id="session_test",
        model=CameraModelType.PINHOLE,
        image_size=(640, 480),
        K=np.eye(3),
        D=np.zeros(5),
        new_K=np.eye(3),
        lens_position=1.0,
        camera_model="imx708_wide",
        sensor_pixel_array_size=(4608, 2592),
        scaler_crop=(0, 0, 4608, 2592),
    )

    with pytest.raises(ValueError, match="lens_position"):
        validate_capture_session(board, calibration)

    session = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))
    session["lens_position"] = 1.0
    (tmp_path / "session.json").write_text(json.dumps(session), encoding="utf-8")
    assert validate_capture_session(board, calibration)["lens_position"] == 1.0
