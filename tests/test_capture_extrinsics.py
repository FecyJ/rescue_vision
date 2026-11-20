from __future__ import annotations

import json
from io import StringIO
from itertools import count
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from rescue_vision.calibration import capture_extrinsics_charuco as charuco
from rescue_vision.calibration import capture_chessboard_images as chessboard
from rescue_vision.calibration.calibrate_extrinsics_ground import (
    BoardCalibrationSpec,
    validate_capture_session,
)
from rescue_vision.calibration.capture_extrinsics_charuco import (
    capture_role,
    edge_margin_document,
    parse_args,
    parse_global_coordinate,
    prompt_capture_count,
    prompt_edge_margins,
)
from rescue_vision.camera.calibration_binding import JetsonCalibrationBinding
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.geometry.camera_model import CameraCalibration, CameraModelType


@pytest.mark.parametrize("trigger", ["terminal", "no_display", "window_return", "keypad_enter", "preview_terminal"])
def test_charuco_capture_uses_the_configured_jetson_source(trigger, tmp_path, monkeypatch, capsys):
    metadata = {
        "camera_backend": "jetson", "sensor_id": 1, "sensor_mode": 1,
        "rotation_deg": 180, "focus_position": 410,
    }
    board = charuco.create_charuco_board((12, 9), 15, 10, "DICT_4X4_100")
    draw = getattr(board, "generateImage", None) or board.draw
    gray = draw((960, 720), marginSize=32)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    events = []
    sequences = count()

    def build_source(settings):
        assert (settings.backend, settings.sensor_id, settings.sensor_mode) == ("jetson", 1, 1)
        assert settings.rotation_deg == 180 and settings.focus_position == 410
        assert settings.exposure_time_us == 4000 and settings.image_size == (2304, 1296)
        return SimpleNamespace(
            image_size=(image.shape[1], image.shape[0]),
            start=lambda: events.append("start"),
            stop=lambda: events.append("stop"),
            read=lambda: CameraFrame(next(sequences), 100, image, metadata),
        )

    monkeypatch.setattr(charuco, "build_camera_source", build_source)
    monkeypatch.setattr(charuco, "prompt_edge_margins", lambda: (0, 0))
    monkeypatch.setattr(charuco, "prompt_capture_count", lambda: 4)
    monkeypatch.setattr(charuco, "prompt_global_coordinate", lambda *a, **kw: (100, 200))
    monkeypatch.setattr(charuco.time, "sleep", lambda seconds: None)
    args = ["--session", str(tmp_path / "session")]
    if trigger in {"terminal", "no_display"}:
        def unavailable_window(*args):
            if trigger == "terminal":
                pytest.fail("--terminal should skip creating a window")
            raise cv2.error("Can't initialize GTK backend")

        monkeypatch.setattr(cv2, "namedWindow", unavailable_window)
        if trigger == "terminal":
            args.append("--terminal")
        lines = iter(("", "q"))
        monkeypatch.setattr("builtins.input", lambda prompt: next(lines))
    else:
        first_key = {"window_return": 0xFF0D, "keypad_enter": 0xFF8D, "preview_terminal": -1}[trigger]
        keys = iter((first_key, ord("q")))
        stdin = StringIO("\n" if trigger == "preview_terminal" else "")
        monkeypatch.setattr(stdin, "isatty", lambda: True)
        monkeypatch.setattr(chessboard.sys, "stdin", stdin)
        monkeypatch.setattr(chessboard.select, "select", lambda *_: ([stdin] if trigger == "preview_terminal" else [], [], []))
        monkeypatch.setattr(cv2, "waitKeyEx", lambda delay: next(keys))
        for window_function in ("namedWindow", "imshow", "destroyWindow"):
            monkeypatch.setattr(cv2, window_function, lambda *args: None)

    charuco.main(args)

    if trigger == "no_display":
        output = capsys.readouterr().out
        assert "改用终端按 Enter 拍摄" in output
        assert "Can't initialize GTK backend" in output
    session = tmp_path / "session"
    recorded = json.loads((session / "session.json").read_text())
    assert {key: recorded[key] for key in metadata} == metadata
    board_json = json.loads((session / "board_calibration.json").read_text())
    assert len(board_json["images"]) == 1
    saved_image = cv2.imread(str(session / board_json["images"][0]["image"]))
    np.testing.assert_array_equal(saved_image, image)
    assert events == ["start", "stop"]
    if trigger == "terminal":
        # Validate capture metadata against matching Jetson intrinsics, as the solver does.
        spec = BoardCalibrationSpec(
            source_path=session / "board_calibration.json",
            square_size_mm=15.0,
            edge_margin_mm=(0.0, 0.0, 0.0, 0.0),
            images=(),
            chessboard_size_squares=(12, 9),
            marker_size_mm=10.0,
            dictionary_name="DICT_4X4_100",
            minimum_charuco_corners=8,
            board_rotation_degrees=0,
        )
        calibration = CameraCalibration(
            calibration_id="jetson_test",
            model=CameraModelType.PINHOLE,
            image_size=(image.shape[1], image.shape[0]),
            K=np.eye(3),
            D=np.zeros(5),
            new_K=np.eye(3),
            jetson_binding=JetsonCalibrationBinding.from_metadata(metadata),
        )
        assert validate_capture_session(spec, calibration)["pixel_format"] == "BGR"


def test_prompt_margins_and_count_are_interactive_but_hardware_free() -> None:
    values = iter(["20", "18"])
    assert prompt_edge_margins(input_fn=lambda _prompt: next(values)) == (
        20.0,
        18.0,
    )

    count_values = iter(["2", "six", "4"])
    assert prompt_capture_count(input_fn=lambda _prompt: next(count_values)) == 4


def test_parse_args_terminal_flag_defaults_off() -> None:
    assert parse_args([]).terminal is False
    assert parse_args(["--terminal"]).terminal is True


def test_coordinate_parser_accepts_space_and_comma_forms() -> None:
    assert parse_global_coordinate("300 800") == (300.0, 800.0)
    assert parse_global_coordinate("-120.5, 60") == (-120.5, 60.0)
    with pytest.raises(ValueError, match="两个数字"):
        parse_global_coordinate("300")


def test_edge_margins_expand_to_solver_schema() -> None:
    assert edge_margin_document(20.0, 18.0) == {
        "left": 20.0,
        "right": 20.0,
        "bottom": 18.0,
        "top": 18.0,
    }
    with pytest.raises(ValueError, match="non-negative"):
        edge_margin_document(-1.0, 18.0)


def test_capture_role_reserves_last_image_for_holdout() -> None:
    assert [capture_role(index, 4) for index in range(4)] == [
        "fit",
        "fit",
        "fit",
        "holdout",
    ]
    with pytest.raises(ValueError, match="index"):
        capture_role(4, 4)
