from __future__ import annotations

import json
from io import StringIO
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from rescue_vision.calibration import capture_extrinsics_charuco as charuco
from rescue_vision.calibration import capture_extrinsics_ground as ground
from rescue_vision.calibration import capture_chessboard_images as chessboard
from rescue_vision.calibration.calibrate_extrinsics_ground import (
    load_board_calibration,
)
from rescue_vision.calibration.capture_extrinsics_ground import (
    CapturedBoardImage,
    build_board_calibration_document,
    capture_role,
    edge_margin_document,
    parse_args,
    parse_global_coordinate,
    prompt_capture_count,
    prompt_edge_margins,
)
from rescue_vision.camera.frame import CameraFrame


@pytest.mark.parametrize("module", [ground, charuco])
@pytest.mark.parametrize("trigger", ["terminal", "no_display", "window_return", "keypad_enter", "preview_terminal"])
def test_board_capture_uses_the_configured_jetson_source(module, trigger, tmp_path, monkeypatch, capsys):
    metadata = {
        "camera_backend": "jetson", "sensor_id": 1, "sensor_mode": 1,
        "rotation_deg": 180, "focus_position": 410,
    }
    if module is charuco:
        board = charuco.create_charuco_board((12, 9), 15, 10, "DICT_4X4_100")
        draw = getattr(board, "generateImage", None) or board.draw
        gray = draw((960, 720), marginSize=32)
    else:
        squares = (np.indices((9, 12)).sum(axis=0) % 2 * 255).astype(np.uint8)
        board = cv2.resize(squares, (720, 540), interpolation=cv2.INTER_NEAREST)
        gray = cv2.copyMakeBorder(board, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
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

    monkeypatch.setattr(module, "build_camera_source", build_source)
    monkeypatch.setattr(module, "prompt_edge_margins", lambda: (0, 0))
    monkeypatch.setattr(module, "prompt_capture_count", lambda: 4)
    monkeypatch.setattr(module, "prompt_global_coordinate", lambda *a, **kw: (100, 200))
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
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

    module.main(args)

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


def test_capture_document_loads_directly_in_ground_solver(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    coordinates = [(100.0, 200.0), (300.0, 200.0), (100.0, 400.0), (200.0, 300.0)]
    records = [
        CapturedBoardImage(
            name=f"station_{index:02d}",
            image_path=images_dir / f"board_{index:02d}.png",
            reference_outer_corner_global_mm=coordinates[index - 1],
            role="holdout" if index == 4 else "fit",
            sharpness=100.0 + index,
        )
        for index in range(1, 5)
    ]
    document = build_board_calibration_document(
        tmp_path,
        square_size_mm=15.0,
        long_margin_mm=20.0,
        short_margin_mm=18.0,
        detected_corner_order="reference_first",
        images=records,
    )
    path = tmp_path / "board_calibration.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    loaded = load_board_calibration(path)

    assert loaded.reference == "lower_left_outer_corner"
    assert loaded.edge_margin_mm == pytest.approx((20.0, 20.0, 18.0, 18.0))
    assert loaded.images[0].reference_inner_corner_field_mm == pytest.approx(
        [120.0, 218.0]
    )
    assert document["images"][0]["image"] == "images/board_01.png"
