"""Pi parity capture file pairing and conversion without opening cameras."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest


@pytest.fixture
def capture():
    script = Path(__file__).resolve().parents[1] / "manual_tests/pi_camera_parity.py"
    spec = importlib.util.spec_from_file_location("pi_camera_parity", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pi_capture_saves_same_frame_metadata_and_production_bgr(capture, monkeypatch, tmp_path):
    config = tmp_path / "pi.yaml"
    config.write_text(
        "camera: {backend: rpicam_vid, csi_port: 0, image_size: [4,4], fps: 20, "
        "exposure_time_us: 2000, lens_position: 0.9687536954879761}\n"
        "near_camera: {backend: rpicam_vid, csi_port: 1, image_size: [4,4], fps: 20, "
        "exposure_time_us: 3500, lens_position: null}\n"
    )
    commands = []
    tuning = tmp_path / "imx708_wide.json"
    tuning.write_text("{}")
    monkeypatch.setattr(capture, "resolve_csi_camera_index", lambda port: 1 - port)
    monkeypatch.setattr(capture.subprocess, "run", lambda *args, **kwargs: None)

    def process(command, stdout, **kwargs):
        commands.append(command)
        raw_path = Path(command[command.index("--output") + 1])
        metadata_path = Path(command[command.index("--metadata") + 1])
        levels = [64, 88, 144]
        raw_path.write_bytes(b"".join(bytes([level]) * (128 * 4) + bytes([128]) * (128 * 2)
                                      for level in levels))
        metadata_path.write_text("".join(
            f"SensorTimestamp={1000000000 + sequence * 50000000}\n"
            f"ExposureTime={2000 + sequence}\nAnalogueGain={1 + sequence}.5\n"
            "ColourGains=[ 1.5, 1.25 ]\nScalerCrop=(0, 0)/4608x2592\n\n"
            for sequence in range(len(levels))
        ))
        stdout.write(f"INFO IPAProxy Using tuning file {tuning}\n".encode())
        stdout.flush()
        return SimpleNamespace(wait=lambda timeout: 0, poll=lambda: 0)

    monkeypatch.setattr(capture.subprocess, "Popen", process)
    output = tmp_path / "capture"
    capture.run_capture(SimpleNamespace(config=config, output=output, frames=3, every=2))

    assert commands[0][commands[0].index("--camera") + 1] == "1"
    assert commands[1][commands[1].index("--camera") + 1] == "0"
    assert "--gain" not in commands[0] and "--lens-position" not in commands[1]
    assert str(tuning) in json.loads((output / "tuning_sha256.json").read_text())
    for role, requested_exposure in (("main", 2000), ("near", 3500)):
        session = output / role
        first, third = [json.loads(line) for line in (session / "frames.jsonl").read_text().splitlines()]
        assert (first["sequence"], third["sequence"]) == (0, 2)
        assert third["timestamp_ns"] - first["timestamp_ns"] == 100_000_000
        assert third["metadata"]["exposure_time_us"] == 2002
        assert third["metadata"]["analogue_gain"] == 3.5
        assert third["metadata"]["colour_gain_blue"] == 1.25
        assert third["metadata"]["scaler_crop_libcamera"] == "(0, 0)/4608x2592"
        assert third["metadata"]["requested_exposure_time_us"] == requested_exposure
        pixels = cv2.imread(str(session / third["image_path"]))
        np.testing.assert_array_equal(pixels, np.full((4, 4, 3), 149, np.uint8))


@pytest.mark.parametrize("size, timestamps", [
    (768, [100, 200]), (769, [100]), (1536, [100, 100]),
])
def test_pi_capture_rejects_incomplete_or_unordered_pairing(capture, tmp_path, size, timestamps):
    source = capture.RpicamSource(image_size=(4, 4))
    (tmp_path / "near.yuv").write_bytes(bytes(size))
    (tmp_path / "near.metadata.txt").write_text(
        "".join(f"SensorTimestamp={timestamp}\n\n" for timestamp in timestamps)
    )
    with pytest.raises(ValueError, match="extra bytes|must increase"):
        capture.convert_capture(source, tmp_path, config_snapshot={}, role="near", every=1)
    assert not (tmp_path / "near").exists()
