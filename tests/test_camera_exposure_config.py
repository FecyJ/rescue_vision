from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.manual_capture import build_camera_pipeline
from rescue_vision.camera.picamera2_source import Picamera2Source
from rescue_vision.camera.rpicam_source import RpicamSource
from rescue_vision.config import load_runtime_config


@pytest.mark.parametrize(("name", "main_exposure_us", "near_exposure_us"), [
    ("match", 4000, 3500), ("jetson.match", 4000, 3500),
])
def test_runtime_profiles_fix_main_and_near_shutter(name, main_exposure_us, near_exposure_us) -> None:
    config = load_runtime_config(f"configs/runtime.{name}.yaml")
    assert config.camera.exposure_time_us == main_exposure_us
    assert config.camera.fps == 20
    assert config.near_camera.exposure_time_us == near_exposure_us
    assert config.near_camera.fps == 20


@pytest.mark.parametrize("section", ["camera", "near_camera"])
@pytest.mark.parametrize("exposure", [None, 1000, 2000, 3333, "omitted"])
def test_exposure_loads_independently_or_preserves_auto_default(tmp_path, section, exposure) -> None:
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    if exposure == "omitted":
        raw[section].pop("exposure_time_us")
    else:
        raw[section]["exposure_time_us"] = exposure
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path)
    assert getattr(config, section).exposure_time_us == (None if exposure == "omitted" else exposure)
    other = "near_camera" if section == "camera" else "camera"
    assert getattr(config, other).exposure_time_us == (4000 if other == "camera" else 3500)


@pytest.mark.parametrize("section", ["camera", "near_camera"])
@pytest.mark.parametrize("exposure", [0, -1, True, 2000.5, "2000"])
def test_exposure_rejects_invalid_configuration(tmp_path, section, exposure) -> None:
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw[section]["exposure_time_us"] = exposure
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"{section}.exposure_time_us"):
        load_runtime_config(path)


@pytest.mark.parametrize("source_class", [Picamera2Source, RpicamSource])
@pytest.mark.parametrize("exposure", [0, -1])
def test_source_rejects_nonpositive_exposure(source_class, exposure) -> None:
    with pytest.raises(ValueError, match=f"exposure_time_us.*{exposure}"):
        source_class(exposure_time_us=exposure)


@pytest.mark.parametrize("backend, source_class", [
    ("rpicam_vid", RpicamSource), ("picamera2", Picamera2Source),
])
def test_production_camera_pipeline_passes_fixed_exposure_without_opening_camera(backend, source_class) -> None:
    config = load_runtime_config("configs/runtime.match.yaml")
    config = replace(config, camera=replace(config.camera, backend=backend, csi_port=0,
        lens_position=1.0), geometry=replace(config.geometry, intrinsics_enabled=False,
        ground_mapping_enabled=False))
    pipeline = build_camera_pipeline(config)
    assert isinstance(pipeline.source, source_class)
    assert pipeline.source.exposure_time_us == 4000
