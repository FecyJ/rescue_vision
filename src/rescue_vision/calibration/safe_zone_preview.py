"""Live safe-zone preview and terminal input for extrinsic sample capture."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import select
import sys
from time import monotonic_ns

import cv2

from rescue_vision.calibration.safe_zone_samples import assign_safe_zone_color, validate_camera_binding
from rescue_vision.camera.frame import CameraFrame, FrameSource
from rescue_vision.camera.record_cli import undistort_camera_frame
from rescue_vision.camera.viewer import OpenCvFrameViewer
from rescue_vision.geometry.camera_model import CameraModel
from rescue_vision.perception import TargetPoseDetector, render_target_observations
from rescue_vision.perception.field_feature_types import FieldFeatureDetectionResult, SafeZoneColor


class SafeZoneCapturePreview:
    """Keep GUI operations on the calling thread; borrow the capture source and detector."""

    def __init__(self, source: FrameSource, detector: TargetPoseDetector,
                 camera_model: CameraModel, *, binding: Mapping[str, object],
                 raw_inference: bool, frame_count: int,
                 safe_zone_color: SafeZoneColor = SafeZoneColor.RED) -> None:
        self.source = source
        self.detector = detector
        self.camera_model = camera_model
        self.binding = binding
        self.raw_inference = raw_inference
        self.frame_count = frame_count
        self.safe_zone_color = safe_zone_color
        self.viewer = OpenCvFrameViewer("Safe-zone capture | Q/Esc: quit")
        self._has_image = False

    def show(self, frame: CameraFrame, features: FieldFeatureDetectionResult, status: str) -> None:
        features = assign_safe_zone_color(features, self.safe_zone_color)
        if frame.metadata.get("image_coordinate_system", "raw_pixel") == "raw_pixel":
            frame = undistort_camera_frame(frame, camera_model=self.camera_model)
        image = render_target_observations(frame.image_bgr, (),
                                           field_features=replace(features, center_cross=None))
        for zone in features.safe_zones:
            cv2.putText(image, f"safe_zone {zone.physical_color.value} {zone.confidence:.2f}",
                        (round(zone.box.x_min), max(20, round(zone.box.y_min) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2, cv2.LINE_AA)
        latency_ms = (features.result_timestamp_ns - features.capture_timestamp_ns) / 1e6
        cv2.putText(image, f"{status} | frame={features.frame_sequence} "
                    f"zones={len(features.safe_zones)} latency={latency_ms:.0f} ms",
                    (16, 28), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2, cv2.LINE_AA)
        self._has_image = True
        if not self.viewer.show(image) or cv2.getWindowProperty(self.viewer.title, cv2.WND_PROP_VISIBLE) < 1:
            raise KeyboardInterrupt

    def show_sample(self, frame: CameraFrame, features: FieldFeatureDetectionResult, count: int) -> None:
        """Display the already-persisted sample; never run a second inference."""
        self.show(frame, features, f"Collecting {count}/{self.frame_count}")

    def prompt(self, text: str) -> str:
        """Poll canonical terminal input while continuously detecting/displaying new frames."""
        print(text, end="", flush=True)
        last_received_ns = monotonic_ns()
        while True:
            # Pump GUI events even when the camera temporarily has no new frame.
            if self._has_image:
                key = cv2.waitKey(1) & 0xFF
                if key in {27, ord("q"), ord("Q")} or cv2.getWindowProperty(self.viewer.title, cv2.WND_PROP_VISIBLE) < 1:
                    raise KeyboardInterrupt
            readable, _, _ = select.select((sys.stdin,), (), (), 0.0)
            if readable:
                line = sys.stdin.readline()
                if not line:
                    raise EOFError
                return line.strip()
            try:
                raw = self.source.read(timeout=.05)
            except TimeoutError:
                if monotonic_ns() - last_received_ns > 3_000_000_000:
                    raise TimeoutError("安全区预览超过 3 s 没有新帧")
                continue
            last_received_ns = monotonic_ns()
            validate_camera_binding(self.camera_model, self.binding, raw.metadata.get("lens_position"))
            frame = raw if self.raw_inference else undistort_camera_frame(raw, camera_model=self.camera_model)
            result = self.detector.detect(frame, frame.image_bgr)
            self.show(frame, result.field_features, "Enter robot pose in terminal")

    def close(self) -> None:
        self.viewer.close()
