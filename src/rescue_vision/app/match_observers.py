"""最新帧本地预览及远程观察发布；不参与正式流程运动决策。"""
from __future__ import annotations
import math
from threading import Event, Lock, Thread
from typing import Protocol
from rescue_vision.app.near_camera_preview import render_near_camera_preview
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.camera.viewer import OpenCvFrameViewer
from rescue_vision.localization import FusedPoseEstimate
from rescue_vision.perception.near_camera import NearCameraObservation
from rescue_vision.perception.types import TargetClass

class _MatchRemoteTransport(Protocol):
    def check_health(self) -> None: ...

    def submit_localization(
        self,
        estimate: FusedPoseEstimate | None,
        timestamp_ns: int,
    ) -> None: ...

    def submit(self, frame: object) -> None: ...


def _overlay_local_preview_status(
    frame: CameraFrame | None,
    *,
    state_text: str | None = None,
    reason_text: str | None = None,
    localization_lines: tuple[str, ...] | None = None,
    target_count_lines: tuple[str, ...] | None = None,
    contact_lines: tuple[str, ...] = (),
    process_timestamp_ms: float | None = None,
) -> CameraFrame | None:
    """在本地预览帧上叠加状态和定位信息；只修改显示副本。"""

    if frame is None or (
        state_text is None
        and reason_text is None
        and not localization_lines
        and not target_count_lines
        and not contact_lines
        and process_timestamp_ms is None
    ):
        return frame
    if process_timestamp_ms is not None:
        if (
            isinstance(process_timestamp_ms, bool)
            or not isinstance(process_timestamp_ms, (int, float))
            or not math.isfinite(float(process_timestamp_ms))
            or float(process_timestamp_ms) < 0.0
        ):
            raise ValueError(
                "process_timestamp_ms must be finite and non-negative when present."
            )
        process_timestamp_ms = float(process_timestamp_ms)
    import cv2

    image = frame.image_bgr.copy()
    image_width = int(image.shape[1])
    image_height = int(image.shape[0])
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.75
    thickness = 2
    margin = 12
    padding = 8
    half_panel_width = max(1, (image_width - 3 * margin) // 2)
    max_text_width = max(1, half_panel_width - 2 * padding)

    def fit_line(line: str) -> str:
        if cv2.getTextSize(line, font, scale, thickness)[0][0] <= max_text_width:
            return line
        suffix = "..."
        clipped = line
        while clipped and cv2.getTextSize(
            clipped + suffix, font, scale, thickness
        )[0][0] > max_text_width:
            clipped = clipped[:-1]
        return clipped + suffix if clipped else suffix


    def draw_panel(
        raw_lines: tuple[str, ...],
        *,
        right_aligned: bool,
        first_line_color: tuple[int, int, int],
        at_bottom: bool = False,
    ) -> None:
        if not raw_lines:
            return
        lines = tuple(fit_line(line) for line in raw_lines)
        line_sizes = tuple(
            cv2.getTextSize(line, font, scale, thickness) for line in lines
        )
        line_height = max(size[0][1] for size in line_sizes)
        line_baseline = max(size[1] for size in line_sizes)
        line_step = line_height + line_baseline + 8
        panel_width = min(
            half_panel_width,
            max(size[0][0] for size in line_sizes) + 2 * padding,
        )
        panel_height = min(image_height, padding + len(lines) * line_step + padding)
        panel_top = max(0, image_height - panel_height) if at_bottom else 0
        panel_left = (
            image_width - margin - panel_width
            if right_aligned
            else margin
        )
        cv2.rectangle(
            image,
            (panel_left, panel_top),
            (panel_left + panel_width, panel_top + panel_height),
            (20, 20, 20),
            cv2.FILLED,
        )
        text_y = panel_top + padding + line_height
        for index, (line, size) in enumerate(zip(lines, line_sizes, strict=True)):
            text_width = size[0][0]
            text_x = (
                panel_left + panel_width - padding - text_width
                if right_aligned
                else panel_left + padding
            )
            cv2.putText(
                image,
                line,
                (text_x, text_y),
                font,
                scale,
                first_line_color if index == 0 else (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )
            text_y += line_step

    draw_panel(
        tuple(
            line
            for line in (
                (
                    None
                    if process_timestamp_ms is None
                    else f"process_t={process_timestamp_ms:.1f}ms"
                ),
                None if state_text is None else f"state={state_text}",
                None if reason_text is None else f"reason={reason_text}",
            )
            if line is not None
        ),
        right_aligned=False,
        first_line_color=(0, 230, 255),
    )
    draw_panel(
        tuple(localization_lines or ()),
        right_aligned=True,
        first_line_color=(0, 230, 255),
    )
    draw_panel(
        tuple(target_count_lines or ()),
        right_aligned=False,
        first_line_color=(0, 230, 255),
        at_bottom=True,
    )
    draw_panel(contact_lines, right_aligned=True, first_line_color=(0, 120, 255), at_bottom=True)
    return CameraFrame(
        sequence=frame.sequence,
        timestamp_ns=frame.timestamp_ns,
        image_bgr=image,
        metadata=frame.metadata,
    )


class _LocalPreview:
    """同一后台线程显示主路感知帧并显示近场观测；检测独立发布，不占用控制循环。"""

    def __init__(self, *, title: str = "Match perception",
                 near_preview: bool = False) -> None:
        self._viewer = OpenCvFrameViewer(title)
        self._near_viewer = None if not near_preview else OpenCvFrameViewer("Match near detections")
        self._condition = Event()
        self._stop_event = Event()
        self._lock = Lock()
        self._pending_frame: tuple[
            CameraFrame | None,
            str | None,
            str | None,
            tuple[str, ...] | None,
            tuple[str, ...] | None,
            tuple[str, ...],
            float | None,
            CameraFrame | None,
            NearCameraObservation | None,
            tuple[TargetClass, ...] | None,
        ] | None = None
        self._worker_error: BaseException | None = None
        self._thread: Thread | None = None
        self._user_requested_stop = False

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Local preview is already started.")
        self._stop_event.clear()
        self._condition.clear()
        with self._lock:
            self._pending_frame = None
            self._worker_error = None
            self._user_requested_stop = False
        self._thread = Thread(
            target=self._worker_loop,
            name="rescue-20-point-local-preview",
            daemon=True,
        )
        try:
            self._thread.start()
        except BaseException:
            self._thread = None
            raise

    def submit(
        self,
        frame: CameraFrame | None,
        *,
        state_text: str | None = None,
        reason_text: str | None = None,
        localization_lines: tuple[str, ...] | None = None,
        target_count_lines: tuple[str, ...] | None = None,
        contact_lines: tuple[str, ...] = (),
        process_timestamp_ms: float | None = None,
        near_frame: CameraFrame | None = None,
        near_observation: NearCameraObservation | None = None,
        near_match_cargo: tuple[TargetClass, ...] | None = None,
    ) -> None:
        if frame is None and near_frame is None and near_match_cargo is None:
            return
        if frame is not None and not isinstance(frame, CameraFrame):
            raise TypeError("local preview frame must be a CameraFrame or None.")
        if near_frame is not None and not isinstance(near_frame, CameraFrame):
            raise TypeError("near preview frame must be a CameraFrame or None.")
        if process_timestamp_ms is not None:
            if (
                isinstance(process_timestamp_ms, bool)
                or not isinstance(process_timestamp_ms, (int, float))
                or not math.isfinite(float(process_timestamp_ms))
                or float(process_timestamp_ms) < 0.0
            ):
                raise ValueError(
                    "process_timestamp_ms must be finite and non-negative when present."
                )
            process_timestamp_ms = float(process_timestamp_ms)
        if self._thread is None:
            raise RuntimeError("Local preview is not started.")
        self._raise_worker_error()
        with self._lock:
            self._pending_frame = (
                frame,
                state_text,
                reason_text,
                localization_lines,
                target_count_lines,
                contact_lines,
                process_timestamp_ms,
                near_frame,
                near_observation,
                near_match_cargo,
            )
        self._condition.set()

    def check_health(self) -> None:
        if self._thread is None:
            raise RuntimeError("Local preview is not started.")
        self._raise_worker_error()

    @property
    def user_requested_stop(self) -> bool:
        with self._lock:
            return self._user_requested_stop

    def stop(self) -> None:
        thread = self._thread
        if thread is None:
            return
        self._stop_event.set()
        self._condition.set()
        thread.join(timeout=2.0)
        self._thread = None
        self._condition.clear()
        self._viewer.close()
        if self._near_viewer is not None:
            self._near_viewer.close()
        if thread.is_alive():
            raise RuntimeError("Local preview worker did not stop.")
        self._raise_worker_error()

    def _worker_loop(self) -> None:
        near_key = None
        near_image = None
        last_near_frame = None
        try:
            while not self._stop_event.is_set():
                self._condition.wait(timeout=0.1)
                self._condition.clear()
                with self._lock:
                    pending = self._pending_frame
                    self._pending_frame = None
                if pending is None:
                    continue
                (
                    frame,
                    state_text,
                    reason_text,
                    localization_lines,
                    target_count_lines,
                    contact_lines,
                    process_timestamp_ms,
                    near_frame,
                    near_observation,
                    near_match_cargo,
                ) = pending
                display_frame = _overlay_local_preview_status(
                    frame,
                    state_text=state_text,
                    reason_text=reason_text,
                    localization_lines=localization_lines,
                    target_count_lines=target_count_lines,
                    contact_lines=contact_lines,
                    process_timestamp_ms=process_timestamp_ms,
                )
                keep_displaying = True
                if display_frame is not None:
                    keep_displaying = self._viewer.show(display_frame.image_bgr)
                if near_frame is not None:
                    last_near_frame = near_frame
                if keep_displaying and self._near_viewer is not None and last_near_frame is not None:
                    raw = last_near_frame
                    key = (raw.sequence, raw.timestamp_ns, near_observation is not None, near_match_cargo)
                    if key != near_key:
                        near_image = render_near_camera_preview(
                            raw.image_bgr, near_observation, match_cargo=near_match_cargo,
                        )
                        near_key = key
                    assert near_image is not None
                    near_display = _overlay_local_preview_status(
                        CameraFrame(raw.sequence, raw.timestamp_ns, near_image, raw.metadata),
                        state_text=state_text, reason_text=reason_text, process_timestamp_ms=process_timestamp_ms,
                    )
                    assert near_display is not None
                    keep_displaying = self._near_viewer.show(near_display.image_bgr)
                if not keep_displaying:
                    with self._lock:
                        self._user_requested_stop = True
                    break
        except BaseException as exc:
            with self._lock:
                self._worker_error = exc
            self._stop_event.set()
        finally:
            self._viewer.close()
            if self._near_viewer is not None:
                self._near_viewer.close()

    def _raise_worker_error(self) -> None:
        with self._lock:
            error = self._worker_error
        if error is not None:
            raise RuntimeError("Local preview failed.") from error


def _publish_remote_match_state(
    remote_transport: _MatchRemoteTransport | None,
    *,
    pose: FusedPoseEstimate | None,
    timestamp_ns: int,
    rendered: object | None,
) -> None:
    """提交本周期最新定位和可选 perception 帧，不复制定位源。

    定位旁路暂不可用时提交 ``None``，观察端按 ``robot_localized=false``
    发布，不沿用过期坐标。
    """

    if remote_transport is None:
        return
    remote_transport.check_health()
    remote_transport.submit_localization(pose, timestamp_ns)
    if rendered is not None:
        remote_transport.submit(rendered)
