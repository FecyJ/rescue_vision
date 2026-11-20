"""误夹恢复事件的同帧原图、标记图与诊断旁路；不参与运动决策。"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from queue import Empty, Full, Queue
import re
from threading import Event, Thread
from typing import TYPE_CHECKING

import cv2
import numpy as np

from rescue_vision.app.near_camera_preview import render_near_camera_preview
from rescue_vision.app.near_gripper import near_cargo_presence_targets
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.perception.near_camera import (
    NearCameraObservation,
)
from rescue_vision.perception.types import TargetClass

if TYPE_CHECKING:
    from rescue_vision.app.match import MatchDecision


@dataclass(frozen=True, slots=True)
class _MisgraspRecord:
    timestamp_ns: int
    reason: str
    frame: CameraFrame
    observation: NearCameraObservation
    stem: str


def _involved_indices(observation: NearCameraObservation, reason: str) -> tuple[int, ...]:
    if reason.startswith("near_half_adjustment"):
        return tuple(i for i, t in enumerate(observation.targets) if t.half_clamped)
    if reason.startswith("near_cargo_"):
        present = near_cargo_presence_targets(observation)
        return tuple(i for i, t in enumerate(observation.targets)
                     if t in present
                     and (reason != "near_cargo_blue_danger"
                          or t.appearance_class is TargetClass.BLUE_DANGER))
    return tuple(i for i, t in enumerate(observation.targets) if t.inside_closed_gripper)


class MisgraspRecorder:
    """每次 misgrasp_open 决策提交一次；后台队列最多四项，关闭时排空。

    sample 必须是本次 step 消费的近场原图/观测对，不能重新读取最新帧。
    图像保持只读引用，编码、叠加和写盘全部在工作线程；失败只写诊断日志。
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self._queue: Queue[_MisgraspRecord] = Queue(maxsize=4)
        self._stop = Event()
        self._thread: Thread | None = None
        self._last_event: tuple[int, str] | None = None

    def start(self) -> None:
        self._thread = Thread(target=self._run, name="match-misgrasp-recording", daemon=True)
        self._thread.start()

    def observe(self, decision: MatchDecision,
                sample: tuple[CameraFrame, NearCameraObservation] | None) -> None:
        if not decision.reason.startswith("misgrasp_open:"):
            return
        key = (decision.timestamp_ns, decision.reason)
        if key == self._last_event:
            return
        self._last_event = key
        reason = decision.reason.removeprefix("misgrasp_open:").split(";", 1)[0]
        prefix = f"misgrasp_record event_ns={decision.timestamp_ns} reason={reason}"
        if sample is None:
            print(f"{prefix} status=missing_near_frame", flush=True)
            return
        frame, observation = sample
        if (frame.sequence, frame.timestamp_ns) != (
                observation.frame_sequence, observation.captured_timestamp_ns):
            print(f"{prefix} status=frame_mismatch frame={frame.sequence}/{frame.timestamp_ns} "
                  f"observation={observation.frame_sequence}/{observation.captured_timestamp_ns}", flush=True)
            return
        involved = _involved_indices(observation, reason)
        targets = tuple(f"{i}:{observation.targets[i].appearance_class.value}"
                        for i in involved)
        reason_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", reason.split(":", 1)[0])
        stem = f"misgrasp_{reason_tag}_{decision.timestamp_ns}_{frame.sequence}_{frame.timestamp_ns}"
        record = _MisgraspRecord(decision.timestamp_ns, reason, frame, observation, stem)
        details = (f"frame={frame.sequence} capture_ns={frame.timestamp_ns} "
                   f"published_ns={observation.published_timestamp_ns} "
                   f"capture_age_ms={(decision.timestamp_ns-frame.timestamp_ns)/1e6:.1f} "
                   f"involved={targets}")
        try:
            self._queue.put_nowait(record)
        except Full:
            print(f"{prefix} {details} status=queue_full", flush=True)
            return
        print(f"{prefix} {details} status=queued image={self.output_dir / (stem + '_marked.jpg')}", flush=True)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                print(f"misgrasp_record status=shutdown_timeout pending={self._queue.qsize()}", flush=True)

    def _run(self) -> None:
        while not self._stop.is_set() or not self._queue.empty():
            try:
                record = self._queue.get(timeout=0.05)
            except Empty:
                continue
            try:
                self._write(record)
            except Exception as exc:
                print(f"misgrasp_record event_ns={record.timestamp_ns} frame={record.frame.sequence} "
                      f"reason={record.reason} status=write_failed error={exc!r}", flush=True)

    def _write(self, record: _MisgraspRecord) -> None:
        frame, observation = record.frame, record.observation
        involved = _involved_indices(observation, record.reason)
        marked = render_near_camera_preview(frame.image_bgr, observation)
        for i in involved:
            target = observation.targets[i]
            if not target.contour:
                continue
            contour = np.rint([(p.u, p.v) for p in target.contour]).astype(np.int32)
            cv2.drawContours(marked, [contour], -1, (0, 0, 255), 6)
            cv2.putText(marked, f"MISGRASP #{i} {target.appearance_class.value}",
                        (int(contour[:, 0].min()), max(20, int(contour[:, 1].min()) - 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        # Keep the event reason below the existing near-detector header.
        for y, text in ((120, f"MISGRASP frame={frame.sequence} capture_ns={frame.timestamp_ns}"),
                        (146, record.reason)):
            cv2.putText(marked, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        raw_path = self.output_dir / (record.stem + '_raw.jpg')
        marked_path = self.output_dir / (record.stem + '_marked.jpg')
        evidence_path = self.output_dir / (record.stem + '.json')
        for path, image in ((raw_path, frame.image_bgr), (marked_path, marked)):
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"cannot write misgrasp image {path}")
        evidence = {
            "reason": record.reason, "event_timestamp_ns": record.timestamp_ns,
            "frame_sequence": frame.sequence, "captured_timestamp_ns": frame.timestamp_ns,
            "published_timestamp_ns": observation.published_timestamp_ns,
            "coordinate_system": observation.coordinate_system, "image_size": observation.image_size,
            "raw_image": raw_path.name, "marked_image": marked_path.name,
            "targets": [
                {"index": i, "involved": i in involved, "class": t.appearance_class.value,
                 "contour": [[p.u, p.v] for p in t.contour], "confidence": t.confidence,
                 "inside_closed_gripper": t.inside_closed_gripper,
                 "inside_supply_count_region": t.inside_supply_count_region,
                 "closed_overlap_fraction": t.closed_overlap_fraction,
                 "half_clamped": t.half_clamped, "instances_resolved": t.instances_resolved,
                 "quality": t.quality}
                for i, t in enumerate(observation.targets)
            ],
        }
        evidence_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"misgrasp_record event_ns={record.timestamp_ns} frame={frame.sequence} "
              f"reason={record.reason} status=saved raw={raw_path} image={marked_path} "
              f"evidence={evidence_path}", flush=True)
