"""Bounded matching-frame previews for remote opponent observations; no GUI/I/O."""

from __future__ import annotations

from collections import OrderedDict

import cv2
import numpy as np

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.perception.opponent_remote import EXPIRED, RemoteOpponentState, opponent_status_line


class OpponentPreviewFrames:
    """Retain at most 16 scaled rectified inputs, keyed by capture identity.

    Boxes are drawn only on the exact frame and upload canvas they describe.
    Expired/disconnected states show an unannotated recent input and a reason.
    All methods belong to the manual preview thread, not the control loop.
    """

    def __init__(self, *, upload_width: int, max_age_ms: float) -> None:
        self._upload_width = upload_width
        self._max_age_ns = int(max_age_ms * 1e6)
        self._frames: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._latest: np.ndarray | None = None

    def submit(self, rectified_frame: CameraFrame) -> None:
        image = rectified_frame.image_bgr
        height, width = image.shape[:2]
        if width > self._upload_width:
            size = (self._upload_width, max(1, round(height * self._upload_width / width)))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        self._latest = image
        self._frames[(rectified_frame.sequence, rectified_frame.timestamp_ns)] = image
        self._prune(rectified_frame.timestamp_ns)

    def _prune(self, now_ns: int) -> None:
        expired = [key for key in self._frames if now_ns - key[1] >= self._max_age_ns]
        for key in expired:
            del self._frames[key]
        while len(self._frames) > 16:
            self._frames.popitem(last=False)

    def render(self, state: RemoteOpponentState, now_ns: int) -> np.ndarray:
        self._prune(now_ns)
        if state.available and now_ns >= state.valid_until_ns:
            state = EXPIRED
        observation = state.observation if state.available else None
        matched = None if observation is None else self._frames.get(
            (observation.frame_sequence, observation.captured_timestamp_ns))
        if matched is not None and (matched.shape[1], matched.shape[0]) != observation.image_size:
            matched = None
        source = matched if matched is not None else self._latest
        image = np.zeros((360, 640, 3), dtype=np.uint8) if source is None else source.copy()
        if matched is not None:
            for index, candidate in enumerate(observation.candidates):
                box = candidate.bbox
                # Wire xyxy maxima are exclusive; OpenCV rectangle is inclusive.
                start = (int(box.x_min), int(box.y_min))
                end = (min(image.shape[1] - 1, int(np.ceil(box.x_max)) - 1),
                       min(image.shape[0] - 1, int(np.ceil(box.y_max)) - 1))
                cv2.rectangle(image, start, end, (0, 220, 255), 2)
                label = f"opponent {candidate.details.get('candidate_id', index)} score={candidate.score:.3f}"
                cv2.putText(image, label, (start[0], max(16, start[1] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1, cv2.LINE_AA)
        line = opponent_status_line(state, now_ns)
        detail = ("matched result image | Q/Esc: quit" if matched is not None else
                  "no matching result image; boxes hidden | Q/Esc: quit")
        cv2.rectangle(image, (0, 0), (image.shape[1] - 1, 57), (20, 20, 20), cv2.FILLED)
        color = (0, 230, 0) if matched is not None else (0, 180, 255)
        for index, text in enumerate((line, detail)):
            cv2.putText(image, text, (8, 21 + index * 25), cv2.FONT_HERSHEY_SIMPLEX,
                        .5, color, 1, cv2.LINE_AA)
        return image
