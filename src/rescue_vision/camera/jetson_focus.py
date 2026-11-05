"""Manual V4L2 lens DAC control, held open for the capture lifetime."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import struct

V4L2_CID_FOCUS_ABSOLUTE = 0x009A090A
VIDIOC_G_CTRL = 0xC008561B
VIDIOC_S_CTRL = 0xC008561C


class JetsonFocus:
    """Keep runtime-PM active; DAC codes are not Raspberry Pi diopters."""

    def __init__(self, device: Path, position: int) -> None:
        if type(position) is not int or not 0 <= position <= 1023:
            raise ValueError(f"DW9817 focus_position must be an integer 0..1023, got {position!r}")
        self.device, self.position = device, position
        self._fd: int | None = None

    def start(self) -> None:
        if self._fd is not None:
            raise RuntimeError("Jetson focus is already open")
        self._fd = os.open(self.device, os.O_RDWR | os.O_CLOEXEC)
        try:
            fcntl.ioctl(self._fd, VIDIOC_S_CTRL, struct.pack("=Ii", V4L2_CID_FOCUS_ABSOLUTE, self.position))
            readback = bytearray(struct.pack("=Ii", V4L2_CID_FOCUS_ABSOLUTE, 0))
            fcntl.ioctl(self._fd, VIDIOC_G_CTRL, readback, True)
            _, value = struct.unpack("=Ii", readback)
            if value != self.position:
                raise RuntimeError(f"{self.device}: focus control readback {value} != {self.position}")
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            os.close(fd)
