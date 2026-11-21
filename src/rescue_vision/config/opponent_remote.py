"""电脑端对方车辆检测的车端连接参数；标定复用 geometry。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class OpponentRemoteConfig:
    enabled: bool = False
    url: str = ""
    token_env: str = "RESCUE_OPPONENT_TOKEN"
    max_fps: float = 5.0
    jpeg_quality: int = 90
    upload_width: int = 1280
    max_age_ms: float = 800.0
    timeout_s: float = 3.0

    switch_empty_target: bool = False
    detour_to_d1: bool = False
    opponent_radius_mm: float = 160.0

    def __post_init__(self) -> None:
        for name in ("enabled", "switch_empty_target", "detour_to_d1"):
            value = getattr(self, name)
            if type(value) is not bool:
                raise ValueError(f"opponent_remote.{name} must be boolean, got {value!r}")
        if not isinstance(self.url, str):
            raise ValueError(f"opponent_remote.url must be a string, got {self.url!r}")
        if self.enabled or self.url:
            url = urlsplit(self.url)
            if (url.scheme not in {"ws", "wss"} or not url.hostname
                    or url.path != "/opponent" or url.query or url.fragment
                    or url.username is not None or url.password is not None):
                raise ValueError(f"opponent_remote.url must be ws(s)://host[:port]/opponent, got {self.url!r}")
            _ = url.port
        if not isinstance(self.token_env, str) or not self.token_env:
            raise ValueError(f"opponent_remote.token_env must name an environment variable, got {self.token_env!r}")
        for name in ("max_fps", "max_age_ms", "timeout_s", "opponent_radius_mm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"opponent_remote.{name} must be finite and positive, got {value!r}")
        if type(self.jpeg_quality) is not int or not 1 <= self.jpeg_quality <= 100:
            raise ValueError(f"opponent_remote.jpeg_quality must be 1..100, got {self.jpeg_quality!r}")
        if type(self.upload_width) is not int or self.upload_width < 1:
            raise ValueError(f"opponent_remote.upload_width must be a positive integer, got {self.upload_width!r}")
