"""正式比赛单辆对车的地面跟踪和 D1 临时绕行点。"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from rescue_vision.geometry.types import FieldPoint, GroundPoint, UndistortedPixel
from rescue_vision.localization import normalize_angle

if TYPE_CHECKING:
    from rescue_vision.geometry.ground_projector import GroundProjector
    from rescue_vision.perception.opponent_remote import OpponentObservation


def projected_candidates(observation: OpponentObservation, projector: GroundProjector,
                         image_size: tuple[int, int], radius_mm: float) -> list[tuple[GroundPoint, float]]:
    """底边取可见近侧，沿视线补约半个车身到中心；底边截断时跳过。"""
    width, height = observation.image_size
    points = []
    for candidate in observation.candidates:
        box = candidate.bbox
        if box.y_max >= height:
            continue
        pixel = UndistortedPixel((box.x_min + box.x_max) * .5 * image_size[0] / width,
                                 (box.y_max - .5) * image_size[1] / height)
        try:
            hit = projector.pixel_to_horizontal_plane(pixel, z_mm=0)
        except ValueError:  # 地平线以上的框没有落地点
            continue
        if hit.x <= 0:
            continue
        scale = 1 + radius_mm / math.hypot(hit.x, hit.y)
        points.append((GroundPoint(hit.x * scale, hit.y * scale), candidate.score))
    return points


@dataclass(slots=True)
class OpponentTrack:
    captured_ns: int
    center: FieldPoint
    vx_mm_s: float = 0.
    vy_mm_s: float = 0.

    # 正常采集到结果约 0.6 s，再容纳两次 2 FPS 采样。
    max_age_s = 1.6
    prediction_s = 1.2

    def active(self, now_ns: int) -> bool:
        return 0 <= now_ns - self.captured_ns <= self.max_age_s * 1e9

    def predict(self, age_s: float) -> FieldPoint:
        dt = min(self.prediction_s, max(0., age_s))
        return FieldPoint(self.center.x + dt * self.vx_mm_s, self.center.y + dt * self.vy_mm_s)

    @classmethod
    def observe(cls, previous: OpponentTrack | None, captured_ns: int,
                candidates: list[tuple[FieldPoint, float]]) -> OpponentTrack:
        if previous is None or not previous.active(captured_ns):
            return cls(captured_ns, max(candidates, key=lambda item: item[1])[0])
        dt = (captured_ns - previous.captured_ns) / 1e9
        expected = previous.predict(dt)
        point, _ = min(candidates, key=lambda item: math.hypot(item[0].x - expected.x, item[0].y - expected.y))
        dx, dy = point.x - previous.center.x, point.y - previous.center.y
        # 新出现或误认的远处框不能制造一条横穿场地的高速轨迹。
        if math.hypot(dx, dy) > 2000 * dt + 100:
            return cls(captured_ns, point)
        return cls(captured_ns, point, .5 * (previous.vx_mm_s + dx / dt),
                   .5 * (previous.vy_mm_s + dy / dt))

    def segment_clear(self, start: FieldPoint, end: FieldPoint, age_s: float,
                      duration_s: float, clearance_mm: float) -> bool:
        """同时比较两车的运动线段，在对车预测停止的时刻分段。"""
        split = min(duration_s, max(0., self.prediction_s - age_s))
        times = (0., split, duration_s)
        for t0, t1 in zip(times, times[1:]):
            if t1 <= t0:
                continue
            a, b = self.predict(age_s + t0), self.predict(age_s + t1)
            dx, dy = end.x - start.x, end.y - start.y
            x = start.x + dx * t0 / duration_s - a.x
            y = start.y + dy * t0 / duration_s - a.y
            rx = dx * (t1 - t0) / duration_s - (b.x - a.x)
            ry = dy * (t1 - t0) / duration_s - (b.y - a.y)
            length_sq = rx * rx + ry * ry
            frac = max(0., min(1., -(x * rx + y * ry) / length_sq)) if length_sq else 0.
            if math.hypot(x + frac * rx, y + frac * ry) <= clearance_mm:
                return False
        return True

    def travel(self, start: FieldPoint, end: FieldPoint, heading: float, age_s: float,
               speed_mm_s: float, turn_rad_s: float, clearance_mm: float) -> tuple[bool, float, float]:
        dx, dy = end.x - start.x, end.y - start.y
        bearing = math.atan2(dy, dx)
        turn_s = abs(normalize_angle(bearing - heading)) / turn_rad_s
        drive_s = math.hypot(dx, dy) / speed_mm_s
        clear = (self.segment_clear(start, start, age_s, turn_s, clearance_mm)
                 and self.segment_clear(start, end, age_s + turn_s, drive_s, clearance_mm))
        return clear, turn_s + drive_s, bearing

    def detour(self, start: FieldPoint, goal: FieldPoint, heading: float, age_s: float,
               speed_mm_s: float, turn_rad_s: float, clearance_mm: float,
               path_clear: Callable[[FieldPoint, FieldPoint], bool]) -> FieldPoint | None:
        dx, dy = goal.x - start.x, goal.y - start.y
        length = math.hypot(dx, dy)
        if length == 0:
            return None
        ux, uy = dx / length, dy / length
        center = self.predict(age_s + length / (2 * speed_mm_s))
        along = max(.15 * length, min(.85 * length, (center.x-start.x)*ux + (center.y-start.y)*uy))
        best, best_time = None, math.inf
        for side in (1, -1):
            for factor in (1.4, 2., 2.8):
                offset = side * factor * clearance_mm
                point = FieldPoint(start.x + along*ux - offset*uy, start.y + along*uy + offset*ux)
                first, duration, bearing = self.travel(start, point, heading, age_s, speed_mm_s, turn_rad_s, clearance_mm)
                if not first:
                    continue
                second, rest, _ = self.travel(point, goal, bearing, age_s+duration, speed_mm_s, turn_rad_s, clearance_mm)
                if second and duration+rest < best_time and path_clear(start, point) and path_clear(point, goal):
                    best, best_time = point, duration+rest
        return best
