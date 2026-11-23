"""按载荷分区触发侧面投递的参数。"""
from __future__ import annotations

from dataclasses import dataclass
import math

from rescue_vision.geometry.types import FieldPoint


@dataclass(frozen=True, slots=True)
class D3DeliveryConfig:
    enabled: bool = False
    red_material_point_field: FieldPoint = FieldPoint(-630.0, 1260.0)
    red_material_dogleg_point_field: FieldPoint | None = None
    front_depth_mm: float = 200.0
    exit_distance_m: float = 0.3
    return_forward_distance_m: float = 0.8
    red_material_trigger_x_range_mm: tuple[float, float] | None = None
    red_injured_trigger_x_range_mm: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"d3_delivery.enabled must be bool, got {self.enabled!r}.")
        for name in ("red_material_point_field", "red_material_dogleg_point_field"):
            point = getattr(self, name)
            if name == "red_material_dogleg_point_field" and point is None:
                continue
            if not isinstance(point, FieldPoint):
                raise ValueError(f"d3_delivery.{name} must be FieldPoint, got {point!r}.")
            for axis, value in (("x", point.x), ("y", point.y)):
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value)):
                    raise ValueError(f"invalid d3_delivery.{name}.{axis}={value!r}.")
        for name, value in (
            ("front_depth_mm", self.front_depth_mm),
            ("exit_distance_m", self.exit_distance_m),
            ("return_forward_distance_m", self.return_forward_distance_m),
        ):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0):
                raise ValueError(f"invalid d3_delivery.{name}={value!r}.")
        for name in ("red_material_trigger_x_range_mm", "red_injured_trigger_x_range_mm"):
            bounds = getattr(self, name)
            if bounds is None:
                continue
            if (not isinstance(bounds, tuple) or len(bounds) != 2
                    or any(isinstance(x, bool) or not isinstance(x, (int, float))
                           or not math.isfinite(x) for x in bounds)
                    or bounds[0] >= bounds[1]):
                raise ValueError(f"d3_delivery.{name} must be an increasing finite x range, got {bounds!r}.")
