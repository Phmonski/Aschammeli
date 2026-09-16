"""Coordinate transforms shared by preprocessing and simulation queries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class SvgWorldTransform:
    """Isotropic transform from SVG coordinates to the Midgard plane.

    SVG y increases downwards. World y increases northwards, so the y
    component is explicitly inverted.
    """

    center_x: float
    center_y: float
    svg_radius: float
    world_radius: float

    @property
    def world_units_per_svg_unit(self) -> float:
        return self.world_radius / self.svg_radius

    def svg_to_world(
        self, svg_x: ArrayLike, svg_y: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        scale = self.world_units_per_svg_unit
        x = (np.asarray(svg_x, dtype=float) - self.center_x) * scale
        y = (self.center_y - np.asarray(svg_y, dtype=float)) * scale
        return x, y

    def world_to_svg(
        self, world_x: ArrayLike, world_y: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        inverse = self.svg_radius / self.world_radius
        x = self.center_x + np.asarray(world_x, dtype=float) * inverse
        y = self.center_y - np.asarray(world_y, dtype=float) * inverse
        return x, y

    def in_world_disk(self, x: ArrayLike, y: ArrayLike) -> NDArray[np.bool_]:
        x_array = np.asarray(x, dtype=float)
        y_array = np.asarray(y, dtype=float)
        return x_array * x_array + y_array * y_array <= self.world_radius**2
