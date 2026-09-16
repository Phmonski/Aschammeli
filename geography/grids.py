"""Reusable geographic query and nested-grid generation interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .climate import CLIMATE_CLASSES
from .config import GeographyConfig, GridBounds
from .extraction import TERRAIN_CLASSES


@dataclass
class GeographyGrid(Mapping[str, NDArray[Any]]):
    """A named collection of arrays on one regular world-coordinate grid."""

    arrays: dict[str, NDArray[Any]]
    bounds: GridBounds
    dx: float
    dy: float

    def __getitem__(self, key: str) -> NDArray[Any]:
        return self.arrays[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.arrays)

    def __len__(self) -> int:
        return len(self.arrays)

    @property
    def shape(self) -> tuple[int, int]:
        return self.arrays["valid_mask"].shape


class MidgardGeography:
    """Sample canonical geography or derive consistent nested grids."""

    categorical_fields = {
        "valid_mask",
        "source_coverage",
        "terrain_class",
        "terrain_class_name",
        "detailed_map_id",
        "detailed_map_name",
        "mountain_range_id",
        "mountain_range_name",
        "climate_zone_id",
        "climate_zone_name",
    }

    def __init__(
        self,
        canonical: str | Path | Mapping[str, NDArray[Any]],
        *,
        world_radius: float | None = None,
        config: GeographyConfig | None = None,
    ):
        if isinstance(canonical, (str, Path)):
            with np.load(canonical, allow_pickle=False) as archive:
                self.data = {key: archive[key] for key in archive.files}
        else:
            self.data = dict(canonical)
        self.x = np.asarray(self.data["x"], dtype=float)
        self.y = np.asarray(self.data["y"], dtype=float)
        if self.x.size < 2 or self.y.size < 2:
            raise ValueError("canonical grid must have at least two cells per axis")
        self.dx = float(np.median(np.diff(self.x)))
        self.dy = float(np.median(np.diff(self.y)))
        inferred_radius = max(
            abs(self.x[0] - 0.5 * self.dx), abs(self.x[-1] + 0.5 * self.dx)
        )
        self.world_radius = float(
            world_radius if world_radius is not None else inferred_radius
        )
        self.config = config

    @classmethod
    def from_output(
        cls, output_directory: str | Path, *, config: GeographyConfig | None = None
    ) -> "MidgardGeography":
        output = Path(output_directory)
        return cls(output / "canonical" / "canonical_geography.npz", config=config)

    def sample(
        self,
        field: str,
        x: ArrayLike,
        y: ArrayLike,
        *,
        method: str | None = None,
        fill_value: float = np.nan,
    ) -> NDArray[Any]:
        """Sample a field at arbitrary world points, including FiPy centers."""

        if field not in self.data:
            raise KeyError(field)
        values = self.data[field]
        if values.ndim != 2:
            raise ValueError(f"field {field!r} is not a 2-D sampled field")
        xq, yq = np.broadcast_arrays(
            np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        )
        nearest = method == "nearest" or (
            method is None and field in self.categorical_fields
        )
        result = (
            self._sample_nearest(values, xq, yq)
            if nearest
            else self._sample_linear(values, xq, yq)
        )
        outside = xq * xq + yq * yq > self.world_radius**2
        if np.any(outside):
            if np.issubdtype(result.dtype, np.number) or np.issubdtype(
                result.dtype, np.bool_
            ):
                result = np.where(outside, fill_value, result).astype(float, copy=False)
            else:
                result = np.where(outside, "", result)
        return result

    def generate_grid(
        self,
        bounds: GridBounds | tuple[float, float, float, float],
        dx: float,
        dy: float | None = None,
    ) -> GeographyGrid:
        """Area-aware resampling of the one canonical geography source."""

        if not isinstance(bounds, GridBounds):
            bounds = GridBounds(*bounds)
        dy = dx if dy is None else dy
        nx = _integer_cells(bounds.width, dx, "width")
        ny = _integer_cells(bounds.height, dy, "height")
        x = bounds.x0 + (np.arange(nx) + 0.5) * dx
        y = bounds.y0 + (np.arange(ny) + 0.5) * dy
        xx, yy = np.meshgrid(x, y)

        sx = max(1, min(16, int(round(dx / self.dx))))
        sy = max(1, min(16, int(round(dy / self.dy))))
        ox = ((np.arange(sx) + 0.5) / sx - 0.5) * dx
        oy = ((np.arange(sy) + 0.5) / sy - 0.5) * dy
        sample_x = xx[:, :, None, None] + ox[None, None, None, :]
        sample_y = yy[:, :, None, None] + oy[None, None, :, None]
        sample_x, sample_y = np.broadcast_arrays(sample_x, sample_y)
        inside_samples = (
            sample_x * sample_x + sample_y * sample_y <= self.world_radius**2
        )

        arrays: dict[str, NDArray[Any]] = {
            "x": x.astype(np.float64),
            "y": y.astype(np.float64),
            "valid_mask": (xx * xx + yy * yy <= self.world_radius**2),
            "valid_fraction": inside_samples.mean(axis=(2, 3)).astype(np.float32),
        }
        continuous = (
            "surface_water",
            "surface_water_confidence",
            "elevation",
            "elevation_confidence",
            "terrain_confidence",
            "detailed_map_confidence",
            "climate_confidence",
            "base_temperature",
            "base_humidity",
            "evaporation_factor",
        )
        for field in continuous:
            if field not in self.data:
                continue
            sampled = self.sample(field, sample_x, sample_y)
            arrays[field] = _finite_mean(sampled, axis=(2, 3)).astype(np.float32)
        arrays["surface_water"] = np.clip(arrays["surface_water"], 0.0, 1.0)
        arrays["land_fraction"] = (1.0 - arrays["surface_water"]).astype(np.float32)
        arrays["distance_to_coast"] = self.sample(
            "distance_to_coast", xx, yy, fill_value=-self.world_radius
        ).astype(np.float32)

        source_samples = self.sample(
            "source_coverage", sample_x, sample_y, method="nearest", fill_value=0.0
        ).astype(float)
        arrays["source_coverage_fraction"] = _finite_mean(
            source_samples, axis=(2, 3)
        ).astype(np.float32)
        arrays["source_coverage"] = arrays["source_coverage_fraction"] >= 0.5
        for field in (
            "terrain_class",
            "detailed_map_id",
            "mountain_range_id",
            "climate_zone_id",
        ):
            if field not in self.data:
                continue
            sampled = self.sample(
                field, sample_x, sample_y, method="nearest", fill_value=0.0
            )
            sampled_ids = sampled.astype(np.int16)
            arrays[field] = _mode(sampled_ids, axis=(2, 3)).astype(np.int16)
            if field in {"detailed_map_id", "mountain_range_id"}:
                arrays[field] = _mode_positive(sampled_ids, minimum_fraction=0.02)
            elif field == "terrain_class":
                # Preserve small, explicitly mapped swamp patches when moving to
                # coarser levels; a pure majority vote would erase all of them.
                swamp_fraction = (sampled_ids == 11).mean(axis=(2, 3))
                arrays[field][
                    (swamp_fraction > 0.0) & (arrays["land_fraction"] >= 0.5)
                ] = 11

        invalid = ~arrays["valid_mask"]
        numeric_defaults = {
            "surface_water": 1.0,
            "surface_water_confidence": 0.0,
            "land_fraction": 0.0,
            "elevation": 0.0,
            "elevation_confidence": 0.0,
            "terrain_confidence": 0.0,
            "detailed_map_confidence": 0.0,
            "climate_confidence": 0.0,
            "base_temperature": 0.0,
            "base_humidity": 0.0,
            "evaporation_factor": 0.0,
        }
        for field, default in numeric_defaults.items():
            if field in arrays:
                arrays[field][invalid] = default
        arrays["terrain_class"][invalid] = 0
        if "detailed_map_id" in arrays:
            arrays["detailed_map_id"][invalid] = 0
        if "mountain_range_id" in arrays:
            arrays["mountain_range_id"][invalid] = 0
        arrays["climate_zone_id"][invalid] = 0
        arrays["terrain_class_name"] = _names(arrays["terrain_class"], TERRAIN_CLASSES)
        detailed_names = {0: "none"}
        mountain_names = {0: "none"}
        for id_field, name_field, mapping in (
            ("detailed_map_id", "detailed_map_name", detailed_names),
            ("mountain_range_id", "mountain_range_name", mountain_names),
        ):
            if name_field in self.data:
                identifiers = np.asarray(self.data[id_field])
                names = np.asarray(self.data[name_field])
                for identifier in np.unique(identifiers):
                    first = np.flatnonzero(identifiers == identifier)[0]
                    mapping[int(identifier)] = str(names.ravel()[first])
        if self.config is not None:
            detailed_names.update(
                {
                    index + 1: item.name
                    for index, item in enumerate(self.config.detailed_maps)
                }
            )
            next_id = 1
            for item in self.config.detailed_maps:
                for mountain_range in item.mountain_ranges:
                    mountain_names[next_id] = mountain_range.name
                    next_id += 1
        if "detailed_map_id" in arrays:
            arrays["detailed_map_name"] = _names(
                arrays["detailed_map_id"], detailed_names
            )
        if "mountain_range_id" in arrays:
            arrays["mountain_range_name"] = _names(
                arrays["mountain_range_id"], mountain_names
            )
        arrays["climate_zone_name"] = _names(arrays["climate_zone_id"], CLIMATE_CLASSES)
        return GeographyGrid(arrays, bounds, dx, dy)

    def generate_global_grid(self, dx: float | None = None) -> GeographyGrid:
        dx = (
            self.config.global_dx
            if dx is None and self.config
            else (4.0 if dx is None else dx)
        )
        radius = self.world_radius
        return self.generate_grid(
            GridBounds(-radius, -radius, 2 * radius, 2 * radius), dx
        )

    def generate_continental_grid(self) -> GeographyGrid:
        if self.config is None:
            raise ValueError("generate_continental_grid requires GeographyConfig")
        return self.generate_grid(
            self.config.continent_bounds,
            self.config.continent_dx,
            self.config.continent_dy,
        )

    def generate_local_grid(
        self,
        center_x: float,
        center_y: float,
        width: float,
        height: float,
        dx: float = 0.25,
        dy: float | None = None,
    ) -> GeographyGrid:
        bounds = GridBounds(center_x - width / 2, center_y - height / 2, width, height)
        return self.generate_grid(bounds, dx, dy)

    def _sample_nearest(
        self, values: NDArray[Any], xq: NDArray[np.float64], yq: NDArray[np.float64]
    ) -> NDArray[Any]:
        ix = np.rint((xq - self.x[0]) / self.dx).astype(int)
        iy = np.rint((yq - self.y[0]) / self.dy).astype(int)
        ix = np.clip(ix, 0, self.x.size - 1)
        iy = np.clip(iy, 0, self.y.size - 1)
        return values[iy, ix]

    def _sample_linear(
        self, values: NDArray[Any], xq: NDArray[np.float64], yq: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        if not np.issubdtype(values.dtype, np.number):
            raise TypeError("linear interpolation requires a numeric field")
        fx = np.clip((xq - self.x[0]) / self.dx, 0.0, self.x.size - 1.0)
        fy = np.clip((yq - self.y[0]) / self.dy, 0.0, self.y.size - 1.0)
        ix0 = np.floor(fx).astype(int)
        iy0 = np.floor(fy).astype(int)
        ix1 = np.minimum(ix0 + 1, self.x.size - 1)
        iy1 = np.minimum(iy0 + 1, self.y.size - 1)
        tx = fx - ix0
        ty = fy - iy0
        return (
            values[iy0, ix0] * (1 - tx) * (1 - ty)
            + values[iy0, ix1] * tx * (1 - ty)
            + values[iy1, ix0] * (1 - tx) * ty
            + values[iy1, ix1] * tx * ty
        )


def _integer_cells(length: float, spacing: float, name: str) -> int:
    cells = int(round(length / spacing))
    if not np.isclose(cells * spacing, length):
        raise ValueError(
            f"{name}={length} is not an integer multiple of spacing={spacing}"
        )
    return cells


def _finite_mean(values: NDArray[Any], axis: tuple[int, int]) -> NDArray[np.float64]:
    finite = np.isfinite(values)
    count = finite.sum(axis=axis)
    total = np.where(finite, values, 0.0).sum(axis=axis)
    return np.divide(
        total, count, out=np.zeros_like(total, dtype=float), where=count > 0
    )


def _mode(values: NDArray[np.int16], axis: tuple[int, int]) -> NDArray[np.int16]:
    del axis
    ny, nx = values.shape[:2]
    flat = values.reshape(ny, nx, -1)
    output = np.zeros((ny, nx), dtype=np.int16)
    maximum = int(flat.max(initial=0))
    counts = np.stack(
        [(flat == value).sum(axis=2) for value in range(maximum + 1)], axis=2
    )
    output[:] = np.argmax(counts, axis=2)
    return output


def _mode_positive(
    values: NDArray[np.int16], minimum_fraction: float
) -> NDArray[np.int16]:
    """Mode among positive IDs, retaining only spatially meaningful minorities."""

    ny, nx = values.shape[:2]
    flat = values.reshape(ny, nx, -1)
    maximum = int(flat.max(initial=0))
    if maximum == 0:
        return np.zeros((ny, nx), dtype=np.int16)
    counts = np.stack(
        [(flat == value).sum(axis=2) for value in range(1, maximum + 1)], axis=2
    )
    best = np.argmax(counts, axis=2)
    best_count = np.take_along_axis(counts, best[..., None], axis=2)[..., 0]
    output = (best + 1).astype(np.int16)
    output[best_count / flat.shape[2] < minimum_fraction] = 0
    return output


def _names(
    values: NDArray[np.integer[Any]], mapping: dict[int, str]
) -> NDArray[np.str_]:
    maximum = max(len(name) for name in mapping.values())
    result = np.full(values.shape, "unknown", dtype=f"<U{max(maximum, 7)}")
    for key, name in mapping.items():
        result[values == key] = name
    return result
