"""Create one canonical, provenance-aware Midgard geography raster."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from .climate import CLIMATE_CLASSES, derive_equilibrium_fields, infer_climate
from .config import GeographyConfig
from .coordinates import SvgWorldTransform
from .svg_parser import MidgardSvg
from .relief import world_relief, ridge_surface, WORLD_RANGES

TERRAIN_CLASSES: dict[int, str] = {
    0: "unknown",
    1: "ocean",
    2: "lake",
    3: "lowland",
    4: "hills",
    5: "mountains",
    6: "high_mountains",
    7: "forest",
    8: "desert",
    9: "tundra",
    10: "ice",
    11: "swamp",
}


def build_canonical(
    config: GeographyConfig,
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Extract all canonical fields from the SVG and secondary watercolor."""

    svg = MidgardSvg(config.source_svg)
    stitched_footprints = svg.stitched_footprints()
    transform = SvgWorldTransform(
        config.svg_world_center_x,
        config.svg_world_center_y,
        config.svg_world_radius,
        config.world_radius,
    )
    nx = int(round(2.0 * config.world_radius / config.canonical_dx))
    ny = nx
    x = -config.world_radius + (np.arange(nx) + 0.5) * config.canonical_dx
    y = -config.world_radius + (np.arange(ny) + 0.5) * config.canonical_dx
    xx, yy = np.meshgrid(x, y)
    valid = transform.in_world_disk(xx, yy)

    land_render = svg.render_land_fraction(config.source_render_width)
    reference_render = svg.render_global_reference(config.source_render_width)
    surface_water = 1.0 - _sample_land_area(
        land_render, x, y, config.canonical_dx, transform, svg, samples=4
    )
    primary_rgba = _sample_svg_raster(reference_render, xx, yy, transform, svg)
    # The supplied labelled world map shares the SVG world image registration.
    footprint = svg.world_reference_footprint()
    sx, sy = transform.world_to_svg(xx, yy)
    u, v = _footprint_coordinates(sx, sy, footprint)
    if config.world_map is not None:
        world_rgb = _load_detailed_image(config.world_map, maximum_dimension=2000)
        primary_rgba[..., :3] = _sample_normalized_image(world_rgb, u, v)

    watercolor = (
        np.asarray(Image.open(config.watercolor_map).convert("RGB"), dtype=np.float32)
        / 255.0
    )
    watercolor_rgb = _sample_watercolor(watercolor, xx, yy, transform, svg)

    svg_x, svg_y = transform.world_to_svg(xx, yy)
    geometry = svg.geometry
    source_coverage = (
        valid
        & (svg_x >= geometry.min_x)
        & (svg_x <= geometry.min_x + geometry.width)
        & (svg_y >= geometry.min_y)
        & (svg_y <= geometry.min_y + geometry.height)
        & (primary_rgba[..., 3] > 0.5)
    )
    surface_water = np.where(valid, surface_water, 1.0).astype(np.float32)
    surface_water_confidence = np.where(source_coverage, 0.98, 0.05).astype(np.float32)
    land_fraction = (1.0 - surface_water).astype(np.float32)

    water_color = _watercolor_water_mask(watercolor_rgb)
    agreement = source_coverage & ((land_fraction >= 0.5) == (~water_color))
    elevation, elevation_confidence = world_relief(
        x,
        y,
        land_fraction >= 0.5,
        config.canonical_dx,
        footprint,
        transform,
        config.random_seed,
        [m.name for m in config.detailed_maps],
    )
    evidence = elevation.copy()
    distance = _signed_distance(land_fraction >= 0.5, config.canonical_dx)
    data: dict[str, NDArray[Any]] = {
        "x": x.astype(np.float64),
        "y": y.astype(np.float64),
        "valid_mask": valid,
        "source_coverage": source_coverage,
        "watercolor_land_evidence": (~water_color) & source_coverage,
        "watercolor_vector_agreement": agreement,
        "surface_water": surface_water,
        "surface_water_confidence": surface_water_confidence,
        "land_fraction": land_fraction,
        "elevation": elevation,
        "elevation_confidence": elevation_confidence,
        "distance_to_coast": distance,
    }

    data["terrain_class"] = _infer_terrain(
        primary_rgba[..., :3],
        watercolor_rgb,
        agreement,
        data["land_fraction"],
        source_coverage,
        data["elevation"],
        yy,
    )
    data["terrain_confidence"] = np.where(
        source_coverage,
        0.42 + 0.32 * data["elevation_confidence"],
        0.05,
    ).astype(np.float32)
    data["terrain_confidence"][data["surface_water"] >= 0.5] = data[
        "surface_water_confidence"
    ][data["surface_water"] >= 0.5]

    detailed_map_refinements = _apply_detailed_map_refinements(
        data, config, stitched_footprints, transform
    )

    # Explicit world-coordinate overrides are applied last, so they remain the
    # authoritative correction mechanism on top of all raster evidence.
    overrides = _load_overrides(config.overrides_file)
    _apply_overrides(data, overrides, {}, fields={"surface_water", "elevation"})
    data["surface_water"] = np.clip(data["surface_water"], 0.0, 1.0).astype(np.float32)
    data["land_fraction"] = (1.0 - data["surface_water"]).astype(np.float32)
    data["elevation"] = np.clip(data["elevation"], 0.0, 1.0).astype(np.float32)
    data["elevation"][data["surface_water"] >= 0.5] = 0.0
    data["distance_to_coast"] = _signed_distance(
        data["land_fraction"] >= 0.5, config.canonical_dx
    )
    _reconcile_water_terrain(data)
    _apply_overrides(data, overrides, TERRAIN_CLASSES, fields={"terrain_class"})

    climate, climate_confidence = infer_climate(
        y=y,
        valid_mask=valid,
        source_coverage=source_coverage,
        land_fraction=data["land_fraction"],
        elevation=data["elevation"],
        elevation_confidence=data["elevation_confidence"],
        terrain_class=data["terrain_class"],
        distance_to_coast=data["distance_to_coast"],
        world_radius=config.world_radius,
    )
    data["climate_zone_id"] = climate
    data["climate_confidence"] = climate_confidence
    _apply_overrides(data, overrides, CLIMATE_CLASSES, fields={"climate_zone_id"})
    temperature, humidity, evaporation = derive_equilibrium_fields(
        config=config,
        y=y,
        valid_mask=valid,
        surface_water=data["surface_water"],
        elevation=data["elevation"],
        terrain_class=data["terrain_class"],
        climate_zone_id=data["climate_zone_id"],
        distance_to_coast=data["distance_to_coast"],
    )
    data["base_temperature"] = temperature
    data["base_humidity"] = humidity
    data["evaporation_factor"] = evaporation
    _apply_overrides(
        data,
        overrides,
        {},
        fields={"base_temperature", "base_humidity", "evaporation_factor"},
    )
    data["base_humidity"] = np.clip(data["base_humidity"], 0.0, 1.0).astype(np.float32)
    data["evaporation_factor"] = np.clip(data["evaporation_factor"], 0.0, 1.0).astype(
        np.float32
    )
    data["terrain_class_name"] = _names(data["terrain_class"], TERRAIN_CLASSES)
    data["climate_zone_name"] = _names(data["climate_zone_id"], CLIMATE_CLASSES)

    inspection = svg.inspect()
    metadata = {
        "canonical_shape": [ny, nx],
        "canonical_dx": config.canonical_dx,
        "terrain_classes": {str(key): value for key, value in TERRAIN_CLASSES.items()},
        "climate_classes": {str(key): value for key, value in CLIMATE_CLASSES.items()},
        "svg_inspection": inspection,
        "world_reference_footprint": footprint,
        "world_relief_guides": [
            {"name": name, "points": points, "width": width, "peak": peak}
            for name, points, width, peak in WORLD_RANGES
        ],
        "relief_method": "map-guided multiscale ridges; inferred relative heights, not measured DEM",
        "stitched_footprints": stitched_footprints,
        "detailed_map_refinements": detailed_map_refinements,
        "watercolor_vector_land_agreement_fraction": float(
            agreement[source_coverage].mean() if np.any(source_coverage) else 0.0
        ),
        "elevation_evidence_percentiles": [
            float(np.percentile(evidence[source_coverage], value))
            for value in (25, 50, 75, 95)
        ],
    }
    return data, metadata


def _sample_land_area(
    raster: NDArray[np.float32],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    dx: float,
    transform: SvgWorldTransform,
    svg: MidgardSvg,
    samples: int,
) -> NDArray[np.float32]:
    result = np.zeros((y.size, x.size), dtype=np.float32)
    offsets = ((np.arange(samples) + 0.5) / samples - 0.5) * dx
    for y_offset in offsets:
        for x_offset in offsets:
            xx, yy = np.meshgrid(x + x_offset, y + y_offset)
            result += _sample_svg_raster(raster, xx, yy, transform, svg) / samples**2
    return np.clip(result, 0.0, 1.0)


def _sample_svg_raster(
    raster: NDArray[Any],
    world_x: NDArray[np.float64],
    world_y: NDArray[np.float64],
    transform: SvgWorldTransform,
    svg: MidgardSvg,
) -> NDArray[Any]:
    svg_x, svg_y = transform.world_to_svg(world_x, world_y)
    geometry = svg.geometry
    col = (svg_x - geometry.min_x) / geometry.width * (raster.shape[1] - 1)
    row = (svg_y - geometry.min_y) / geometry.height * (raster.shape[0] - 1)
    if raster.ndim == 2:
        return ndimage.map_coordinates(
            raster, [row, col], order=1, mode="constant", cval=0.0
        )
    channels = [
        ndimage.map_coordinates(
            raster[..., index], [row, col], order=1, mode="constant", cval=0.0
        )
        for index in range(raster.shape[2])
    ]
    return np.stack(channels, axis=-1)


def _sample_watercolor(
    rgb: NDArray[np.float32],
    world_x: NDArray[np.float64],
    world_y: NDArray[np.float64],
    transform: SvgWorldTransform,
    svg: MidgardSvg,
) -> NDArray[np.float32]:
    svg_x, svg_y = transform.world_to_svg(world_x, world_y)
    geometry = svg.geometry
    col = (svg_x - geometry.min_x) / geometry.width * (rgb.shape[1] - 1)
    row = (svg_y - geometry.min_y) / geometry.height * (rgb.shape[0] - 1)
    return np.stack(
        [
            ndimage.map_coordinates(rgb[..., i], [row, col], order=1, mode="constant")
            for i in range(3)
        ],
        axis=-1,
    ).astype(np.float32)


def _apply_detailed_map_refinements(
    data: dict[str, NDArray[Any]],
    config: GeographyConfig,
    footprints: list[dict[str, Any]],
    transform: SvgWorldTransform,
) -> list[dict[str, Any]]:
    """Register detailed regional maps and merge conservative terrain evidence.

    Each map is affinely registered through the matching image footprint already
    placed in the SVG. The vector land mask remains authoritative for coastlines.
    """

    shape = data["valid_mask"].shape
    xx, yy = np.meshgrid(data["x"], data["y"])
    svg_x, svg_y = transform.world_to_svg(xx, yy)
    by_label = {item["label"]: item for item in footprints}
    land = data["surface_water"] < 0.5
    terrain = data["terrain_class"]

    detailed_ids = np.zeros(shape, dtype=np.int16)
    detailed_confidence = np.zeros(shape, dtype=np.float32)
    mountain_ids = np.zeros(shape, dtype=np.int16)
    refinements: list[dict[str, Any]] = []
    mountain_names: dict[int, str] = {0: "none"}
    next_mountain_id = 1

    indexed_maps = list(enumerate(config.detailed_maps, start=1))
    indexed_maps.sort(
        key=lambda item: bool(
            item[1].mountain_ranges or item[1].forest_swamp_region is not None
        )
    )
    for map_id, specification in indexed_maps:
        if specification.source_label not in by_label:
            raise ValueError(
                f"Detailed map {specification.name!r} has no SVG footprint "
                f"{specification.source_label!r}"
            )
        if not specification.filename.exists():
            raise FileNotFoundError(specification.filename)

        footprint = by_label[specification.source_label]
        u, v = _footprint_coordinates(svg_x, svg_y, footprint["corners"])
        left, top, right, bottom = specification.usable_rect
        coverage = (
            data["valid_mask"] & (u >= left) & (u <= right) & (v >= top) & (v <= bottom)
        )
        image = _load_detailed_image(specification.filename)
        warped = _sample_normalized_image(image, u, v)
        map_land = coverage & land
        detailed_ids[coverage] = map_id
        detailed_confidence[coverage] = np.maximum(detailed_confidence[coverage], 0.82)

        chain_geometries = []
        for range_index, mountain_range in enumerate(specification.mountain_ranges):
            chain_x, chain_y = _normalized_polyline_world(
                mountain_range.points, footprint["corners"], transform
            )
            distance = _distance_to_polyline(xx, yy, chain_x, chain_y)
            surface = ridge_surface(
                xx,
                yy,
                chain_x,
                chain_y,
                mountain_range.width,
                mountain_range.peak,
                config.canonical_dx,
                config.random_seed + map_id * 100 + range_index * 10,
            )
            chain_geometries.append((mountain_range, distance, surface))
        # Detailed raster palettes refine vegetation only; text and symbols are
        # never converted into height. Height uses explicit registered guides.
        hsv = _rgb_to_hsv(warped)
        green = ndimage.gaussian_filter(_green_score(warped, hsv), sigma=1.25)
        desert = ndimage.gaussian_filter(_desert_score(warped, hsv), sigma=1.25)
        low_relief = data["elevation"] < 0.35
        forest = map_land & low_relief & (green > 0.42)
        # Warm paper backgrounds in northern detailed maps are not deserts.
        arid = map_land & low_relief & (desert > 0.52) & ~forest & (yy < 14.0)
        terrain[forest] = 7
        terrain[arid] = 8
        data["terrain_confidence"][forest | arid] = np.maximum(
            data["terrain_confidence"][forest | arid], 0.72
        )

        biome_summary: dict[str, Any] | None = None
        confirmed_biome_mask: NDArray[np.bool_] | None = None
        if specification.forest_swamp_region is not None:
            region = specification.forest_swamp_region
            central = (
                _polygon_mask(u, v, [list(point) for point in region.points]) & map_land
            )
            red, green_channel, blue = np.moveaxis(warped, -1, 0)
            # Alba's swamp ink is muted blue-grey, while its forest ink is dark
            # green. Restrict both interpretations to the previously configured central
            # biome polygon so roads, labels, and coast tint do not leak outward.
            swamp_score = (
                np.clip((blue - red + 0.01) / 0.14, 0.0, 1.0)
                * np.clip((0.48 - hsv[..., 1]) / 0.36, 0.0, 1.0)
                * np.clip((hsv[..., 2] - 0.28) / 0.46, 0.0, 1.0)
            )
            swamp_score = ndimage.gaussian_filter(swamp_score, sigma=1.0)
            explicit_swamp = central & (swamp_score > 0.18)
            hue = hsv[..., 0]
            forest_score = (
                np.clip(1.0 - np.abs(hue - 0.33) / 0.20, 0.0, 1.0)
                * np.clip((green_channel - red + 0.015) / 0.10, 0.0, 1.0)
                * np.clip((green_channel - blue + 0.025) / 0.10, 0.0, 1.0)
                * np.clip((0.62 - hsv[..., 2]) / 0.42, 0.0, 1.0)
            )
            forest_score = ndimage.gaussian_filter(forest_score, sigma=0.8)
            explicit_forest = central & (forest_score > 0.12) & ~explicit_swamp
            terrain[explicit_forest] = 7
            terrain[explicit_swamp] = 11
            data["elevation"][explicit_swamp] = np.minimum(
                data["elevation"][explicit_swamp], 0.12
            )
            explicit_biome = explicit_forest | explicit_swamp
            data["terrain_confidence"][explicit_biome] = np.maximum(
                data["terrain_confidence"][explicit_biome], 0.92
            )
            biome_summary = {
                "name": region.name,
                "forest_cells": int(explicit_forest.sum()),
                "swamp_cells": int(explicit_swamp.sum()),
            }
            confirmed_biome_mask = central

        ranges = []
        chain_refined = np.zeros(shape, dtype=bool)
        for mountain_range, distance, surface in chain_geometries:
            range_area = land & (distance <= 2.8 * mountain_range.width)
            range_mask = range_area & (surface >= 0.06)
            if np.any(range_mask):
                coast_taper = 1 - np.exp(
                    -np.maximum(data["distance_to_coast"], 0) / 0.35
                )
                target = surface * coast_taper
                data["elevation"][range_mask] = np.maximum(
                    data["elevation"][range_mask], target[range_mask]
                )
                terrain[range_mask & (data["elevation"] >= 0.28)] = 4
                terrain[range_mask & (data["elevation"] >= 0.48)] = 5
                terrain[range_mask & (data["elevation"] >= 0.76)] = 6
                data["elevation_confidence"][range_mask] = np.maximum(
                    data["elevation_confidence"][range_mask], 0.65
                )
                data["terrain_confidence"][range_mask] = np.maximum(
                    data["terrain_confidence"][range_mask], 0.72
                )
                mountain_ids[range_mask] = next_mountain_id
                chain_refined |= range_mask
                world_bounds = {
                    "x0": float(xx[range_mask].min()),
                    "x1": float(xx[range_mask].max()),
                    "y0": float(yy[range_mask].min()),
                    "y1": float(yy[range_mask].max()),
                }
            else:
                world_bounds = None
            mountain_names[next_mountain_id] = mountain_range.name
            ranges.append(
                {
                    "id": next_mountain_id,
                    "name": mountain_range.name,
                    "normalized_centerline": [
                        list(point) for point in mountain_range.points
                    ],
                    "width": mountain_range.width,
                    "peak": mountain_range.peak,
                    "canonical_land_cells": int(range_mask.sum()),
                    "world_bounds": world_bounds,
                }
            )
            next_mountain_id += 1

        if biome_summary is not None and confirmed_biome_mask is not None:
            biome_summary["forest_cells"] = int(
                (confirmed_biome_mask & (terrain == 7)).sum()
            )
            biome_summary["swamp_cells"] = int(
                (confirmed_biome_mask & (terrain == 11)).sum()
            )

        refinements.append(
            {
                "id": map_id,
                "name": specification.name,
                "filename": str(specification.filename),
                "source_label": specification.source_label,
                "covered_canonical_cells": int(coverage.sum()),
                "covered_land_cells": int(map_land.sum()),
                "relief_refined_cells": int(chain_refined.sum()),
                "mountain_ranges": ranges,
                "confirmed_biome": biome_summary,
            }
        )

    data["detailed_map_id"] = detailed_ids
    data["detailed_map_confidence"] = detailed_confidence
    data["detailed_map_name"] = _names(
        detailed_ids,
        {
            0: "none",
            **{i + 1: item.name for i, item in enumerate(config.detailed_maps)},
        },
    )
    data["mountain_range_id"] = mountain_ids
    data["mountain_range_name"] = _names(mountain_ids, mountain_names)
    refinements.sort(key=lambda item: item["id"])
    return refinements


def _load_detailed_image(
    filename: Path, maximum_dimension: int = 1600
) -> NDArray[np.float32]:
    with Image.open(filename) as source:
        image = source.convert("RGB")
        if max(image.size) > maximum_dimension:
            ratio = maximum_dimension / max(image.size)
            image = image.resize(
                (
                    max(1, round(image.width * ratio)),
                    max(1, round(image.height * ratio)),
                ),
                Image.Resampling.LANCZOS,
            )
        return np.asarray(image, dtype=np.float32) / 255.0


def _footprint_coordinates(
    svg_x: NDArray[np.float64],
    svg_y: NDArray[np.float64],
    corners: list[list[float]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    points = np.asarray(corners, dtype=float)
    origin = points[0]
    basis = np.column_stack((points[1] - origin, points[3] - origin))
    inverse = np.linalg.inv(basis)
    relative_x = svg_x - origin[0]
    relative_y = svg_y - origin[1]
    u = inverse[0, 0] * relative_x + inverse[0, 1] * relative_y
    v = inverse[1, 0] * relative_x + inverse[1, 1] * relative_y
    return u, v


def _sample_normalized_image(
    image: NDArray[np.float32], u: NDArray[np.float64], v: NDArray[np.float64]
) -> NDArray[np.float32]:
    row = v * (image.shape[0] - 1)
    col = u * (image.shape[1] - 1)
    return np.stack(
        [
            ndimage.map_coordinates(
                image[..., index], [row, col], order=1, mode="constant", cval=1.0
            )
            for index in range(3)
        ],
        axis=-1,
    ).astype(np.float32)


def _normalized_polyline_world(
    points: tuple[tuple[float, float], ...],
    corners: list[list[float]],
    transform: SvgWorldTransform,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert normalized detailed-image centerline points to world coordinates."""

    normalized = np.asarray(points, dtype=float)
    footprint = np.asarray(corners, dtype=float)
    svg_points = (
        footprint[0]
        + normalized[:, 0, None] * (footprint[1] - footprint[0])
        + normalized[:, 1, None] * (footprint[3] - footprint[0])
    )
    return transform.svg_to_world(svg_points[:, 0], svg_points[:, 1])


def _distance_to_polyline(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    line_x: NDArray[np.float64],
    line_y: NDArray[np.float64],
) -> NDArray[np.float32]:
    """Euclidean distance to a piecewise-linear range axis."""

    distance_squared = np.full(x.shape, np.inf, dtype=np.float64)
    for index in range(len(line_x) - 1):
        x0, y0 = line_x[index], line_y[index]
        dx = line_x[index + 1] - x0
        dy = line_y[index + 1] - y0
        length_squared = dx * dx + dy * dy
        if length_squared <= 1e-12:
            candidate = (x - x0) ** 2 + (y - y0) ** 2
        else:
            position = np.clip(
                ((x - x0) * dx + (y - y0) * dy) / length_squared, 0.0, 1.0
            )
            candidate = (x - (x0 + position * dx)) ** 2 + (
                y - (y0 + position * dy)
            ) ** 2
        distance_squared = np.minimum(distance_squared, candidate)
    return np.sqrt(distance_squared).astype(np.float32)


def _reconcile_water_terrain(data: dict[str, NDArray[Any]]) -> None:
    """Keep categorical water/land semantics consistent after overrides."""

    valid = data["valid_mask"]
    coverage = data["source_coverage"]
    water = (data["surface_water"] >= 0.5) & valid
    land = (~water) & valid
    terrain = data["terrain_class"]
    labels, count = ndimage.label(water)
    terrain[water] = 2
    if count:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        terrain[water & (labels == int(np.argmax(sizes)))] = 1
    terrain[land & ((terrain == 0) | (terrain == 1) | (terrain == 2))] = 3
    terrain[~valid] = 0
    data["terrain_confidence"][water] = np.maximum(
        data["terrain_confidence"][water],
        np.where(coverage[water], 0.98, 0.05),
    )


def _infer_terrain(
    primary: NDArray[np.float32],
    watercolor: NDArray[np.float32],
    agreement: NDArray[np.bool_],
    land_fraction: NDArray[np.float32],
    coverage: NDArray[np.bool_],
    elevation: NDArray[np.float32],
    world_y: NDArray[np.float64],
) -> NDArray[np.int16]:
    terrain = np.zeros(land_fraction.shape, dtype=np.int16)
    land = land_fraction >= 0.5
    water = ~land
    labels, count = ndimage.label(water)
    if count:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        ocean_label = int(np.argmax(sizes))
        terrain[water & (labels == ocean_label)] = 1
        terrain[water & (labels != ocean_label)] = 2
    terrain[land & coverage] = 3

    primary_hsv = _rgb_to_hsv(primary)
    secondary_hsv = _rgb_to_hsv(watercolor)
    p_green = _green_score(primary, primary_hsv)
    s_green = _green_score(watercolor, secondary_hsv)
    green = np.where(agreement, np.maximum(p_green, 0.72 * s_green), p_green)
    p_desert = _desert_score(primary, primary_hsv)
    s_desert = _desert_score(watercolor, secondary_hsv)
    desert = np.where(agreement, np.maximum(p_desert, 0.72 * s_desert), p_desert)
    green = ndimage.gaussian_filter(green, sigma=3)
    desert = ndimage.gaussian_filter(desert, sigma=3)

    terrain[land & coverage & (green > 0.38)] = 7
    terrain[land & coverage & (desert > 0.42) & (world_y < 14.0)] = 8
    covered_y = world_y[coverage]
    if covered_y.size:
        source_south = float(covered_y.min())
        source_span = float(covered_y.max() - source_south)
    else:
        source_south = -86.0
        source_span = 172.0
    tundra_start = source_south + 0.73 * source_span
    ice_start = source_south + 0.83 * source_span
    terrain[land & coverage & (world_y > tundra_start) & (green <= 0.38)] = 9
    ice = (
        land
        & coverage
        & (world_y > ice_start)
        & (primary_hsv[..., 1] < 0.30)
        & (primary_hsv[..., 2] > 0.58)
    )
    terrain[ice] = 10
    # Relief has precedence over broad palette/latitude classes.
    terrain[land & coverage & (elevation >= 0.20)] = 4
    terrain[land & coverage & (elevation >= 0.48)] = 5
    terrain[land & coverage & (elevation >= 0.76)] = 6
    # A single icon or map label must not become an isolated desert biome.
    desert_cells = terrain == 8
    desert_cells = ndimage.binary_opening(desert_cells, iterations=2)
    terrain[(terrain == 8) & ~desert_cells] = 3
    terrain[~coverage] = 0
    return terrain


def _green_score(
    rgb: NDArray[np.float32], hsv: NDArray[np.float32]
) -> NDArray[np.float32]:
    hue = hsv[..., 0]
    hue_gate = np.clip(1.0 - np.abs(hue - 0.31) / 0.16, 0.0, 1.0)
    dominance = np.clip(
        (rgb[..., 1] - 0.5 * (rgb[..., 0] + rgb[..., 2]) + 0.04) / 0.20, 0.0, 1.0
    )
    return hue_gate * dominance * np.clip(hsv[..., 1] / 0.45, 0.0, 1.0)


def _desert_score(
    rgb: NDArray[np.float32], hsv: NDArray[np.float32]
) -> NDArray[np.float32]:
    hue = hsv[..., 0]
    hue_gate = np.clip(1.0 - np.abs(hue - 0.105) / 0.095, 0.0, 1.0)
    warm = np.clip((rgb[..., 0] - rgb[..., 2]) / 0.35, 0.0, 1.0)
    return hue_gate * warm * np.clip(hsv[..., 1] / 0.45, 0.0, 1.0)


def _watercolor_water_mask(rgb: NDArray[np.float32]) -> NDArray[np.bool_]:
    red, green, blue = np.moveaxis(rgb, -1, 0)
    raw = (blue > red * 1.15) & (blue > green * 1.06) & ((blue - red) > 0.07)
    return ndimage.binary_closing(raw, iterations=2)


def _rgb_to_hsv(rgb: NDArray[np.float32]) -> NDArray[np.float32]:
    maximum = rgb.max(axis=-1)
    minimum = rgb.min(axis=-1)
    delta = maximum - minimum
    saturation = np.divide(delta, maximum, out=np.zeros_like(delta), where=maximum > 0)
    hue = np.zeros_like(maximum)
    nonzero = delta > 1e-8
    red = nonzero & (maximum == rgb[..., 0])
    green = nonzero & (maximum == rgb[..., 1])
    blue = nonzero & (maximum == rgb[..., 2])
    red_ratio = np.divide(
        rgb[..., 1] - rgb[..., 2], delta, out=np.zeros_like(delta), where=nonzero
    )
    green_ratio = np.divide(
        rgb[..., 2] - rgb[..., 0], delta, out=np.zeros_like(delta), where=nonzero
    )
    blue_ratio = np.divide(
        rgb[..., 0] - rgb[..., 1], delta, out=np.zeros_like(delta), where=nonzero
    )
    hue[red] = red_ratio[red] % 6.0
    hue[green] = (green_ratio + 2.0)[green]
    hue[blue] = (blue_ratio + 4.0)[blue]
    hue /= 6.0
    return np.stack([hue, saturation, maximum], axis=-1).astype(np.float32)


def _signed_distance(land: NDArray[np.bool_], dx: float) -> NDArray[np.float32]:
    return (
        ndimage.distance_transform_edt(land) * dx
        - ndimage.distance_transform_edt(~land) * dx
    ).astype(np.float32)


def _load_overrides(filename: Path | None) -> list[dict[str, Any]]:
    if filename is None or not filename.exists():
        return []
    raw = json.loads(filename.read_text(encoding="utf-8"))
    return list(raw.get("overrides", []))


def _apply_overrides(
    data: dict[str, NDArray[Any]],
    overrides: list[dict[str, Any]],
    classes: dict[int, str],
    *,
    fields: set[str],
) -> None:
    xx, yy = np.meshgrid(data["x"], data["y"])
    reverse_classes = {name: key for key, name in classes.items()}
    for item in overrides:
        field = item.get("field")
        if field not in fields or field not in data:
            continue
        mask = _polygon_mask(xx, yy, item["polygon"]) & data["valid_mask"]
        value = item["value"]
        if isinstance(value, str):
            value = reverse_classes[value]
        operation = item.get("operation", "set")
        if operation == "set":
            data[field][mask] = value
        elif operation == "add":
            data[field][mask] += value
        elif operation == "multiply":
            data[field][mask] *= value
        else:
            raise ValueError(f"unknown override operation {operation!r}")
        confidence_field = {
            "surface_water": "surface_water_confidence",
            "elevation": "elevation_confidence",
            "terrain_class": "terrain_confidence",
            "climate_zone_id": "climate_confidence",
        }.get(field)
        if confidence_field and "confidence" in item:
            data[confidence_field][mask] = float(item["confidence"])


def _polygon_mask(
    x: NDArray[np.float64], y: NDArray[np.float64], polygon: list[list[float]]
) -> NDArray[np.bool_]:
    points = np.asarray(polygon, dtype=float)
    inside = np.zeros(x.shape, dtype=bool)
    previous = points[-1]
    for current in points:
        x0, y0 = previous
        x1, y1 = current
        crossing = ((y0 > y) != (y1 > y)) & (
            x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-30) + x0
        )
        inside ^= crossing
        previous = current
    return inside


def _names(
    values: NDArray[np.integer[Any]], mapping: dict[int, str]
) -> NDArray[np.str_]:
    maximum = max(len(name) for name in mapping.values())
    result = np.empty(values.shape, dtype=f"<U{maximum}")
    for key, name in mapping.items():
        result[values == key] = name
    return result
