"""Conservative broad climate inference and equilibrium field generation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .config import GeographyConfig

CLIMATE_CLASSES: dict[int, str] = {
    0: "unknown",
    1: "polar",
    2: "subpolar",
    3: "cool_oceanic",
    4: "cool_continental",
    5: "temperate_oceanic",
    6: "temperate_continental",
    7: "warm_temperate",
    8: "subtropical",
    9: "arid",
    10: "highland",
}


def infer_climate(
    *,
    y: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    source_coverage: NDArray[np.bool_],
    land_fraction: NDArray[np.float32],
    elevation: NDArray[np.float32],
    elevation_confidence: NDArray[np.float32],
    terrain_class: NDArray[np.int16],
    distance_to_coast: NDArray[np.float32],
    world_radius: float,
) -> tuple[NDArray[np.int16], NDArray[np.float32]]:
    """Infer broad, intentionally non-Koeppen climate categories."""

    yy = np.broadcast_to(y[:, None], valid_mask.shape)
    coastal = distance_to_coast < 3.0
    # Calibrate latitude bands to the mapped north/south extent, not the ocean disk.
    covered_rows = yy[source_coverage]
    south, north = (
        np.percentile(covered_rows, [0, 100]) if covered_rows.size else (-18.0, 44.0)
    )
    latitude = np.clip((yy - south) / max(north - south, 1), 0, 1)
    land = land_fraction >= 0.5

    zone = np.full(valid_mask.shape, 0, dtype=np.int16)
    # North-to-south bands reflect the current model's monotonic temperature
    # convention rather than claiming an Earth-like latitude projection.
    zone[valid_mask & (latitude >= 0.93)] = 1
    zone[valid_mask & (latitude >= 0.83) & (latitude < 0.93)] = 2
    zone[valid_mask & (latitude >= 0.64) & (latitude < 0.83) & coastal] = 3
    zone[valid_mask & (latitude >= 0.64) & (latitude < 0.83) & ~coastal] = 4
    zone[valid_mask & (latitude >= 0.48) & (latitude < 0.64) & coastal] = 5
    zone[valid_mask & (latitude >= 0.48) & (latitude < 0.64) & ~coastal] = 6
    zone[valid_mask & (latitude >= 0.30) & (latitude < 0.48)] = 7
    zone[valid_mask & (latitude < 0.30)] = 8

    # Explicitly inferred biome/relief evidence takes precedence over bands.
    zone[valid_mask & land & (terrain_class == 9)] = 2  # tundra/subpolar
    zone[valid_mask & land & (terrain_class == 10)] = 1  # mapped ice/polar
    zone[valid_mask & land & (terrain_class == 8)] = 9  # desert
    highland = valid_mask & land & (elevation >= 0.52) & (elevation_confidence >= 0.35)
    zone[highland] = 10

    confidence = np.where(source_coverage, 0.46, 0.15).astype(np.float32)
    confidence += np.where(coastal & source_coverage, 0.08, 0.0).astype(np.float32)
    confidence += np.where((zone == 9) | (zone == 10), 0.16, 0.0).astype(np.float32)
    confidence += np.where(
        (terrain_class == 9) | (terrain_class == 10), 0.12, 0.0
    ).astype(np.float32)
    confidence += np.where(terrain_class == 11, 0.10, 0.0).astype(np.float32)
    confidence[~valid_mask] = 0.0
    return zone, np.clip(confidence, 0.0, 0.85)


def derive_equilibrium_fields(
    *,
    config: GeographyConfig,
    y: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    surface_water: NDArray[np.float32],
    elevation: NDArray[np.float32],
    terrain_class: NDArray[np.int16],
    climate_zone_id: NDArray[np.int16],
    distance_to_coast: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Build equilibrium tendencies, not instantaneous weather."""

    yy = np.broadcast_to(y[:, None], valid_mask.shape)
    # Map spans tropical south to icy north. Fitting it into a large ocean disk
    # must not compress its climate gradient into a few degrees.
    map_north = (
        config.svg_world_center_y * config.world_radius / config.svg_world_radius
    )
    map_south = map_north - 566.58777 * config.world_radius / config.svg_world_radius
    latitude = np.clip((yy - map_south) / (map_north - map_south), 0, 1)
    temperature = (
        config.reference_temperature
        + 20.0
        - 1.9 * config.pole_temperature_drop * latitude
        - config.elevation_lapse * elevation
    )
    zone_offset = np.array([0.0, -7.0, -3.0, -1.0, -1.5, 0.0, 0.5, 2.0, 4.0, 3.0, -2.0])
    temperature = temperature + zone_offset[climate_zone_id]

    coastal_influence = np.exp(
        -np.maximum(distance_to_coast, 0.0) / config.coast_humidity_scale
    )
    humidity_by_zone = np.array(
        [0.45, 0.35, 0.44, 0.66, 0.50, 0.68, 0.53, 0.48, 0.46, 0.18, 0.48]
    )
    humidity = humidity_by_zone[climate_zone_id]
    humidity = np.where(
        climate_zone_id == 9,
        humidity,
        np.maximum(humidity, 0.42 + 0.26 * coastal_influence),
    )
    humidity = humidity * (1.0 - surface_water) + 0.82 * surface_water
    humidity += np.where(terrain_class == 7, 0.08, 0.0)  # forest
    humidity += np.where(terrain_class == 11, 0.18, 0.0)  # mapped swamp
    humidity = np.clip(humidity, 0.05, 1.0)

    land_evaporation = np.full(valid_mask.shape, 0.24, dtype=float)
    land_evaporation[terrain_class == 7] = 0.36
    land_evaporation[terrain_class == 11] = 0.68
    land_evaporation[terrain_class == 8] = 0.09
    land_evaporation[(terrain_class == 9) | (terrain_class == 10)] = 0.12
    land_evaporation[(terrain_class == 5) | (terrain_class == 6)] = 0.18
    evaporation = land_evaporation * (1.0 - surface_water) + 0.92 * surface_water

    temperature = temperature.astype(np.float32)
    humidity = humidity.astype(np.float32)
    evaporation = np.clip(evaporation, 0.0, 1.0).astype(np.float32)
    # Outside-disk values remain finite for easy serialization; valid_mask is
    # authoritative and the public sampler returns fill values there.
    return temperature, humidity, evaporation
