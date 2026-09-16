#!/usr/bin/env python3
"""Build canonical and nested Midgard geography products."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geography import (
    GeographyConfig,
    GridBounds,
    MidgardGeography,
    SvgWorldTransform,
    build_canonical,
)
from geography.io import save_arrays, save_grid, save_metadata
from geography.validation import generate_validation_products


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="geography_config.json")
    parser.add_argument("--output", default="generated_geography")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    config = GeographyConfig.from_file(args.config)
    output = Path(args.output).resolve()
    print("Inspecting and extracting canonical SVG geography...")
    canonical, extraction_metadata = build_canonical(config)
    save_arrays(output / "canonical" / "canonical_geography.npz", canonical)

    geography = MidgardGeography(
        canonical, world_radius=config.world_radius, config=config
    )
    print("Generating refined named Level 2 regions...")
    local_bounds = _named_local_bounds(
        config, extraction_metadata["stitched_footprints"]
    )
    local_grids = {
        name: geography.generate_grid(bounds, config.local_dx)
        for name, bounds in local_bounds.items()
    }
    print("Propagating the same refined geography into Level 1 and Level 0...")
    level1 = geography.generate_continental_grid()
    level0 = geography.generate_global_grid(config.global_dx)
    save_grid(output / "level0" / "geography.npz", level0)
    save_grid(output / "level1" / "geography.npz", level1)
    legacy_files = (
        output / "level2" / "geography.npz",
        output / "level2" / "preview.png",
    )
    for legacy in legacy_files:
        if legacy.exists():
            legacy.unlink()
    for name, grid in local_grids.items():
        save_grid(output / "level2" / name / "geography.npz", grid)

    metadata = _metadata(
        config, canonical, level0, level1, local_grids, extraction_metadata
    )
    save_metadata(output / "metadata.json", metadata)
    _write_report(output / "extraction_report.md", metadata)

    if not args.skip_validation:
        print("Rendering validation products...")
        generate_validation_products(
            output_directory=output,
            config=config,
            canonical=canonical,
            level0=level0,
            level1=level1,
            local_grids=local_grids,
            footprints=extraction_metadata["stitched_footprints"],
        )
    print(f"Geography products written to {output}")


def _metadata(
    config: GeographyConfig,
    canonical: dict[str, np.ndarray[Any, Any]],
    level0: Any,
    level1: Any,
    local_grids: dict[str, Any],
    extraction: dict[str, Any],
) -> dict[str, Any]:
    valid = canonical["valid_mask"]
    fields = {
        "surface_water": {
            "provenance": "direct SVG compound land/water path inside source coverage; low-confidence open-water fallback outside coverage",
            "units": "fraction (0 land, 1 water)",
            "resampling": "subcell area mean",
        },
        "land_fraction": {
            "provenance": "derived as 1 - surface_water",
            "units": "fraction",
        },
        "elevation": {
            "provenance": "explicit world and regional mountain guides with deterministic multiscale relief and coastal taper",
            "units": "normalized inferred elevation (0 sea level, 1 configured summit scale)",
            "limitation": "not physical altitude; no numerical elevations or contours exist in the source",
        },
        "terrain_class": {
            "provenance": "water connectivity derived from SVG mask; land classes inferred from global and registered regional palettes, latitude, relative elevation, and explicit Alba interpretation",
            "units": "categorical ID",
        },
        "terrain_confidence": {
            "provenance": "per-cell confidence in terrain classification, raised by detailed-map and explicit regional evidence",
            "units": "fraction",
        },
        "detailed_map_id": {
            "provenance": "registered detailed regional raster footprint; zero means no detailed-map coverage",
            "units": "categorical ID",
        },
        "detailed_map_confidence": {
            "provenance": "coverage confidence for the registered detailed-map source",
            "units": "fraction",
        },
        "mountain_range_id": {
            "provenance": "named range guides in registered detailed-map coordinates",
            "units": "categorical ID",
        },
        "distance_to_coast": {
            "provenance": "derived Euclidean distance transform of canonical land mask",
            "units": "model units; negative water, positive land",
        },
        "climate_zone_id": {
            "provenance": "inferred conservatively from north/south position, coast distance, terrain, and elevation",
            "units": "categorical ID",
        },
        "base_temperature": {
            "provenance": "derived equilibrium field from solver-compatible meridional gradient, climate zone, and normalized elevation lapse",
            "units": "degrees C (model climatology)",
        },
        "base_humidity": {
            "provenance": "derived equilibrium fraction from water, coast distance, climate, and vegetation",
            "units": "fraction",
        },
        "evaporation_factor": {
            "provenance": "derived surface coefficient from water fraction and terrain class",
            "units": "dimensionless fraction",
        },
    }

    def describe_grid(grid: Any) -> dict[str, Any]:
        return {
            "shape": list(grid.shape),
            "bounds": {
                "x0": grid.bounds.x0,
                "y0": grid.bounds.y0,
                "width": grid.bounds.width,
                "height": grid.bounds.height,
            },
            "dx": grid.dx,
            "dy": grid.dy,
        }

    grid_metadata = {
        "level0": describe_grid(level0),
        "level1": describe_grid(level1),
        "level2": {name: describe_grid(grid) for name, grid in local_grids.items()},
    }
    return {
        "format_version": 1,
        "coordinate_system": {
            "center": [0.0, 0.0],
            "positive_x": "east",
            "positive_y": "north",
            "world_shape": "disk",
            "world_radius": config.world_radius,
            "svg_y_inverted": True,
            "svg_alignment_status": "entire source map fitted isotropically inside Level 1 with ocean margin; configurable",
        },
        "configuration": config.to_metadata(),
        "source_hashes_sha256": {
            str(config.source_svg): _sha256(config.source_svg),
            str(config.watercolor_map): _sha256(config.watercolor_map),
            **(
                {str(config.world_map): _sha256(config.world_map)}
                if config.world_map
                else {}
            ),
            str(config.simulation_file): _sha256(config.simulation_file),
            **{
                str(item.filename): _sha256(item.filename)
                for item in config.detailed_maps
            },
            **(
                {str(config.overrides_file): _sha256(config.overrides_file)}
                if config.overrides_file and config.overrides_file.exists()
                else {}
            ),
        },
        "fields": fields,
        "terrain_classes": extraction["terrain_classes"],
        "climate_classes": extraction["climate_classes"],
        "grids": grid_metadata,
        "canonical": {
            "shape": extraction["canonical_shape"],
            "dx": extraction["canonical_dx"],
            "valid_cells": int(valid.sum()),
            "source_covered_valid_fraction": float(
                canonical["source_coverage"][valid].mean()
            ),
            "watercolor_vector_land_agreement_fraction": extraction[
                "watercolor_vector_land_agreement_fraction"
            ],
        },
        "svg_inspection": extraction["svg_inspection"],
        "stitching": {
            "regional_image_count": len(extraction["stitched_footprints"]),
            "missing_external_image_count": sum(
                not item["embedded"] for item in extraction["stitched_footprints"]
            ),
            "assessment": "Detailed rasters are affinely registered through their SVG footprints. Overlaps, map furniture, unequal native scales, and style differences remain explicit uncertainty sources.",
        },
        "detailed_map_refinements": extraction["detailed_map_refinements"],
        "world_relief_guides": extraction["world_relief_guides"],
        "world_reference_footprint": extraction["world_reference_footprint"],
        "relief_method": extraction["relief_method"],
        "known_uncertainties": [
            "The SVG has no explicit circular world edge; alignment is configurable.",
            "The source map is a continental inset; the remainder of the world disk is intentionally low-confidence ocean.",
            "No numerical altitude or contour data exist; elevation is a normalized procedural reconstruction constrained by interpreted range guides.",
            "The watercolor coastline differs from the detailed SVG; it is used only as secondary evidence in agreement areas.",
            "Mountain positions are interpreted from the maps; crest shape, valleys, widths and summit heights are inferred, not surveyed.",
            "Climate values are broad model climatology, not lore-authoritative or short-term weather.",
        ],
    }


def _write_report(filename: Path, metadata: dict[str, Any]) -> None:
    inspection = metadata["svg_inspection"]
    counts = inspection["element_counts"]
    stitching = metadata["stitching"]
    canonical = metadata["canonical"]
    local_lines = "\n".join(
        f"- `{name}`: {details['shape'][1]} × {details['shape'][0]} cells, "
        f"x=[{details['bounds']['x0']:.2f}, {details['bounds']['x0'] + details['bounds']['width']:.2f}], "
        f"y=[{details['bounds']['y0']:.2f}, {details['bounds']['y0'] + details['bounds']['height']:.2f}]"
        for name, details in metadata["grids"]["level2"].items()
    )
    detail_lines = "\n".join(
        f"- `{item['name']}` from `{Path(item['filename']).name}`: "
        f"{item['covered_land_cells']} covered land cells; "
        f"{item['relief_refined_cells']} range-refined cells; chains: "
        + ", ".join(range_item["name"] for range_item in item["mountain_ranges"])
        for item in metadata["detailed_map_refinements"]
    )
    alba = next(
        item for item in metadata["detailed_map_refinements"] if item["name"] == "alba"
    )
    alba_ranges = ", ".join(item["name"] for item in alba["mountain_ranges"])
    alba_biome = alba["confirmed_biome"]
    text = f"""# Midgard geography extraction report

## Directly extracted

- The SVG is an Inkscape document with a `{inspection['view_box']['width']:.5f} × {inspection['view_box']['height']:.5f}` view box, `{counts.get('path', 0)}` paths, `{counts.get('circle', 0)}` circles, and `{counts.get('image', 0)}` image elements.
- `surface_water` is rasterized from the compound vector path labeled `Midgard`; this preserves coastlines, islands, lakes, and narrow mapped waterways before area resampling.
- The supplied weltkarte.jpg is registered using the SVG world-image footprint; it and the standalone watercolor map supply broad terrain and vegetation evidence. No live text, numerical altitudes, or contour elevations were found.

## Derived and inferred

- `land_fraction`, signed `distance_to_coast`, grid validity, and source coverage are derived.
- Elevation is normalized rather than metres. It uses interpreted mountain axes from weltkarte.jpg and the existing detailed maps, with deterministic multiscale crest variation, foothills, and coastal taper. The watercolor corroborates the broad landforms. Labels and map texture are no longer converted to heights. Detailed traces replace overlapping world guides where available. Water elevation is forced to zero.
- Land terrain classes combine conservative palette/relief inference with registered regional evidence. `swamp` is explicitly represented where the detailed Alba map supports it.
- Climate bands span the mapped north/south extent rather than the mostly ocean disk. Equilibrium temperature, humidity, and evaporation are broad model inferences. Confidence grids accompany water, elevation, and climate.

## Alignment and stitching

- The SVG contains `{stitching['regional_image_count']}` regional image footprints outside the two world-reference images; `{stitching['missing_external_image_count']}` use unresolved external paths.
- Regional rasters overlap, have unequal scales and several rotations. Each supplied detailed map is affinely registered through its matching SVG footprint; vector coastlines remain authoritative.
- Watercolor/vector land agreement within covered cells is `{canonical['watercolor_vector_land_agreement_fraction']:.3f}`. The watercolor source only contributes terrain evidence where the two land masks agree.
- The complete source map is fitted isotropically inside the existing Level-1 rectangle with at least 2 model units of ocean margin. The rest of the circular Level-0 world is intentionally low-confidence ocean.

## Named Level-2 grids

Bounds are derived reproducibly from the named regional image footprints in the SVG, expanded by the configured margin, snapped to the 0.25-unit grid, and clipped to Level 1.

{local_lines}

## Detailed regional revisions

{detail_lines}

- Alba explicitly records the three relevant ranges: {alba_ranges}.
- The previously configured `{alba_biome['name']}` contributes {alba_biome['forest_cells']} forest cells and {alba_biome['swamp_cells']} swamp cells at canonical/Level-2 resolution.
- KanThaiPan's principal snowy chains use peak calibrations of 0.90–1.00, making them the dominant high mountain system in the refined regional data.
- Level 2 is generated first from the refined canonical evidence; Level 1 and Level 0 are then area-resampled from exactly the same source.

## Manual correction priorities

1. Confirm or calibrate `SVG_WORLD_CENTER_X`, `SVG_WORLD_CENTER_Y`, and `SVG_WORLD_RADIUS` against lore control points.
2. Add world-coordinate polygons to `geography_overrides.yaml` for authoritative ranges, biomes, lakes/coasts, and climate regions.
3. Replace normalized elevation with lore-backed altitude anchors if they become available.
4. Review and refine the configured mountain centerlines, widths, and relative peaks against additional lore maps.
5. Review the Level-2 previews and relief-placement masks before treating normalized elevation as lore-authoritative altitude.
"""
    filename.parent.mkdir(parents=True, exist_ok=True)
    filename.write_text(text, encoding="utf-8")


def _sha256(filename: Path) -> str:
    digest = hashlib.sha256()
    with filename.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _named_local_bounds(
    config: GeographyConfig, footprints: list[dict[str, Any]]
) -> dict[str, GridBounds]:
    """Derive named Level-2 bounds from registered SVG regional images."""

    transform = SvgWorldTransform(
        config.svg_world_center_x,
        config.svg_world_center_y,
        config.svg_world_radius,
        config.world_radius,
    )
    by_label = {item["label"]: item for item in footprints}
    continent = config.continent_bounds
    continent_x1 = continent.x0 + continent.width
    continent_y1 = continent.y0 + continent.height
    result: dict[str, GridBounds] = {}
    for region in config.local_regions:
        missing = [label for label in region.source_labels if label not in by_label]
        if missing:
            raise ValueError(
                f"Level-2 region {region.name!r} has missing SVG labels: {missing}"
            )
        corners = np.concatenate(
            [
                np.asarray(by_label[label]["corners"], dtype=float)
                for label in region.source_labels
            ]
        )
        world_x, world_y = transform.svg_to_world(corners[:, 0], corners[:, 1])
        x0 = _snap_down(
            float(world_x.min()) - region.margin, continent.x0, config.local_dx
        )
        x1 = _snap_up(
            float(world_x.max()) + region.margin, continent.x0, config.local_dx
        )
        y0 = _snap_down(
            float(world_y.min()) - region.margin, continent.y0, config.local_dx
        )
        y1 = _snap_up(
            float(world_y.max()) + region.margin, continent.y0, config.local_dx
        )
        x0, x1 = max(x0, continent.x0), min(x1, continent_x1)
        y0, y1 = max(y0, continent.y0), min(y1, continent_y1)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(
                f"Level-2 region {region.name!r} does not intersect Level 1"
            )
        result[region.name] = GridBounds(x0, y0, x1 - x0, y1 - y0)
    return result


def _snap_down(value: float, origin: float, spacing: float) -> float:
    return origin + np.floor((value - origin) / spacing) * spacing


def _snap_up(value: float, origin: float, spacing: float) -> float:
    return origin + np.ceil((value - origin) / spacing) * spacing


if __name__ == "__main__":
    main()
