"""Human-readable validation figures for alignment, seams, and fields."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle
from numpy.typing import NDArray

from .config import GeographyConfig, GridBounds
from .grids import GeographyGrid
from .svg_parser import MidgardSvg

FIELD_STYLES = {
    "surface_water": ("Blues", 0.0, 1.0),
    "elevation": ("terrain", 0.0, 1.0),
    "terrain_class": ("tab20", 0.0, 11.0),
    "climate_zone_id": ("tab20", 0.0, 10.0),
    "base_temperature": ("coolwarm", -30.0, 40.0),
    "base_humidity": ("YlGnBu", 0.0, 1.0),
}


def generate_validation_products(
    *,
    output_directory: str | Path,
    config: GeographyConfig,
    canonical: Mapping[str, NDArray[Any]],
    level0: GeographyGrid,
    level1: GeographyGrid,
    local_grids: Mapping[str, GeographyGrid],
    footprints: list[dict[str, Any]],
) -> None:
    output = Path(output_directory)
    validation = output / "validation"
    validation.mkdir(parents=True, exist_ok=True)
    local_bounds = {name: grid.bounds for name, grid in local_grids.items()}

    for field in FIELD_STYLES:
        _plot_canonical_field(
            validation / f"{field}.png", canonical, field, config, local_bounds
        )
    _plot_overview(validation / "overview.png", canonical, config, local_bounds)
    _plot_grid_preview(output / "level0" / "preview.png", level0, "level0")
    _plot_grid_preview(output / "level1" / "preview.png", level1, "level1")
    for name, grid in local_grids.items():
        _plot_grid_preview(
            output / "level2" / name / "preview.png", grid, f"level2/{name}"
        )
    _plot_stitch_diagnostics(
        validation / "stitch_diagnostics.png", config.source_svg, footprints
    )
    if config.world_map:
        plot_relief_comparison(validation / "relief_comparison.png", canonical, config)
    _plot_source_alignment(
        validation / "source_alignment.png", canonical, config, local_bounds
    )


def _plot_canonical_field(
    filename: Path,
    data: Mapping[str, NDArray[Any]],
    field: str,
    config: GeographyConfig,
    local_bounds: Mapping[str, GridBounds],
) -> None:
    figure, axis = plt.subplots(figsize=(8, 8), constrained_layout=True)
    values = np.asarray(data[field])
    masked = np.ma.masked_where(~np.asarray(data["valid_mask"]), values)
    cmap, vmin, vmax = FIELD_STYLES[field]
    image = axis.imshow(
        masked,
        origin="lower",
        extent=(
            -config.world_radius,
            config.world_radius,
            -config.world_radius,
            config.world_radius,
        ),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    _add_footprints(axis, config.continent_bounds, local_bounds)
    axis.set(
        title=field, xlabel="world x (east)", ylabel="world y (north)", aspect="equal"
    )
    figure.colorbar(image, ax=axis, shrink=0.78)
    figure.savefig(filename, dpi=150)
    plt.close(figure)


def _plot_overview(
    filename: Path,
    data: Mapping[str, NDArray[Any]],
    config: GeographyConfig,
    local_bounds: Mapping[str, GridBounds],
) -> None:
    figure, axis = plt.subplots(figsize=(8, 8), constrained_layout=True)
    values = np.ma.masked_where(~np.asarray(data["valid_mask"]), data["land_fraction"])
    axis.imshow(
        values,
        origin="lower",
        extent=(
            -config.world_radius,
            config.world_radius,
            -config.world_radius,
            config.world_radius,
        ),
        cmap="BrBG",
        vmin=0,
        vmax=1,
    )
    axis.add_patch(
        Circle((0, 0), config.world_radius, fill=False, color="black", lw=1.5)
    )
    _add_footprints(axis, config.continent_bounds, local_bounds)
    axis.set(
        title="Midgard disk and nested-grid footprints",
        xlabel="world x (east)",
        ylabel="world y (north)",
        aspect="equal",
    )
    axis.legend(loc="lower left")
    figure.savefig(filename, dpi=150)
    plt.close(figure)


def _plot_grid_preview(filename: Path, grid: GeographyGrid, name: str) -> None:
    fields = list(FIELD_STYLES)
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    extent = (
        grid.bounds.x0,
        grid.bounds.x0 + grid.bounds.width,
        grid.bounds.y0,
        grid.bounds.y0 + grid.bounds.height,
    )
    for axis, field in zip(axes.flat, fields, strict=True):
        cmap, vmin, vmax = FIELD_STYLES[field]
        values = np.ma.masked_where(~grid["valid_mask"], grid[field])
        image = axis.imshow(
            values,
            origin="lower",
            extent=extent,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
            aspect="equal",
        )
        axis.set_title(field)
        figure.colorbar(image, ax=axis, shrink=0.7)
    figure.suptitle(f"{name} geography")
    filename.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(filename, dpi=130)
    plt.close(figure)


def _plot_stitch_diagnostics(
    filename: Path, source_svg: Path, footprints: list[dict[str, Any]]
) -> None:
    source = MidgardSvg(source_svg)
    reference = source.render_global_reference(1200)
    geometry = source.geometry
    figure, (map_axis, overlap_axis) = plt.subplots(
        1, 2, figsize=(16, 6), constrained_layout=True
    )
    extent = (
        geometry.min_x,
        geometry.min_x + geometry.width,
        geometry.min_y + geometry.height,
        geometry.min_y,
    )
    map_axis.imshow(reference, extent=extent)
    for item in footprints:
        corners = np.asarray(item["corners"])
        map_axis.add_patch(
            Polygon(corners, fill=False, edgecolor="orange", lw=0.7, alpha=0.85)
        )
    map_axis.set(
        title="Regional image footprints (candidate seams)",
        xlim=extent[:2],
        ylim=extent[2:],
    )

    width = 600
    height = round(width * geometry.height / geometry.width)
    yy, xx = np.mgrid[0:height, 0:width]
    svg_x = geometry.min_x + (xx + 0.5) * geometry.width / width
    svg_y = geometry.min_y + (yy + 0.5) * geometry.height / height
    overlap = np.zeros((height, width), dtype=np.int16)
    for item in footprints:
        overlap += _points_in_polygon(svg_x, svg_y, np.asarray(item["corners"])).astype(
            np.int16
        )
    shown = overlap_axis.imshow(
        overlap, origin="upper", extent=extent, cmap="magma", vmin=0
    )
    overlap_axis.set(
        title="Count of overlapping regional rasters", xlim=extent[:2], ylim=extent[2:]
    )
    figure.colorbar(shown, ax=overlap_axis, shrink=0.75)
    figure.savefig(filename, dpi=150)
    plt.close(figure)


def _plot_source_alignment(
    filename: Path,
    data: Mapping[str, NDArray[Any]],
    config: GeographyConfig,
    local_bounds: Mapping[str, GridBounds],
) -> None:
    vector_land = np.asarray(data["land_fraction"]) >= 0.5
    coverage = np.asarray(data["source_coverage"])
    watercolor_land = np.asarray(data["watercolor_land_evidence"])
    agreement = np.asarray(data["watercolor_vector_agreement"])
    diagnostic = np.zeros(vector_land.shape + (3,), dtype=float)
    diagnostic[..., 0] = vector_land
    diagnostic[..., 1] = watercolor_land
    diagnostic[..., 2] = agreement
    diagnostic[~coverage] = np.nan
    figure, axis = plt.subplots(figsize=(8, 8), constrained_layout=True)
    axis.imshow(
        diagnostic,
        origin="lower",
        extent=(
            -config.world_radius,
            config.world_radius,
            -config.world_radius,
            config.world_radius,
        ),
    )
    _add_footprints(axis, config.continent_bounds, local_bounds)
    axis.set(
        title="Source alignment (R=SVG land, G=watercolor land, B=agreement)",
        xlabel="world x (east)",
        ylabel="world y (north)",
        aspect="equal",
    )
    figure.savefig(filename, dpi=150)
    plt.close(figure)


def _add_footprints(
    axis: Any, continent: GridBounds, local_bounds: Mapping[str, GridBounds]
) -> None:
    axis.add_patch(
        Rectangle(
            (continent.x0, continent.y0),
            continent.width,
            continent.height,
            fill=False,
            edgecolor="red",
            linewidth=1.4,
            label="Level 1",
        )
    )
    colors = plt.get_cmap("tab10").colors
    for index, (name, local) in enumerate(local_bounds.items()):
        axis.add_patch(
            Rectangle(
                (local.x0, local.y0),
                local.width,
                local.height,
                fill=False,
                edgecolor=colors[index % len(colors)],
                linewidth=1.1,
                label=f"L2 {name}",
            )
        )


def _points_in_polygon(
    x: NDArray[np.float64], y: NDArray[np.float64], polygon: NDArray[np.float64]
) -> NDArray[np.bool_]:
    inside = np.zeros(x.shape, dtype=bool)
    previous = polygon[-1]
    for current in polygon:
        x0, y0 = previous
        x1, y1 = current
        inside ^= ((y0 > y) != (y1 > y)) & (
            x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-30) + x0
        )
        previous = current
    return inside


def plot_relief_comparison(filename, data, config):
    """Inspect inferred relief against the registered world reference."""
    from PIL import Image
    from matplotlib.colors import LightSource, LinearSegmentedColormap
    from .coordinates import SvgWorldTransform

    svg = MidgardSvg(config.source_svg)
    points = np.asarray(svg.world_reference_footprint())
    transform = SvgWorldTransform(
        config.svg_world_center_x,
        config.svg_world_center_y,
        config.svg_world_radius,
        config.world_radius,
    )
    px, py = transform.svg_to_world(points[:, 0], points[:, 1])
    source_extent = (px.min(), px.max(), py.min(), py.max())
    bounds = config.continent_bounds
    selection = np.ix_(
        (data["y"] >= bounds.y0) & (data["y"] < bounds.y0 + bounds.height),
        (data["x"] >= bounds.x0) & (data["x"] < bounds.x0 + bounds.width),
    )
    z = np.asarray(data["elevation"])[selection]
    water = np.asarray(data["surface_water"])[selection] >= 0.5
    cmap = LinearSegmentedColormap.from_list(
        "midgard_relief", ["#7da476", "#b9ba83", "#b49c71", "#928b80", "#eeeae1"]
    )
    relief = LightSource(azdeg=315, altdeg=40).shade(
        z,
        cmap=cmap,
        vmin=0,
        vmax=1,
        vert_exag=1.5,
        dx=config.canonical_dx,
        dy=config.canonical_dx,
        blend_mode="soft",
    )
    relief[water, :3] = [0.36, 0.55, 0.66]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
    with Image.open(config.world_map) as image:
        axes[0].imshow(image, origin="upper", extent=source_extent)
    extent = (bounds.x0, bounds.x0 + bounds.width, bounds.y0, bounds.y0 + bounds.height)
    axes[1].imshow(relief, origin="lower", extent=extent)
    for ax, title in zip(
        axes,
        (
            "Registered source · weltkarte.jpg",
            "Inferred relief · map-guided ridges and lowlands",
        ),
    ):
        ax.set(
            title=title,
            xlim=extent[:2],
            ylim=extent[2:],
            xlabel="World x",
            ylabel="World y",
            aspect="equal",
        )
    fig.suptitle(
        "Midgard terrain · relative heights and valley shapes are inferred, not surveyed",
        fontsize=13,
    )
    fig.savefig(filename, dpi=160)
    plt.close(fig)
