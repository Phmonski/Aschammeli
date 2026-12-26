"""Maps, terrain-following cross-sections, and 3D views of ERF forecasts."""

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from .archive import UNITS

CLOUD_THRESHOLD_G_KG = 0.05

FIELD_NAMES = {
    "temperature": "Temperature",
    "potential_temperature": "Potential temperature",
    "relative_humidity": "Relative humidity",
    "wind_speed": "Wind speed",
    "w": "Vertical wind",
    "u": "Eastward wind",
    "v": "Northward wind",
    "absolute_pressure": "Pressure",
    "precipitation": "Precipitation rate",
    "precipitation_accumulated": "Accumulated precipitation",
    "hourly_precipitation": "Hourly precipitation",
    "cloud_condensate": "Cloud water and ice",
    "qv": "Water vapor",
    "qc": "Cloud water",
    "qi": "Cloud ice",
    "qr": "Rainwater",
    "qs": "Snow",
    "qg": "Graupel",
    "z_surf": "Surface elevation",
    "height_msl": "Height above sea level",
}


def field_name(field):
    return FIELD_NAMES.get(field, field.replace("_", " ").capitalize())


def display_values(field, values):
    """Apply display units without changing stored scientific values."""
    values = np.ma.masked_invalid(values)
    if field == "temperature":
        return values - 273.15, "°C"
    if field in ("qv", "qc", "qi", "qr", "qs", "qg", "cloud_condensate"):
        return values * 1000, "g/kg dry air"
    return values, UNITS.get(field, "1")


def map_values(run, seconds, field, altitude_m):
    if field == "cloud_condensate":
        values = run.slice(seconds, "qc", altitude_m) + run.slice(
            seconds, "qi", altitude_m
        )
    else:
        values = run.slice(seconds, field, altitude_m)
    return display_values(field, values)


def color_scale(field, *panels):
    limits = [(float(a.min()), float(a.max())) for a in panels if a.count()]
    low = min((pair[0] for pair in limits), default=0.0)
    high = max((pair[1] for pair in limits), default=1.0)
    if field in ("u", "v", "w", "thermal_tendency"):
        span = max(abs(low), abs(high), 1e-6)
        return "RdBu_r", Normalize(-span, span)
    if field == "relative_humidity":
        return "cividis", Normalize(0, 100)
    if field in (
        "qc",
        "qi",
        "qr",
        "qs",
        "qg",
        "cloud_condensate",
        "precipitation",
        "hourly_precipitation",
        "precipitation_accumulated",
    ):
        return "Blues", Normalize(0, max(high, 1e-6))
    if low == high:
        width = max(abs(low) * 0.01, 1e-3)
        low, high = low - width, high + width
    return ("coolwarm" if field == "temperature" else "viridis"), Normalize(low, high)


class MapPlot:
    """Keep the colorbar, coast, and current zoom while scrubbing time."""

    def __init__(self, run, figure):
        self.axis = figure.add_subplot(111)
        self.image = self.axis.imshow(
            np.zeros_like(run.terrain["surface_water"]),
            origin="lower",
            extent=run.terrain["extent"],
            interpolation="nearest",
        )
        self.axis.set(xlabel="Midgard x · east", ylabel="Midgard y · north")
        water = run.terrain["surface_water"]
        if water.min() < 0.5 < water.max():
            self.axis.contour(
                run.terrain["x"],
                run.terrain["y"],
                water,
                levels=[0.5],
                colors="#354456",
                linewidths=0.7,
            )
        (self.marker,) = self.axis.plot(
            [], [], marker="+", color="#122030", markersize=12, markeredgewidth=1.6
        )
        self.colorbar = figure.colorbar(self.image, ax=self.axis, pad=0.04)

    def update(self, field, values, units, seconds, altitude_m, point):
        cmap, norm = color_scale(field, values)
        self.image.set_data(values)
        self.image.set_cmap(cmap)
        self.image.set_norm(norm)
        self.colorbar.set_label(units)
        x, y = ([], []) if point is None else ([point[0]], [point[1]])
        self.marker.set_data(x, y)
        level = (
            "lowest model layer"
            if altitude_m is None
            else f"{altitude_m / 1000:g} km MSL"
        )
        self.axis.set_title(
            f"{field_name(field)}  ·  {level}  ·  {seconds / 3600:.2f} h"
        )
        return self.axis


def draw_map(run, figure, seconds, field, altitude_m=None, point=None):
    figure.clear()
    values, units = map_values(run, seconds, field, altitude_m)
    return MapPlot(run, figure).update(field, values, units, seconds, altitude_m, point)


def section_values(run, seconds, field, row, column, east_west):
    """Extract a grid-aligned column of cells and their actual model heights."""
    index = np.s_[:, row, :] if east_west else np.s_[:, :, column]
    height = run.read_field(seconds, "volume", "height_msl")[index]
    if field == "cloud_condensate":
        values = (
            run.read_field(seconds, "volume", "qc")[index]
            + run.read_field(seconds, "volume", "qi")[index]
        )
    else:
        values = run.read_field(seconds, "volume", field)[index]
    terrain_index = np.s_[row, :] if east_west else np.s_[:, column]
    elevation = run.terrain["elevation_m"][terrain_index]
    values, units = display_values(field, values)
    values = np.ma.masked_where(height <= elevation, values)
    return height / 1000, values, elevation / 1000, units


def distance_km(run, coordinate):
    world = run.metadata["config"]["world"]
    km_per_unit = world["km_per_unit"]
    coordinates = run.terrain[coordinate]
    return (coordinates - coordinates.mean()) * km_per_unit


def draw_section(run, figure, seconds, field, altitude_m, row, column, east_west):
    height, values, elevation, units = section_values(
        run, seconds, field, row, column, east_west
    )
    cmap, norm = color_scale(field, values)
    axis = figure.add_subplot(111)
    distance = distance_km(run, "x" if east_west else "y")
    mesh = axis.pcolormesh(
        np.broadcast_to(distance, values.shape),
        height,
        values,
        shading="nearest",
        cmap=cmap,
        norm=norm,
        rasterized=True,
    )
    axis.fill_between(distance, min(0, elevation.min()), elevation, color="#647485")
    axis.axvline(distance[column if east_west else row], color="#243448", lw=1, ls="--")
    axis.axhline(altitude_m / 1000, color="#243448", lw=1, ls=":")
    direction = "East" if east_west else "North"
    axis.set(
        xlabel=f"{direction} of domain centre (km)",
        ylabel="Height (km MSL)",
        ylim=(min(0, elevation.min()), height.max()),
    )
    axis.set_title(f"{field_name(field)}  ·  {seconds / 3600:.2f} h", loc="left")
    figure.colorbar(mesh, ax=axis, label=units, pad=0.04)
    return axis


def sampled_indices(size, limit=44):
    return np.linspace(0, size - 1, num=min(size, limit), dtype=int)


def _plot_plane(axis, x, y, z, values, cmap, norm, opacity):
    colors = colormaps[cmap](norm(values), alpha=opacity)
    axis.plot_surface(
        x,
        y,
        np.where(np.ma.getmaskarray(values), np.nan, z),
        facecolors=colors,
        rstride=1,
        cstride=1,
        shade=False,
        linewidth=0,
        antialiased=False,
    )


def _draw_cloud_cells(run, axis, seconds, x, y, altitude_m, row, column, east_west):
    """Plot sampled cloudy cells at their native heights."""
    heights = run.read_field(seconds, "volume", "height_msl")
    cloud = 1000 * (
        run.read_field(seconds, "volume", "qc")
        + run.read_field(seconds, "volume", "qi")
    )
    cloudy = (cloud >= CLOUD_THRESHOLD_G_KG) & (heights > run.terrain["elevation_m"])
    cells = np.flatnonzero(cloudy)
    if cells.size:
        cells = cells[sampled_indices(cells.size, limit=4000)]
        k, j, i = np.unravel_index(cells, cloud.shape)
        high = max(float(cloud.max()), CLOUD_THRESHOLD_G_KG + 1e-6)
        mappable = axis.scatter(
            x[i],
            y[j],
            heights[k, j, i] / 1000,
            c=cloud[k, j, i],
            cmap="Blues",
            norm=Normalize(0, high),
            s=11,
            linewidths=0,
            alpha=0.76,
            depthshade=False,
        )
    else:
        mappable = ScalarMappable(cmap="Blues", norm=Normalize(0, CLOUD_THRESHOLD_G_KG))
        axis.text2D(
            0.02,
            0.94,
            f"No cloud cells ≥ {CLOUD_THRESHOLD_G_KG:g} g/kg",
            transform=axis.transAxes,
            color="#526579",
        )
    section_x, section_y = (
        ([x[0], x[-1]], [y[row], y[row]])
        if east_west
        else ([x[column], x[column]], [y[0], y[-1]])
    )
    axis.plot(section_x, section_y, altitude_m / 1000, color="#506579", ls="--", lw=1.2)
    return mappable, float(heights.max() / 1000)


def draw_volume(
    run, figure, seconds, field, altitude_m, row, column, east_west, camera=None
):
    """Place field slices or cloud cells above the terrain in 3D."""
    x, y = distance_km(run, "x"), distance_km(run, "y")
    ix, iy = sampled_indices(len(x)), sampled_indices(len(y))
    grid = np.ix_(iy, ix)
    xx, yy = np.meshgrid(x[ix], y[iy])
    terrain = run.terrain["elevation_m"][grid] / 1000
    axis = figure.add_subplot(111, projection="3d")
    axis.plot_surface(
        xx,
        yy,
        terrain,
        color="#8a99a4",
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=True,
    )
    if field == "cloud_condensate":
        mappable, top = _draw_cloud_cells(
            run, axis, seconds, x, y, altitude_m, row, column, east_west
        )
        units = "g/kg dry air"
        detail = f"≥ {CLOUD_THRESHOLD_G_KG:g} g/kg"
    else:
        height, section, _, units = section_values(
            run, seconds, field, row, column, east_west
        )
        plane, _ = map_values(run, seconds, field, altitude_m)
        cmap, norm = color_scale(field, plane, section)
        _plot_plane(axis, xx, yy, altitude_m / 1000, plane[grid], cmap, norm, 0.64)

        along = x if east_west else y
        sample = np.ix_(sampled_indices(height.shape[0]), sampled_indices(len(along)))
        zz = height[sample]
        varying = np.broadcast_to(along[sample[1]], zz.shape)
        fixed = np.full(zz.shape, y[row] if east_west else x[column])
        sx, sy = (varying, fixed) if east_west else (fixed, varying)
        _plot_plane(axis, sx, sy, zz, section[sample], cmap, norm, 0.92)
        mappable = ScalarMappable(norm=norm, cmap=cmap)
        top = float(height.max())
        detail = f"{altitude_m / 1000:g} km slice"

    zlo = min(0, terrain.min())
    zhi = max(top, altitude_m / 1000)
    axis.set(
        xlabel="East (km)",
        ylabel="North (km)",
        zlabel="Height (km MSL)",
        xlim=(x[0], x[-1]),
        ylim=(y[0], y[-1]),
        zlim=(zlo, zhi),
    )
    # Keep weather layers legible on wide domains. Axis ticks show actual height.
    axis.set_box_aspect((1, 1, 0.56))
    if camera is None:
        camera = (27, -60, 0)
    axis.view_init(*camera)
    axis.set_title(
        f"{field_name(field)}  ·  {detail}  ·  {seconds / 3600:.2f} h",
        loc="left",
    )
    figure.colorbar(
        mappable,
        ax=axis,
        label=units,
        pad=0.08,
        shrink=0.76,
    )
    return axis
