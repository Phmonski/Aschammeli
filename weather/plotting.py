"""Shared map rendering for the desktop, still images, and animation exports."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from matplotlib.colors import (
    ListedColormap,
    BoundaryNorm,
    LinearSegmentedColormap,
    TwoSlopeNorm,
)
from .phenomena import CATEGORICAL_FIELDS, EVENT_NAMES, EVENT_COLORS, LEVEL_NAMES
from .display import precipitation_type, PRECIPITATION_NAMES, PRECIPITATION_COLORS
from .version import APP_TITLE

FIELDS = {
    "atlas": ("World atlas", None, 0, 1),
    "weather_events": ("Dominant weather signal · estimates", None, 0, 5),
    "storm_risk": ("Windstorm indicator", None, 0, 3),
    "thunderstorm_risk": ("Thunderstorm potential · surface proxy", None, 0, 3),
    "snow_intensity": ("Snow intensity · water-equivalent estimate", None, 0, 3),
    "blizzard_risk": ("Blizzard-like conditions · wind/snow proxy", None, 0, 3),
    "hail_risk": ("Hail potential · surface proxy", None, 0, 3),
    "snowfall_water_equivalent": (
        "Snowfall (mm/h water equivalent, preceding hour estimate)",
        "Blues",
        0,
        6,
    ),
    "sunlight": ("Clear-sky sunlight (fraction of maximum)", "inferno", 0, 1),
    "surface_sunlight": (
        "Sunlight after cloud shading (fraction of maximum)",
        "inferno",
        0,
        1,
    ),
    "cloud_cover": ("Estimated cloud cover (fraction)", "Greys_r", 0, 1),
    "radiative_tendency": (
        "Total radiative temperature tendency (K/h)",
        "RdBu_r",
        -3,
        3,
    ),
    "solar_heating": (
        "Radiative source anomaly, excluding relaxation (K/h)",
        "RdBu_r",
        -2,
        2,
    ),
    "temperature": ("Temperature (°C)", "coolwarm", -25, 40),
    "climate_temperature": (
        "Seasonal climate target (°C, altitude adjusted)",
        "coolwarm",
        -30,
        35,
    ),
    "convective_energy": (
        "Convective energy proxy (J/kg; not sounding CAPE)",
        "magma",
        0,
        2500,
    ),
    "convective_precipitation": (
        "Estimated convective precipitation (mm/h)",
        "Blues",
        0,
        6,
    ),
    "front_strength": ("Air-mass temperature contrast (K/100 km)", "YlOrRd", 0, 5),
    "synoptic_tendency": (
        "Unresolved upper-air pressure forcing (hPa/h)",
        "RdBu_r",
        -0.5,
        0.5,
    ),
    "portal_cooling": ("Tuomela heat-sink tendency (K/h)", "Blues_r", -3, 0),
    "wind_speed": ("Wind (km/h)", "YlGnBu", 0, 80),
    "precipitation": ("Precipitation (mm/h, preceding hour)", "Blues", 0, 6),
    "precipitation_type": (
        "Precipitation type · thunder/hail/blizzard are estimates",
        None,
        0,
        6,
    ),
    "accumulated_precipitation": (
        "Accumulated precipitation (mm water equivalent)",
        "Blues",
        0,
        80,
    ),
    "relative_humidity": ("Relative humidity (%)", "YlGnBu", 0, 100),
    "pressure": ("Pressure anomaly (hPa)", "RdBu_r", -15, 15),
    "elevation": ("Elevation (m, inferred)", "terrain", 0, 4500),
}


def available_fields(run):
    frame = run.frame(0)
    return [
        key
        for key in FIELDS
        if key == "elevation"
        or (
            key == "precipitation_type"
            and "0_precipitation" in frame
            and "0_temperature" in frame
        )
        or (key == "atlas" and "map_image" in run.terrain)
        or f"0_{key}" in frame
    ]


class WeatherMap:
    def __init__(self, run, figure=None):
        self.run = run
        self.figure = figure or Figure(figsize=(11, 7), facecolor="#f4f1e9")
        self.axis = self.figure.add_axes([0.07, 0.10, 0.78, 0.77])
        self.color_axis = self.figure.add_axes([0.90, 0.10, 0.022, 0.77])
        self.colorbar = None

    def draw(self, hour=0, field="temperature", view="continental", point=None):
        ax, run = self.axis, self.run
        if field not in available_fields(run):
            raise ValueError(
                f"Layer {field!r} is not stored in this run; generate a new run to include it"
            )
        if self.colorbar is not None:
            # An extended colorbar installs an axes locator. Reusing that axes
            # wraps the previous locator and repeatedly shortens the next bar.
            self.colorbar.remove()
            self.color_axis = self.figure.add_axes([0.90, 0.10, 0.022, 0.77])
            self.colorbar = None
        self.color_axis.clear()
        self.color_axis.set_visible(field != "atlas")
        ax.clear()
        ax.set_facecolor("#e5e9ed")
        title, cmap, low, high = FIELDS[field]
        color_options = dict(vmin=low, vmax=high)
        cloud_overlay = field == "cloud_cover"
        categorical = field in CATEGORICAL_FIELDS or field == "precipitation_type"
        if cloud_overlay:
            # Clear sky is transparent; thicker clouds cover the source atlas.
            cmap = LinearSegmentedColormap.from_list(
                "cloud_alpha", [(1, 1, 1, 0), (1, 1, 1, 0.92)]
            )
            ax.set_facecolor("#6b859a")
        precipitation_scale = field in (
            "precipitation",
            "snowfall_water_equivalent",
            "convective_precipitation",
        )
        if precipitation_scale:
            # Fixed across hours/runs, with visible drizzle and headroom for
            # heavy showers; a linear 0–6 scale concealed almost all light rain.
            bounds = (0, 0.01, 0.1, 0.5, 1, 2, 4, 8, 16)
            cmap = ListedColormap(
                (
                    "#f4f1e9",
                    "#dbeaf1",
                    "#a8d4e8",
                    "#65b6db",
                    "#288ac1",
                    "#1663a6",
                    "#4b3894",
                    "#842786",
                )
            )
            color_options = dict(norm=BoundaryNorm(bounds, cmap.N))
        if categorical:
            colors = (
                PRECIPITATION_COLORS
                if field == "precipitation_type"
                else (
                    EVENT_COLORS
                    if field == "weather_events"
                    else ("#ebe9e2", "#f4ce75", "#e28a46", "#a32e52")
                )
            )
            cmap = ListedColormap(colors)
            color_options = dict(
                norm=BoundaryNorm(np.arange(-0.5, len(colors) + 0.5), len(colors))
            )
        if field == "solar_heating":
            high = max(
                run.metadata["config"].get("solar_land_heating", 2.0),
                run.metadata["config"].get("solar_water_heating", 0.12),
                0.01,
            )
            low = -high
            color_options = dict(vmin=low, vmax=high)
        frame = run.frame(hour)
        if field == "pressure":
            level = {"global": 0, "continental": 1, "local": 2}[view]
            visible = frame[f"{level}_pressure"][
                run.terrain[f"{level}_valid_mask"].astype(bool)
            ]
            # Developing systems can exceed the old +/-15 hPa legend. Expand
            # the displayed range instead of flattening them into one color;
            # keep zero neutral and show the actual hPa limits on the legend.
            color_options = dict(
                norm=TwoSlopeNorm(
                    vcenter=0.0,
                    vmin=min(low, float(visible.min())),
                    vmax=max(high, float(visible.max())),
                )
            )
        if field == "atlas":
            if "map_image" not in run.terrain:
                raise ValueError(
                    "This older run has no atlas background; choose another layer"
                )
            ax.imshow(
                run.terrain["map_image"],
                origin="upper",
                extent=run.terrain["map_image_extent"],
            )
        elif cloud_overlay and "map_image" in run.terrain:
            ax.imshow(
                run.terrain["map_image"],
                origin="upper",
                extent=run.terrain["map_image_extent"],
            )
        for level, spec in enumerate(run.specs):
            if field != "atlas":
                if field == "precipitation_type":
                    fields = {
                        key: frame[f"{level}_{key}"]
                        for key in (
                            "temperature",
                            "precipitation",
                            "thunderstorm_risk",
                            "hail_risk",
                            "blizzard_risk",
                        )
                    }
                    values = precipitation_type(
                        fields, run.metadata.get("phenomena", {}).get("rules")
                    )
                else:
                    values = (
                        run.terrain[f"{level}_elevation"]
                        * run.metadata["config"]["elevation_metres"]
                        if field == "elevation"
                        else frame[f"{level}_{field}"]
                    )
                visible = run.terrain[f"{level}_valid_mask"].astype(bool).copy()
                if cloud_overlay and level + 1 < len(run.specs):
                    # Transparent child pixels must reveal the atlas, not add
                    # their alpha to a second, underlying parent cloud layer.
                    a, b, c, d = run.specs[level + 1].extent
                    xx, yy = np.meshgrid(spec.x, spec.y)
                    visible &= ~((xx >= a) & (xx < b) & (yy >= c) & (yy < d))
                values = np.ma.masked_where(~visible, values)
                artist = ax.imshow(
                    values,
                    origin="lower",
                    extent=spec.extent,
                    cmap=cmap,
                    **color_options,
                    interpolation="nearest",
                )
                water = run.terrain[f"{level}_surface_water"]
                if (
                    "map_surface_water" not in run.terrain
                    and water.min() < 0.5 < water.max()
                ):
                    ax.contour(
                        spec.x,
                        spec.y,
                        water,
                        levels=[0.5],
                        colors="#283c42",
                        linewidths=0.65,
                    )
            if level:
                a, b, c, d = spec.extent
                ax.add_patch(
                    Rectangle(
                        (a, c),
                        b - a,
                        d - c,
                        fill=False,
                        edgecolor="#3c464e",
                        lw=0.9,
                        linestyle="--",
                    )
                )
                ax.text(
                    a + 0.3, d - 0.3, f"L{level}", fontsize=8, va="top", color="#283c42"
                )
        if field != "atlas" and "map_surface_water" in run.terrain:
            ax.contour(
                run.terrain["map_x"],
                run.terrain["map_y"],
                run.terrain["map_surface_water"],
                levels=[0.5],
                colors="#283c42",
                linewidths=0.6,
            )
        index = {"global": 0, "continental": 1, "local": 2}[view]
        spec = run.specs[index]
        stride = max(1, spec.nx // 18)
        u, v = (
            frame[f"{index}_u"][::stride, ::stride],
            frame[f"{index}_v"][::stride, ::stride],
        )
        ax.quiver(
            spec.x[::stride],
            spec.y[::stride],
            u,
            v,
            color="#25343e",
            alpha=0.55,
            scale=8,
            width=0.002,
        )
        if point:
            ax.plot(
                *point, marker="o", ms=7, color="#ffdc62", markeredgecolor="#263544"
            )
        a, b, c, d = spec.extent
        ax.set(
            xlim=(a, b),
            ylim=(c, d),
            xlabel="World x · east",
            ylabel="World y · north",
            aspect="equal",
        )
        config = run.metadata["config"]
        clock = (config["start_hour"] + hour) % 24
        ax.set_title(
            f"{APP_TITLE} · {config['region'].replace('_', ' ').title()} · {config['season'].title()} · D20 {config['d20']}\n"
            f"Hour {hour} · day {int((config['start_hour']+hour)//24)+1}, {clock:02.0f}:00",
            fontsize=12,
            pad=12,
        )
        if field != "atlas":
            ax.apply_aspect()
            position = ax.get_position()
            self.color_axis.set_position(
                [position.x1 + 0.025, position.y0, 0.022, position.height]
            )
            self.colorbar = self.figure.colorbar(
                artist,
                cax=self.color_axis,
                label=title,
                extend="max" if precipitation_scale else "neither",
            )
            if cloud_overlay:
                self.color_axis.set_facecolor("#6b859a")
            if precipitation_scale:
                self.colorbar.set_ticks(
                    bounds, labels=[f"{value:g}" for value in bounds]
                )
            if categorical:
                labels = (
                    PRECIPITATION_NAMES
                    if field == "precipitation_type"
                    else (
                        EVENT_NAMES if field == "weather_events" else LEVEL_NAMES[field]
                    )
                )
                # Compact legends; full wording appears in the point indicators.
                if field in ("thunderstorm_risk", "hail_risk", "blizzard_risk"):
                    labels = ("No signal", "Low", "Moderate", "High")
                self.colorbar.set_ticks(range(len(labels)), labels=labels)
                self.colorbar.ax.tick_params(labelsize=8)
        return ax


def export_animation(run, filename, field="temperature", view="local", fps=6, stride=1):
    path = Path(filename)
    if path.suffix.lower() not in (".gif", ".mp4"):
        raise ValueError("Animation filename must end in .gif or .mp4")
    if fps <= 0 or stride < 1:
        raise ValueError("FPS and frame stride must be positive")
    if path.suffix.lower() == ".mp4" and not FFMpegWriter.isAvailable():
        raise RuntimeError("MP4 export needs ffmpeg; choose GIF or install ffmpeg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    plot = WeatherMap(run)
    FigureCanvasAgg(plot.figure)
    hours = list(range(0, run.hours + 1, stride))
    if hours[-1] != run.hours:
        hours.append(run.hours)
    animation = FuncAnimation(
        plot.figure, lambda h: [plot.draw(h, field, view)], frames=hours, repeat=False
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = (
        PillowWriter(fps=fps)
        if path.suffix.lower() == ".gif"
        else FFMpegWriter(fps=fps)
    )
    animation.save(str(path), writer=writer, dpi=100)
    return path
