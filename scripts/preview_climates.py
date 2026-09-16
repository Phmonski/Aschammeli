"""Render the implemented seasonal targets and their atlas registration."""

from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weather.config import RunConfig
from weather.model import Simulation
from weather.climate import RegionalClimate


def main():
    sim = Simulation(RunConfig(hours=1, resolution=4))
    terrain = sim.map_terrain
    x, y = np.meshgrid(terrain["map_x"], terrain["map_y"])
    water = terrain["map_surface_water"]
    height = terrain["map_elevation"] * sim.config.elevation_metres
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    for ax, season in zip(axes.ravel(), ("winter", "spring", "summer", "autumn")):
        c = RegionalClimate(
            replace(sim.config, season=season), sim.regional_climate.extent
        )
        target = c.sample(x, y, water, height).at(0)[0]
        im = ax.pcolormesh(
            x, y, target, cmap="coolwarm", vmin=-30, vmax=35, shading="nearest"
        )
        ax.contour(x, y, water, levels=[0.5], colors="#23353d", linewidths=0.5)
        ax.contour(
            x,
            y,
            c.portal_weight(x, y),
            levels=[0.2, 0.7],
            colors="#763199",
            linewidths=0.7,
        )
        ax.set(title=season.title(), xlabel="World x", ylabel="World y", aspect="equal")
    fig.colorbar(
        im,
        ax=axes.ravel(),
        label="Seasonal air-temperature target (°C), including terrain lapse; portal contours",
    )
    fig.suptitle(
        "Regional Midgard climates · editable fantasy targets, not measured climate normals"
    )
    out = ROOT / "docs/regional-climates.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(15, 10), layout="constrained")
    extent = sim.regional_climate.extent
    ax.imshow(terrain["map_image"], extent=extent, origin="upper")
    a, b, c, d = extent
    for p in sim.regional_climate.profiles:
        xx = a + p["centre"][0] * (b - a)
        yy = d - p["centre"][1] * (d - c)
        ax.plot(xx, yy, "o", color="#b32835", ms=4)
        ax.annotate(
            p["name"],
            (xx, yy),
            xytext=(3, 6),
            textcoords="offset points",
            fontsize=8,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
        )
    ax.set(
        title="Climate profile control points on the supplied atlas",
        xlabel="World x",
        ylabel="World y",
    )
    fig.savefig(ROOT / "docs/climate-registration.png", dpi=130)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
