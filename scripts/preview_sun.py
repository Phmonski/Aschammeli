"""Rebuild docs/solar-cycle.png from the same illumination used by FiPy."""

from pathlib import Path
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weather.config import RunConfig
from weather.solar import SolarForcing


def main():
    config = RunConfig(start_hour=0)
    sun = SolarForcing(config)
    fig, axes = plt.subplots(
        2, 2, figsize=(13, 10), layout="constrained", facecolor="#f4f1e9"
    )
    fig.suptitle(
        "Midgard sunlight · seasonal orbit tilt, day length and northern polar nights",
        fontsize=16,
    )
    ax = axes[0, 0]
    ax.axhline(0, color="#3a4a40", lw=2)
    ax.axhspan(-75, 0, color="#15263f", alpha=0.12)
    for season, color in (
        ("summer", "#bd7019"),
        ("spring", "#3b816b"),
        ("winter", "#3c65a3"),
    ):
        seasonal = SolarForcing(RunConfig(season=season, start_hour=0))
        phase = seasonal.seasonal_phase(0)
        positions = [
            seasonal.position(hour, seasonal_phase=phase)
            for hour in np.linspace(0, 24, 241)
        ]
        ax.plot(
            [p.x for p in positions],
            [p.z for p in positions],
            color=color,
            label=season.title(),
            lw=2,
        )
    ax.text(0, 3, "Midgard plane", ha="center", fontsize=9)
    ax.legend(loc="upper right")
    ax.set(
        xlim=(-70, 70),
        ylim=(-75, 75),
        aspect="equal",
        xlabel="East position (map units)",
        ylabel="Height above disk (map units)",
        title="Tilted and lifted orbit · east/height projection",
    )

    with np.load(ROOT / "generated_geography/level1/geography.npz") as geo:
        gx, gy, water = (geo[key] for key in ("x", "y", "surface_water"))
    x, y = np.meshgrid(np.linspace(-45, 45, 270), np.linspace(-17, 44, 183))
    for ax, season in ((axes[0, 1], "summer"), (axes[1, 0], "winter")):
        seasonal = SolarForcing(RunConfig(season=season, start_hour=0))
        light = seasonal.illumination(x, y, 12)
        artist = ax.imshow(
            light,
            origin="lower",
            extent=(-45, 45, -17, 44),
            vmin=0,
            vmax=1,
            cmap="inferno",
        )
        ax.contour(gx, gy, water, levels=[0.5], colors="#ace4e0", linewidths=0.6)
        if season == "winter":
            ax.axhline(
                seasonal.position(12).y + config.sun_patch_radius,
                color="white",
                linestyle="--",
                lw=1,
            )
            ax.text(-42, 37, "Northern polar night", color="white", fontsize=10)
        ax.set(
            xlim=(-45, 45),
            ylim=(-17, 44),
            xlabel="East (map units)",
            ylabel="North (map units)",
            title=f"{season.title()} · 12:00 · clear-sky illumination",
        )
        fig.colorbar(artist, ax=ax, label="Fraction of maximum sunlight", shrink=0.8)

    ax = axes[1, 1]
    north = np.linspace(-17, 44, 123)
    days = np.arange(365)
    duration = np.zeros((len(north), len(days)))
    # Freeze seasonal position during each sampled day, count positive light.
    for day in days:
        phase = sun.seasonal_phase(day * 24)
        for hour in np.arange(0.125, 24, 0.25):
            duration[:, day] += 0.25 * (
                sun.illumination(0, north, hour, seasonal_phase=phase) > 0
            )
    artist = ax.imshow(
        duration,
        origin="lower",
        extent=(0, 365, -17, 44),
        aspect="auto",
        vmin=0,
        vmax=24,
        cmap="cividis",
    )
    ax.axhline(42, color="white", ls=":", lw=0.8)
    ax.set(
        xticks=[0, 91.25, 182.5, 273.75, 365],
        xticklabels=["Spring", "Summer", "Autumn", "Winter", "Spring"],
        ylabel="North (map units)",
        title="Daylight duration through the year · at east position x = 0",
    )
    fig.colorbar(artist, ax=ax, label="Hours with any sunlight", shrink=0.8)
    out = ROOT / "docs/solar-cycle.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
