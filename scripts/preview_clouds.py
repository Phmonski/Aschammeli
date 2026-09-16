"""Plot the radiative response at fixed temperature, excluding weather transport."""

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
from weather.radiation import radiative_terms, darkness_weight


def main():
    config = RunConfig(season="summer", start_hour=0)
    sun = SolarForcing(config)
    hours = np.linspace(0, 24, 481)
    light = np.array(
        [sun.illumination(0, 24, h, seasonal_phase=np.pi / 2) for h in hours]
    )
    reference = sun.annual_mean(0, 24)
    fig, axes = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, layout="constrained", facecolor="#f4f1e9"
    )
    for cloud, label, color in (
        (0.0, "Clear sky", "#b76b15"),
        (1.0, "Overcast", "#486d98"),
    ):
        rate, source, transmitted = radiative_terms(
            config,
            light,
            darkness_weight(light),
            cloud,
            reference,
            config.solar_land_heating,
            config.land_thermal_hours,
            12.0,
            12.0,
        )
        axes[0].plot(hours, transmitted, label=label, color=color, lw=2)
        axes[1].plot(hours, source, label=label, color=color, lw=2)
    axes[0].set(ylabel="Sunlight reaching surface (fraction)", ylim=(-0.03, 1.05))
    axes[1].set(
        ylabel="Radiative temperature tendency (K/h)",
        xlabel="Clock hour",
        xlim=(0, 24),
        xticks=np.arange(0, 25, 3),
    )
    for ax in axes:
        ax.axhline(0, color="#555555", lw=0.7)
        ax.grid(alpha=0.15)
        ax.legend()
    fig.suptitle(
        "Cloud feedback · less heating by day, less cooling in darkness\nSummer at (0, 24); temperature held at the annual baseline",
        fontsize=14,
    )
    out = ROOT / "docs/cloud-feedback.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
