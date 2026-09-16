"""Reproducible 72-hour weather-evolution and rainfall comparison."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weather.results import WeatherRun
from scripts.compare_boundaries import edge_metrics


def metrics(run, level=2):
    prefix = f"{level}_"
    active = run.terrain[prefix + "valid_mask"] > 0
    frames = [run.frame(h) for h in range(run.hours + 1)]
    reference = frames[24][prefix + "pressure"][active]
    series = {
        key: []
        for key in (
            "pressure_correlation_to_hour24",
            "pressure_spatial_std_hpa",
            "wind_mean_kmh",
            "rain_mean_mm_h",
            "rain_max_mm_h",
            "wet_fraction",
        )
    }
    for frame in frames:
        pressure = frame[prefix + "pressure"][active]
        rain = frame[prefix + "precipitation"][active]
        series["pressure_correlation_to_hour24"].append(
            float(np.corrcoef(reference, pressure)[0, 1])
        )
        series["pressure_spatial_std_hpa"].append(float(pressure.std()))
        series["wind_mean_kmh"].append(
            float(frame[prefix + "wind_speed"][active].mean())
        )
        series["rain_mean_mm_h"].append(float(rain.mean()))
        series["rain_max_mm_h"].append(float(rain.max()))
        series["wet_fraction"].append(float((rain >= 0.1).mean()))
    total = frames[-1][prefix + "accumulated_precipitation"][active]
    return dict(
        hours=run.hours,
        local_series=series,
        accumulated_mean_mm=float(total.mean()),
        accumulated_max_mm=float(total.max()),
        final_edges={str(k): edge_metrics(run, run.hours, k) for k in (1, 2)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "docs/dynamics-comparison.png"
    )
    args = parser.parse_args()
    before, after = WeatherRun(args.before), WeatherRun(args.after)
    if before.specs != after.specs or min(before.hours, after.hours) < 72:
        parser.error("Requires identical grids and at least 72 saved hours")
    report = {
        "before": dict(path=str(args.before), **metrics(before)),
        "after": dict(path=str(args.after), **metrics(after)),
        "wet_threshold_mm_h": 0.1,
        "interpretation": "Pattern correlation measures change, not forecast skill or a travel speed.",
    }
    fig, axes = plt.subplots(3, 3, figsize=(15, 12), layout="constrained")
    spec = after.specs[2]
    for row, (label, run) in enumerate((("Previous", before), ("Tuned", after))):
        for col, hour in enumerate((24, 48, 72)):
            ax = axes[row, col]
            f = run.frame(hour)
            im = ax.imshow(
                f["2_pressure"],
                origin="lower",
                extent=spec.extent,
                cmap="RdBu_r",
                vmin=-5,
                vmax=10,
            )
            stride = 3
            ax.quiver(
                spec.x[::stride],
                spec.y[::stride],
                f["2_u"][::stride, ::stride],
                f["2_v"][::stride, ::stride],
                color="#26343d",
                scale=5,
                width=0.004,
            )
            ax.set(title=f"{label} · hour {hour}", xlabel="World x", ylabel="World y")
    fig.colorbar(
        im, ax=axes[:2, :], label="Pressure anomaly (hPa); arrows: wind", shrink=0.8
    )
    for name, label, color in (
        ("before", "Previous", "#928d83"),
        ("after", "Tuned", "#167c91"),
    ):
        m = report[name]["local_series"]
        hours = np.arange(report[name]["hours"] + 1)
        axes[2, 0].plot(
            hours[24:],
            m["pressure_correlation_to_hour24"][24:],
            label=label,
            color=color,
        )
        axes[2, 1].plot(hours, m["rain_max_mm_h"], label=label, color=color)
        axes[2, 2].plot(
            hours, 100 * np.asarray(m["wet_fraction"]), label=label, color=color
        )
    for ax, title, ylabel in zip(
        axes[2],
        (
            "Pressure pattern change after day one",
            "Strongest local precipitation",
            "Local area receiving rain or snow",
        ),
        ("Correlation with hour 24", "mm/h (preceding hour)", "Area ≥ 0.1 mm/h (%)"),
    ):
        ax.set(title=title, xlabel="Simulation hour", ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle(
        "Alba / Chryseia · autumn · D20 1 · identical preview grids", fontsize=16
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=140)
    plt.close(fig)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
