"""Find new adverse weather at the same cells that started clear and calm."""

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


def assess(path):
    r = WeatherRun(path)
    s = r.specs[2]
    p = "2_"
    first = r.frame(0)
    fair = (
        (first[p + "relative_humidity"] <= 65)
        & (first[p + "wind_speed"] < 20)
        & (first[p + "precipitation"] < 0.1)
    )
    fair &= r.terrain[p + "valid_mask"].astype(bool)
    # Exclude the outer rows to avoid claiming boundary-only signals as growth.
    fair[:2] = False
    fair[-2:] = False
    fair[:, :2] = False
    fair[:, -2:] = False
    events = {}
    series = {
        key: []
        for key in (
            "max_wind_kmh",
            "rain_max_mm_h",
            "pressure_std_hpa",
            "convective_energy_max",
            "convective_rain_max_mm_h",
            "thunder_cells",
            "blizzard_cells",
        )
    }
    for h in range(r.hours + 1):
        f = r.frame(h)
        series["max_wind_kmh"].append(float(f[p + "wind_speed"].max()))
        series["rain_max_mm_h"].append(float(f[p + "precipitation"].max()))
        series["pressure_std_hpa"].append(float(f[p + "pressure"].std()))
        series["convective_energy_max"].append(float(f[p + "convective_energy"].max()))
        series["convective_rain_max_mm_h"].append(
            float(f[p + "convective_precipitation"].max())
        )
        series["thunder_cells"].append(int((f[p + "thunderstorm_risk"] > 0).sum()))
        series["blizzard_cells"].append(int((f[p + "blizzard_risk"] >= 2).sum()))
        if h == 0:
            continue
        for name, key, threshold in (
            ("rain", "precipitation", 1.0),
            ("gale", "wind_speed", 65.0),
            ("thunder_potential", "thunderstorm_risk", 1),
            ("blizzard_like", "blizzard_risk", 2),
            ("convective_rain", "convective_precipitation", 0.5),
        ):
            mask = fair & (f[p + key] >= threshold)
            if name not in events and mask.any():
                row, col = np.argwhere(mask)[np.argmax(f[p + key][mask])]
                point = dict(x=float(s.x[col]), y=float(s.y[row]))
                events[name] = dict(
                    hour=h,
                    threshold=threshold,
                    **point,
                    initial=r.query(**point, hour=0),
                    developed=r.query(**point, hour=h),
                )
    return dict(
        path=str(path),
        status=r.metadata["status"],
        hours=r.hours,
        initial_fair_interior_cells=int(fair.sum()),
        criteria="Initial RH <=65%, wind <20 km/h, rain <0.1 mm/h; outer two local rows excluded",
        events=events,
        series=series,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = [assess(path) for path in args.directories]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True, layout="constrained")
    for item in report:
        label = Path(item["path"]).name
        for ax, key in zip(
            axes,
            (
                "max_wind_kmh",
                "rain_max_mm_h",
                "pressure_std_hpa",
                "convective_rain_max_mm_h",
            ),
        ):
            ax.plot(item["series"][key], label=label)
    axes[0].axhline(65, color="#666", ls="--", lw=0.8, label="Gale threshold")
    for ax, ylabel in zip(
        axes,
        (
            "Max local wind (km/h)",
            "Max local rain (mm/h)",
            "Local pressure spread (hPa)",
            "Max convective rain (mm/h)",
        ),
    ):
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("Simulation hour")
    fig.suptitle(
        "Weather development from D20-20 starts · regional maxima are not a single point"
    )
    fig.savefig(args.output.with_suffix(".png"), dpi=130)
    plt.close(fig)
    for item in report:
        print(
            item["path"],
            {key: value["hour"] for key, value in item["events"].items()},
            flush=True,
        )


if __name__ == "__main__":
    main()
