"""Compare nested edge mismatch and alternating pressure errors in two runs."""

from pathlib import Path
import sys
import argparse
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weather.results import WeatherRun
from weather.model import interpolate, STATE


def edge_metrics(run, hour, level):
    frame = run.frame(hour)
    spec = run.specs[level]
    x, y = np.meshgrid(spec.x, spec.y)
    edge = np.zeros(x.shape, bool)
    edge[[0, -1], :] = True
    edge[:, [0, -1]] = True
    mismatch = frame[f"{level}_pressure"] - interpolate(
        run.specs[level - 1], frame[f"{level-1}_pressure"], x, y
    )
    # Unscaled second differences emphasize cell-to-cell alternating errors in
    # the four outer rows/columns. Compare only identical grid configurations.
    strips = np.concatenate(
        [
            np.diff(mismatch[:4, :], n=2, axis=0).ravel(),
            np.diff(mismatch[-4:, :], n=2, axis=0).ravel(),
            np.diff(mismatch[:, :4], n=2, axis=1).ravel(),
            np.diff(mismatch[:, -4:], n=2, axis=1).ravel(),
        ]
    )
    wind = frame[f"{level}_wind_speed"]
    return dict(
        pressure_edge_mismatch_rms_hpa=float(np.sqrt(np.mean(mismatch[edge] ** 2))),
        pressure_outer_second_difference_rms_hpa=float(np.sqrt(np.mean(strips**2))),
        max_edge_wind_kmh=float(wind[edge].max()),
        max_interior_wind_kmh=float(wind[~edge].max()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--hour", type=int, default=24)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "docs/boundary-comparison.png"
    )
    args = parser.parse_args()
    before, after = WeatherRun(args.before), WeatherRun(args.after)
    if before.specs != after.specs:
        parser.error("Comparisons require identical grid extents and spacing")
    if args.hour < 0 or args.hour > min(before.hours, after.hours):
        parser.error("Comparison hour must be present in both runs")
    report = dict(
        before=str(args.before),
        after=str(args.after),
        comparison_hour=args.hour,
        before_metrics={str(i): edge_metrics(before, args.hour, i) for i in (1, 2)},
        after_metrics={str(i): edge_metrics(after, args.hour, i) for i in (1, 2)},
        after_history={
            str(h): {str(i): edge_metrics(after, h, i) for i in (1, 2)}
            for h in sorted(set(range(0, after.hours + 1, 12)) | {after.hours})
        },
    )
    # Legacy archives predate the prognostic convective-energy field.
    common_state = [
        key
        for key in STATE
        if f"0_{key}" in before.frame(0) and f"0_{key}" in after.frame(0)
    ]
    report["compared_global_fields"] = common_state
    report["global_fields_unchanged_through_comparison_hour"] = all(
        np.array_equal(before.frame(h)[f"0_{key}"], after.frame(h)[f"0_{key}"])
        for h in range(args.hour + 1)
        for key in common_state
    )
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), layout="constrained")
    for row, level in enumerate((1, 2)):
        for col, (field, run, label) in enumerate(
            (
                ("pressure", before, "Original"),
                ("pressure", after, "Fixed"),
                ("wind_speed", before, "Original"),
                ("wind_speed", after, "Fixed"),
            )
        ):
            ax = axes[row, col]
            spec = run.specs[level]
            limits = (-20, 20) if level == 1 else (-5, 15)
            if field == "wind_speed":
                limits = (0, 90)
            im = ax.imshow(
                run.frame(args.hour)[f"{level}_{field}"],
                origin="lower",
                extent=spec.extent,
                cmap="RdBu_r" if field == "pressure" else "YlGnBu",
                vmin=limits[0],
                vmax=limits[1],
            )
            ax.set(
                title=f'{label} · L{level} {field.replace("_"," ")}',
                xlabel="World x",
                ylabel="World y",
            )
            fig.colorbar(
                im,
                ax=ax,
                shrink=0.8,
                label="hPa anomaly" if field == "pressure" else "km/h",
            )
    fig.suptitle(
        f"Nested boundary correction · identical setup at hour {args.hour}", fontsize=16
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=140)
    plt.close(fig)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)
    print(json.dumps(report["after_metrics"], indent=2))


if __name__ == "__main__":
    main()
