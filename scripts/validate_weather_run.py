"""Check complete archives for finite fields, moisture bounds and hourly budgets."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weather.results import WeatherRun
from scripts.compare_boundaries import edge_metrics


def validate(path):
    run = WeatherRun(path)
    if (
        run.metadata["status"] != "complete"
        or run.hours != run.metadata["config"]["hours"]
    ):
        raise ValueError(f"Run is incomplete: {path}")
    grids = {}
    for level in range(len(run.specs)):
        prefix = f"{level}_"
        valid = run.terrain[prefix + "valid_mask"] > 0
        minimum, maximum = np.inf, -np.inf
        wind_max, rain_max = 0.0, 0.0
        previous = np.zeros(valid.shape)
        for hour in range(run.hours + 1):
            frame = run.frame(hour)
            for name, values in frame.items():
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite {name}: {path}, hour {hour}")
            rain = frame[prefix + "precipitation"]
            accumulated = frame[prefix + "accumulated_precipitation"]
            if frame[prefix + "humidity"].min() < 0 or rain.min() < 0:
                raise ValueError(
                    f"Negative moisture: {path}, hour {hour}, level {level}"
                )
            if prefix + "convective_energy" in frame:
                energy = frame[prefix + "convective_energy"]
                convective_rain = frame[prefix + "convective_precipitation"]
                if (
                    energy.min() < -1e-6
                    or convective_rain.min() < -1e-6
                    or np.any(convective_rain > rain + 1e-5)
                ):
                    raise ValueError(
                        f"Invalid convective budget: {path}, hour {hour}, level {level}"
                    )
            # Saved float32 totals round separately from hourly increments.
            np.testing.assert_allclose(
                accumulated - previous, rain, atol=5e-5, rtol=2e-5
            )
            previous = accumulated.copy()
            t = frame[prefix + "temperature"][valid]
            minimum = min(minimum, float(t.min()))
            maximum = max(maximum, float(t.max()))
            wind_max = max(wind_max, float(frame[prefix + "wind_speed"][valid].max()))
            rain_max = max(rain_max, float(rain[valid].max()))
        grids[str(level)] = dict(
            temperature_range_c=[minimum, maximum],
            max_wind_kmh=wind_max,
            max_rain_mm_h=rain_max,
            accumulated_max_mm=float(previous[valid].max()),
            accumulated_mean_mm=float(previous[valid].mean()),
        )
    return dict(
        status=run.metadata["status"],
        hours=run.hours,
        internal_steps=run.metadata["internal_steps"],
        grids=grids,
        final_edges={str(k): edge_metrics(run, run.hours, k) for k in (1, 2)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for path in args.directories:
        report[str(path)] = validate(path)
        print(f"Validated {path}: {report[str(path)]['hours']} hours", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
