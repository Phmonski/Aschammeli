#!/usr/bin/env python3
"""Measure growth from small changes to Midgard's initial temperature field."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.erf.test_erf_parent import write_deck
from scripts.erf.test_erf_regional_storm import REPLAY_ENGINE, input_hashes, simulate
from scripts.erf.test_erf_storm_boundaries import digest
from scripts.erf.test_erf_weather_calibration import prepare_continuation
from scripts.erf.test_midgard_supercell import stock_settings
from weather.atmosphere.archive import atomic_json
from weather.atmosphere.backend import extract
from weather.atmosphere.prepare import CP

CALIBRATION = ROOT / "runs/erf-short-weather-calibration"
MEMBERS = {
    # source case, signed change in the bubble's amplitude, end time
    "fair-warm": ("fair-wsm6", 0.1, 5400),
    "benchmark-warm": ("benchmark-wsm6", 0.1, 3600),
    "benchmark-cool": ("benchmark-wsm6", -0.1, 3600),
    "fair-control": ("fair-wsm6", 0.0, 5400),
    "midgard-warm": ("midgard-strong-trigger-wsm6", 0.1, 2400),
    "benchmark-repeat": ("benchmark-wsm6", 0.0, 600),
}
PAIRS = ("fair-warm", "benchmark-warm", "benchmark-cool", "midgard-warm")
LABELS = {
    "fair-warm": "Fair +0.10 K",
    "benchmark-warm": "Benchmark +0.10 K",
    "benchmark-cool": "Benchmark −0.10 K",
    "midgard-warm": "Midgard storm +0.10 K",
}
LOCAL_COARSE = np.s_[16:48, 16:48]
NEST_COARSE = np.s_[12:28, 12:28]
VALID_RAIN_CENTRES = np.s_[3:-3, 3:-3]
RAIN_THRESHOLD_MM = 0.5
WIND_LIMIT_M_S = 1.0
FSS_LIMIT = 0.8


def prepare_member(output, source, delta_k, seconds):
    output.mkdir()
    for name in input_hashes(source).keys() - {"inputs"}:
        shutil.copyfile(source / name, output / name)
    settings = stock_settings(source / "inputs")
    settings["midgard.bubble_k"] = (
        f"{float(settings['midgard.bubble_k']) + delta_k:.9g}"
    )
    settings["stop_time"] = str(seconds)
    write_deck(output / "inputs", settings)


def run_members(root, calibration, engine, members, ranks, jobs):
    provenance = json.loads(engine.with_name("provenance.json").read_bytes())
    if any(
        digest(engine.with_name(name)) != provenance[f"{name}_sha256"]
        for name in ("erf_exec", "midgard_extract")
    ):
        raise ValueError("The engine or extractor differs from its recorded checksum")
    for source_name in {MEMBERS[name][0] for name in members}:
        source = calibration / source_name
        meta = json.loads((source / "run.json").read_bytes())
        if provenance != meta["engine"] or input_hashes(source) != meta["input_hashes"]:
            raise ValueError(
                f"{source_name} requires its recorded engine and initial inputs"
            )

    def run(name):
        source_name, delta_k, seconds = MEMBERS[name]
        source, output = calibration / source_name, root / name
        if name == "fair-control":
            prepare_continuation(source, output, seconds)
        else:
            prepare_member(output, source, delta_k, seconds)
        simulate(output, engine, ranks, provenance)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(run, members))


def fields(path, extractor, prefix, seconds, level):
    plot = path / f"{prefix}{seconds // 4:05d}"
    if not (plot / "job_info").is_file():
        raise ValueError(f"{path.name} has no completed {plot.name}")
    model_time, result = extract(
        plot,
        extractor,
        level=level,
        index_origin=[56, 56, 0] if level == 1 else [0, 0, 0],
    )
    if model_time != seconds or not all(np.isfinite(a).all() for a in result.values()):
        raise ValueError(f"Invalid fields in {path.name}/{plot.name}")
    return result


def rainfall(path, extractor, seconds):
    parent = fields(path, extractor, "rain", seconds, 0)["precip_total_accum"][0]
    fine = fields(path, extractor, "rain", seconds, 1)["precip_total_accum"][0]
    local = parent[LOCAL_COARSE].copy()
    # Verify both forecasts on the same 4 km grid. Averaging the four 2 km
    # subcells preserves precipitation per unit area inside the nest.
    local[NEST_COARSE] = fine.reshape(16, 2, 16, 2).mean(axis=(1, 3))
    return local


def fractions_score(reference, candidate, width_cells):
    a, b = (
        uniform_filter(x.astype(float), size=width_cells, mode="constant")[
            VALID_RAIN_CENTRES
        ]
        for x in (reference, candidate)
    )
    denominator = np.sum(a * a + b * b)
    if denominator == 0:
        return None
    return float(np.clip(1 - np.sum((a - b) ** 2) / denominator, 0, 1))


def first_sustained(series, qualifies):
    for before, after in zip(series, series[1:]):
        if qualifies(before) and qualifies(after):
            return before["seconds"]
    return None


def compare_pair(control, member, extractor, end_seconds):
    volume_series = []
    initial = None
    for seconds in range(0, end_seconds + 1, 300):
        x, y = (fields(p, extractor, "plt", seconds, 1) for p in (control, member))
        du, dv, dw, dt = (
            y[key] - x[key]
            for key in ("x_velocity", "y_velocity", "z_velocity", "temp")
        )
        if seconds == 0:
            initial = {
                name: float(np.abs(y[name] - values).max())
                for name, values in x.items()
            }
        energy = 0.5 * (du**2 + dv**2 + CP / 287.0 * dt**2)
        lowest_wind_squared = du[0] ** 2 + dv[0] ** 2
        volume_series.append(
            dict(
                seconds=seconds,
                fine_difference_energy_j_kg=float(
                    np.average(energy, weights=x["detJ"])
                ),
                fine_lowest_wind_rmse_m_s=float(np.sqrt(lowest_wind_squared.mean())),
                fine_lowest_wind_max_delta_m_s=float(
                    np.sqrt(lowest_wind_squared.max())
                ),
                fine_updraft_rmse_m_s=float(
                    np.sqrt(np.average(dw**2, weights=x["detJ"]))
                ),
            )
        )

    rain_series = []
    history = []
    for seconds in range(0, end_seconds + 1, 120):
        x, y = (rainfall(p, extractor, seconds) for p in (control, member))
        history.append((x, y))
        if len(history) < 6:
            continue
        x0, y0 = history.pop(0)
        reference = (x - x0) >= RAIN_THRESHOLD_MM
        candidate = (y - y0) >= RAIN_THRESHOLD_MM
        rain_series.append(
            dict(
                seconds=seconds,
                wet_union_cells=int((reference | candidate)[VALID_RAIN_CENTRES].sum()),
                fss_4_km=fractions_score(reference, candidate, 1),
                fss_12_km=fractions_score(reference, candidate, 3),
                fss_28_km=fractions_score(reference, candidate, 7),
            )
        )
    qualifying = [row for row in rain_series if row["wet_union_cells"] >= 3]
    rain_crossings = {}
    rain_minima = {}
    for scale in (4, 12, 28):
        key = f"fss_{scale}_km"
        rain_crossings[str(scale)] = first_sustained(
            rain_series,
            lambda row: row["wet_union_cells"] >= 3
            and row[key] is not None
            and row[key] < FSS_LIMIT,
        )
        rain_minima[str(scale)] = min(
            (row[key] for row in qualifying if row[key] is not None), default=None
        )
    energy_peak = max(volume_series, key=lambda row: row["fine_difference_energy_j_kg"])
    return dict(
        control=str(control),
        member=str(member),
        end_seconds=end_seconds,
        initial_max_absolute_difference=initial,
        peak_energy_j_kg=energy_peak["fine_difference_energy_j_kg"],
        peak_energy_seconds=energy_peak["seconds"],
        peak_lowest_wind_rmse_m_s=max(
            f["fine_lowest_wind_rmse_m_s"] for f in volume_series
        ),
        peak_lowest_wind_max_delta_m_s=max(
            f["fine_lowest_wind_max_delta_m_s"] for f in volume_series
        ),
        first_sustained_wind_seconds=first_sustained(
            volume_series,
            lambda row: row["fine_lowest_wind_rmse_m_s"] >= WIND_LIMIT_M_S,
        ),
        control_final_peak_rain_mm=float(x.max()),
        member_final_peak_rain_mm=float(y.max()),
        first_sustained_fss_seconds=rain_crossings,
        min_fss=rain_minima,
        volume_series=volume_series,
        rain_series=rain_series,
    )


def verify_repeat(calibration, member, extractor):
    reference = calibration / "benchmark-wsm6"
    counted = 0
    for prefix, cadence in (("plt", 300), ("rain", 120)):
        for seconds in range(0, 601, cadence):
            for level in (0, 1):
                x, y = (
                    fields(p, extractor, prefix, seconds, level)
                    for p in (reference, member)
                )
                for name in x:
                    np.testing.assert_array_equal(
                        x[name],
                        y[name],
                        err_msg=f"{prefix} {seconds}s level {level} {name}",
                    )
                counted += len(x)
    return dict(end_seconds=600, identical_field_comparisons=counted)


def summarize(root, calibration, engine, pairs, through_seconds, control_override=None):
    extractor = engine.with_name("midgard_extract")

    def analyze(name):
        source, delta_k, end = MEMBERS[name]
        if control_override is not None:
            end = through_seconds
        elif through_seconds is not None:
            end = min(end, through_seconds)
        control = control_override or (
            root / "fair-control"
            if name == "fair-warm" and end > 3600
            else calibration / source
        )
        outcome = compare_pair(control, root / name, extractor, end)
        outcome["amplitude_change_k"] = delta_k
        return outcome

    with ThreadPoolExecutor(max_workers=min(len(pairs), 4)) as pool:
        results = dict(zip(pairs, pool.map(analyze, pairs)))
    repeat_path = root / "benchmark-repeat"
    repeat = (
        verify_repeat(calibration, repeat_path, extractor)
        if (repeat_path / "plt00150/job_info").is_file()
        else None
    )
    atomic_json(root / "summary.json", dict(pairs=results, repeat=repeat))
    write_report(root, results, repeat)


def write_report(root, results, repeat):
    import matplotlib.pyplot as plt

    fig, (energy_ax, wind_ax, rain_ax) = plt.subplots(
        1, 3, figsize=(13.2, 4), layout="constrained"
    )
    colors = dict(zip(PAIRS, ("#4b7586", "#a55b3d", "#665394", "#4b8a70")))
    for name, row in results.items():
        color = colors[name]
        samples = row["volume_series"]
        time = [frame["seconds"] / 60 for frame in samples]
        energy_ax.plot(
            time,
            [frame["fine_difference_energy_j_kg"] for frame in samples],
            marker="o",
            markersize=2.5,
            color=color,
            label=LABELS[name],
        )
        wind_ax.plot(
            time,
            [frame["fine_lowest_wind_rmse_m_s"] for frame in samples],
            marker="o",
            markersize=2.5,
            color=color,
        )
        rain = row["rain_series"]
        for scale, style in ((4, "-"), (12, "--")):
            scores = [
                f[f"fss_{scale}_km"] if f["wet_union_cells"] >= 3 else None
                for f in rain
            ]
            rain_ax.plot(
                [f["seconds"] / 60 for f in rain],
                [v if v is not None else np.nan for v in scores],
                linestyle=style,
                color=color,
            )
    energy_ax.set(
        title="Growth of the 3D difference",
        ylabel="Difference energy (J/kg)",
        yscale="log",
    )
    energy_ax.legend(frameon=False, loc="best", fontsize=8)
    wind_max = max(r["peak_lowest_wind_rmse_m_s"] for r in results.values())
    if wind_max >= WIND_LIMIT_M_S:
        wind_ax.axhline(WIND_LIMIT_M_S, linestyle="--", linewidth=1, color="#81919b")
    wind_ax.set(
        title="Horizontal wind at about 250 m",
        ylabel="Vector RMSE (m/s)",
        ylim=(0, max(0.01, 1.08 * wind_max)),
    )
    rain_min = min(
        (
            value
            for r in results.values()
            for value in (r["min_fss"]["4"], r["min_fss"]["12"])
            if value is not None
        ),
        default=FSS_LIMIT,
    )
    rain_ax.axhline(FSS_LIMIT, linestyle=":", linewidth=1, color="#81919b")
    rain_ax.set(
        title="Rain agreement · 4 km solid, 12 km dashed",
        ylabel="Fractions skill score",
        ylim=(max(0, min(FSS_LIMIT, rain_min) - 0.05), 1.03),
    )
    for ax in (energy_ax, wind_ax, rain_ax):
        ax.set(
            xlabel="Simulated time (minutes)",
            xlim=(0, max(r["end_seconds"] for r in results.values()) / 60),
        )
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "error-growth.png", dpi=170, facecolor="white")
    plt.close(fig)

    descriptions = {
        "fair-warm": "The fair case added a weak warm bubble to a control without one.",
        "benchmark-warm": "The warmer benchmark increased the 3 K bubble by 0.10 K.",
        "benchmark-cool": "The cooler benchmark decreased the 3 K bubble by 0.10 K.",
        "midgard-warm": "The Midgard storm pair started from the 5 K trigger that produced rain in the calibration.",
    }
    lines = [
        "# Sensitivity to initial temperature in the Midgard regional model",
        "",
        "Each pair used the 256 km live regional grid, the shifted 64 km nest at "
        "2 km spacing, WSM6 microphysics, and the same forcing and external "
        "boundary settings. Each nest exchanged fields with its own evolving "
        "parent grid. The changes were confined to the existing initial "
        "temperature bubble at 2 km altitude. Its analytic peak was changed by 0.10 K.",
        *(descriptions[name] for name in results),
        "",
        "| Pair | Compared through (min) | Initial peak Δθ (K) | Peak wind RMSE (m/s) | "
        "Largest cell wind difference (m/s) | Wind crossing (min) | 4 km rain crossing (min) | 12 km rain crossing (min) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def crossing(value, end, has_events=True):
        if not has_events:
            return "—"
        return f"{value / 60:g}" if value is not None else f"Through {end / 60:g}"

    for name, row in results.items():
        end = row["end_seconds"]
        rain4, rain12 = (
            crossing(
                row["first_sustained_fss_seconds"][scale],
                end,
                row["min_fss"][scale] is not None,
            )
            for scale in ("4", "12")
        )
        lines.append(
            f"| {LABELS[name]} | {end / 60:g} | {row['initial_max_absolute_difference']['theta']:.4f} | "
            f"{row['peak_lowest_wind_rmse_m_s']:.3f} | "
            f"{row['peak_lowest_wind_max_delta_m_s']:.3f} | "
            f"{crossing(row['first_sustained_wind_seconds'], end)} | {rain4} | {rain12} |"
        )
    lines += [
        "",
        "The wind crossing is the first of two consecutive five-minute saves with "
        "a spatial RMS difference of at least 1 m/s in the horizontal wind vector "
        "in the lowest fine layer. Rain crossings use two consecutive two-minute "
        "saves below an FSS of 0.8. The event is at least 0.5 mm in the preceding "
        "ten minutes. The rain field is area-averaged to a common 4 km grid. Scores "
        "use 4, 12 and 28 km square neighborhoods centered in the interior of the "
        "same 128 km square. A score counts when the union covers at least three "
        "4 km cells. A dash means no qualifying rain, and 'Through' gives the "
        "end of a sampled window with no sustained crossing. The cutoffs are "
        "choices for this experiment.",
        "",
        "![Temperature and wind difference growth and rainfall agreement](error-growth.png)",
        "",
        "| Pair | Peak energy (J/kg) | Peak time (min) | Peak / initial energy | Minimum 4 km FSS | "
        "Minimum 12 km FSS | Minimum 28 km FSS | End peak rain, control / member (mm) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in results.items():
        initial = row["volume_series"][0]["fine_difference_energy_j_kg"]
        scores = [row["min_fss"][key] for key in ("4", "12", "28")]
        score_labels = [
            f"{value:.3f}" if value is not None else "—" for value in scores
        ]
        lines.append(
            f"| {LABELS[name]} | {row['peak_energy_j_kg']:.3g} | "
            f"{row['peak_energy_seconds'] / 60:g} | "
            f"{row['peak_energy_j_kg'] / initial:.2g} | {' | '.join(score_labels)} | "
            f"{row['control_final_peak_rain_mm']:.2f} / {row['member_final_peak_rain_mm']:.2f} |"
        )
    if repeat is not None:
        lines += [
            "",
            f"The ten-minute unperturbed benchmark repeat matched all "
            f"{repeat['identical_field_comparisons']} saved field comparisons exactly.",
        ]
    lines += [
        "",
        "## Comparison with published experiments",
        "",
        "- Hohenegger and Schär ran a 2.2 km Alpine model with identical large-scale "
        "boundary conditions. Their experiments used several kinds of perturbation, "
        "including random temperature changes between −0.1 and +0.1 K and separate "
        "localized anomalies. Some error-growth hot spots appeared away from the "
        "initial perturbation after one to two hours. Midgard uses a compact amplitude "
        "change in a pre-existing trigger and samples a much smaller region. "
        "[Hohenegger and Schär, 2007](https://iacweb.ethz.ch/doc/publications/2007_Hohenegger_JAS.pdf)",
        "",
        "- Selz and Craig used a 2.8 km COSMO forecast over Europe and the eastern "
        "Atlantic with 0.01 K standard-deviation temperature noise. They reported an "
        "initial energy e-folding time of about half an hour and precipitation-region "
        "saturation after roughly 3–10 hours. Midgard uses the same horizontal-wind "
        "and temperature difference-energy formula, averaged by volume inside its "
        "fine nest. The perturbation pattern, domain and sample times differ. "
        "[Selz and Craig, 2015](https://journals.ametsoc.org/doi/10.1175/MWR-D-14-00140.1)",
        "",
        "- Roberts and Lean assessed rainfall forecasts against radar at multiple "
        "neighborhood sizes. Here FSS measures agreement between two simulated rain "
        "fields. It helps show whether small changes move rain locally or produce a "
        "different pattern at wider scales. "
        "[Roberts and Lean, 2008](https://centaur.reading.ac.uk/31220/1/Roberts2008a.pdf)",
        "",
        "These runs sample a few controlled perturbations of idealized weather. "
        "Initial humidity and wind errors, evolving large-scale uncertainty, "
        "additional weather regimes and longer lead times remain open tests.",
        "",
        "[Measurements](summary.json) · [Reproduction commands](../../ATMOSPHERE_3D.md#initial-condition-predictability)",
    ]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=CALIBRATION)
    parser.add_argument("--engine-path", type=Path, default=REPLAY_ENGINE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--member", choices=MEMBERS, action="append")
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--report", action="store_true", help="compare completed member outputs"
    )
    parser.add_argument(
        "--through-seconds", type=int, help="cap the report at a common saved time"
    )
    parser.add_argument(
        "--control", type=Path, help="compare one member with a continued control"
    )
    args = parser.parse_args()
    if min(args.ranks, args.jobs) < 1:
        parser.error("Ranks and jobs must be positive")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.control is not None and not args.report:
        parser.error("--control requires --report")
    if args.report:
        if args.through_seconds is not None and (
            args.through_seconds <= 0 or args.through_seconds % 600
        ):
            parser.error("--through-seconds must be a positive multiple of 600")
        pairs = tuple(dict.fromkeys(args.member or PAIRS))
        if any(name not in PAIRS for name in pairs):
            parser.error("Choose perturbed members for the report")
        if args.control is not None and (
            len(pairs) != 1 or args.through_seconds is None
        ):
            parser.error("--control requires one --member and --through-seconds")
        summarize(
            root,
            args.calibration.resolve(),
            args.engine_path.resolve(),
            pairs,
            args.through_seconds,
            args.control.resolve() if args.control is not None else None,
        )
        return
    run_members(
        root,
        args.calibration.resolve(),
        args.engine_path.resolve(),
        tuple(dict.fromkeys(args.member or MEMBERS)),
        args.ranks,
        args.jobs,
    )


if __name__ == "__main__":
    main()
