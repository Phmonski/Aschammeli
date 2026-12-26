#!/usr/bin/env python3
"""Run and compare longer regional forecasts against Earth observations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.erf.erf_earth_observations import (
    FAIR_DAYS,
    FAIR_HOURS,
    RADAR,
    RADAR_FORMAT,
    STORMS,
    download_observations,
    lindenberg_station,
    lindenberg_wind,
    observation_urls,
    radar_square,
)
from scripts.erf.test_erf_predictability import fields, prepare_member, rainfall
from scripts.erf.test_erf_regional_storm import REPLAY_ENGINE, input_hashes, simulate
from scripts.erf.test_erf_storm_boundaries import digest
from scripts.erf.test_erf_weather_calibration import (
    NEST_COARSE,
    prepare_continuation,
    regional_peak,
)
from weather.atmosphere.archive import atomic_json
from weather.atmosphere.prepare import CP, G, RD

BASELINE = ROOT / "runs/erf-short-weather-calibration"
PREDICTABILITY = ROOT / "runs/erf-predictability"
# Keep the storm sounding, microphysics, bounds and nest fixed across 3–5 K.
# Only 4 K has no existing checkpoint at the intended trigger strength.
LANES = (
    (
        ("fair-warm", PREDICTABILITY / "fair-warm", 21600, None),
        ("midgard-5k", BASELINE / "midgard-strong-trigger-wsm6", 10800, None),
    ),
    (
        ("midgard-4k", BASELINE / "midgard-wsm6", 10800, 1.0),
        ("midgard-3k", BASELINE / "midgard-wsm6", 10800, None),
    ),
)
ARCHIVES = {
    "Fair control": (ROOT / "runs/erf-fair-six-hour/fair-wsm6", 21600),
    "Benchmark control": (ROOT / "runs/erf-benchmark-three-hour/benchmark-wsm6", 10800),
    "Benchmark +0.10 K": (
        ROOT / "runs/erf-predictability-three-hour/benchmark-warm",
        10800,
    ),
}
LABELS = {
    "fair-warm": "Fair +0.10 K",
    "midgard-3k": "Midgard 3 K",
    "midgard-4k": "Midgard 4 K",
    "midgard-5k": "Midgard 5 K",
}
FIT_METRICS = {"hourly_peak_mm": 0.5, "wet_area_km2": 16, "largest_hourly_core_km2": 16}
PROBE = "Midgard 4 K, steeper lapse"


def verified_provenance(sources):
    provenance = json.loads(REPLAY_ENGINE.with_name("provenance.json").read_bytes())
    for name in ("erf_exec", "midgard_extract"):
        if digest(REPLAY_ENGINE.with_name(name)) != provenance[f"{name}_sha256"]:
            raise ValueError(f"{name} does not match the recorded regional build")
    for source in sources:
        record = json.loads((source / "run.json").read_bytes())
        if record["engine"] != provenance or record["input_hashes"] != input_hashes(
            source
        ):
            raise ValueError(f"Archived engine or inputs changed in {source}")
    return provenance


def run_members(root, cores):
    provenance = verified_provenance(
        {source for lane in LANES for _, source, _, _ in lane}
    )

    def run_lane(lane, core_list):
        mpi_options = ("--map-by", f"pe-list={core_list}:ordered", "--bind-to", "core")
        for name, source, seconds, delta in lane:
            destination = root / name
            if delta is None:
                prepare_continuation(source, destination, seconds)
            else:
                prepare_member(destination, source, delta, seconds)
            simulate(destination, REPLAY_ENGINE, 4, provenance, mpi_options=mpi_options)

    with ThreadPoolExecutor(max_workers=len(LANES)) as pool:
        futures = [
            pool.submit(run_lane, lane, core_list)
            for lane, core_list in zip(LANES, cores)
        ]
        for future in futures:
            future.result()


def steepen_lapse_rate(path):
    surface_pressure_hpa, _, _ = np.loadtxt(path, max_rows=1)
    profile = np.loadtxt(path, skiprows=1)
    height, theta, vapor = profile[:, :3].T
    vapor = vapor / 1000
    virtual_factor = (1 + vapor / 0.622) / (1 + vapor)
    surface_exner = (surface_pressure_hpa / 1000) ** (RD / CP)
    exner = surface_exner - cumulative_trapezoid(
        G / (CP * theta * virtual_factor), height, initial=0
    )
    temperature = theta * exner
    # Increase the lapse rate by 0.8 K/km through the first 2 km, then
    # taper the anomaly to zero from 2 to 4 km. Preserve moisture and wind.
    temperature -= (
        0.0008 * np.minimum(height, 2000) * np.clip((4000 - height) / 2000, 0, 1)
    )
    log_pressure_ratio = -cumulative_trapezoid(
        G / (RD * temperature * virtual_factor), height, initial=0
    )
    pressure = surface_pressure_hpa * np.exp(log_pressure_ratio)
    profile[:, 1] = temperature * (1000 / pressure) ** (RD / CP)
    np.savetxt(
        path,
        profile,
        header=f"{surface_pressure_hpa:.12g} {profile[0, 1]:.12g} {profile[0, 2]:.12g}",
        comments="",
        fmt="%.12g",
    )


def run_lapse_probe(root, core_list):
    source = BASELINE / "midgard-wsm6"
    provenance = verified_provenance((source,))
    destination = root / "midgard-4k-steeper"
    prepare_member(destination, source, 1.0, 10800)
    for name in ("sounding.txt", "inflow.txt"):
        steepen_lapse_rate(destination / name)
    mpi_options = ("--map-by", f"pe-list={core_list}:ordered", "--bind-to", "core")
    simulate(
        destination,
        REPLAY_ENGINE,
        len(core_list.split(",")),
        provenance,
        mpi_options=mpi_options,
    )


def rainfall_metrics(hourly):
    valid = np.isfinite(hourly).all(axis=0)
    if valid.mean() < 0.95:
        raise ValueError(
            f"Only {valid.mean():.1%} of the square has complete rainfall data"
        )
    total = np.where(valid, hourly.sum(axis=0), np.nan)
    largest = 0
    for frame in hourly:
        objects, count = label(valid & (frame >= 5.0))
        if count:
            largest = max(largest, int(np.bincount(objects.ravel())[1:].max()))
    hourly_peaks = hourly[:, valid].max(axis=1)
    return (
        dict(
            valid_fraction=float(valid.mean()),
            hourly_peak_mm=float(hourly_peaks.max()),
            hourly_peaks_mm=hourly_peaks.tolist(),
            total_peak_mm=float(np.nanmax(total)),
            mean_total_mm=float(np.nanmean(total)),
            wet_area_km2=16 * int((total >= 1.0).sum()),
            heavy_area_km2=16 * int((total >= 10.0).sum()),
            largest_hourly_core_km2=16 * largest,
        ),
        total,
    )


def observed_cases(cache):
    cases, maps = {}, {}
    for name, day, hours, centre, event in STORMS:
        row, maps[name] = rainfall_metrics(radar_square(cache, day, hours, centre))
        role = {"Mammendorf": "Holdout", "Fürstenwalde": "Low-rain comparison"}.get(
            name, "Fit"
        )
        cases[name] = dict(
            row,
            role=role,
            date=day,
            end_hours_utc=list(hours),
            centre=centre,
            event=event,
        )
    latitude, longitude, height = lindenberg_station(cache)
    wind = lindenberg_wind(cache, FAIR_DAYS, height)
    mornings = []
    for day in FAIR_DAYS:
        row, _ = rainfall_metrics(
            radar_square(cache, day, FAIR_HOURS, (latitude, longitude))
        )
        mornings.append(
            dict(row, date=day, dry=row["total_peak_mm"] < 1, wind_250m_m_s=wind[day])
        )
    return cases, maps, mornings


def model_case(path, seconds):
    record = json.loads((path / "run.json").read_bytes())
    if "wall_seconds" not in record or input_hashes(path) != record["input_hashes"]:
        raise ValueError(f"The run at {path} is incomplete or its inputs changed")
    extractor = REPLAY_ENGINE.with_name("midgard_extract")
    end_times = np.arange(0, seconds + 1, 3600)
    accum = np.array([rainfall(path, extractor, int(t)) for t in end_times])
    hourly = np.diff(accum, axis=0)
    if hourly.min() < -1e-8:
        raise ValueError(f"A saved rainfall accumulation decreased in {path}")
    row, total = rainfall_metrics(np.maximum(hourly, 0))
    outer_rain, fine_rain = [
        fields(path, extractor, "rain", seconds, level)["precip_total_accum"][0]
        for level in (0, 1)
    ]
    region_rain = regional_peak(outer_rain, fine_rain)["value"]
    regional_volume = (
        16 * (outer_rain.sum() - outer_rain[NEST_COARSE].sum()) + 4 * fine_rain.sum()
    )
    rain_retained = (
        float(16 * total.sum() / regional_volume) if regional_volume > 0 else None
    )
    peak_updraft = 0.0
    for time in range(0, seconds + 1, 900):
        coarse, fine = (fields(path, extractor, "plt", time, level) for level in (0, 1))
        maximum = regional_peak(coarse["z_velocity"], fine["z_velocity"])["value"]
        peak_updraft = max(peak_updraft, maximum)
    wind = np.hypot(fine["x_velocity"][0], fine["y_velocity"][0])
    row.update(
        end_seconds=seconds,
        peak_regional_precipitation_mm=region_rain,
        fraction_regional_rain_in_square=rain_retained,
        peak_sampled_updraft_m_s=peak_updraft,
        final_wind_10_50_90_m_s=np.percentile(wind, [10, 50, 90]).tolist(),
        wall_seconds=record["wall_seconds"],
    )
    return row, total


def compare_members(root):
    cache = root / "observations"
    cases, maps, mornings = observed_cases(cache)
    configs = {
        **ARCHIVES,
        **{
            LABELS[name]: (root / name, seconds)
            for lane in LANES
            for name, _, seconds, _ in lane
        },
    }
    probe = root / "midgard-4k-steeper"
    if probe.is_dir():
        configs[PROBE] = (probe, 10800)
    model_maps, models = {}, {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = pool.map(lambda args: model_case(*args), configs.values())
        for name, (row, total) in zip(configs, results):
            models[name], model_maps[name] = row, total
    fitting = [row for row in cases.values() if row["role"] == "Fit"]
    targets = {
        key: float(np.median([row[key] for row in fitting])) for key in FIT_METRICS
    }

    def discrepancy(row, reference):
        return float(
            np.mean(
                [
                    abs(np.log((row[key] + floor) / (reference[key] + floor)))
                    for key, floor in FIT_METRICS.items()
                ]
            )
        )

    ranking = []
    for name, row in models.items():
        if row["end_seconds"] == 10800:
            row["fit_discrepancy"] = discrepancy(row, targets)
            row["holdout_discrepancy"] = discrepancy(row, cases["Mammendorf"])
        if name in ("Midgard 3 K", "Midgard 4 K", "Midgard 5 K"):
            ranking.append(name)
    ranking.sort(key=lambda name: models[name]["fit_discrepancy"])
    candidates = ranking + ([PROBE] if PROBE in models else [])
    candidate = min(candidates, key=lambda name: models[name]["fit_discrepancy"])
    sources = [
        {"url": url, "sha256": digest(cache / url.rsplit("/", 1)[1])}
        for url in observation_urls()
    ]
    summary = dict(
        earth_storms=cases,
        earth_mornings=mornings,
        observation_files=sources,
        models=models,
        fit_metric_medians=targets,
        midgard_trigger_ranking=ranking,
        calibration_candidate=candidate,
    )
    atomic_json(root / "summary.json", summary)
    write_report(root, summary, maps | model_maps)


def write_report(root, summary, maps):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    observations = summary["earth_storms"]
    models = summary["models"]
    mornings = summary["earth_mornings"]
    dry = [row for row in mornings if row["dry"]]
    observed_wind = [
        row["wind_250m_m_s"] for row in dry if row["wind_250m_m_s"] is not None
    ]
    ranking = summary["midgard_trigger_ranking"]

    palette = ListedColormap(
        ["#f0f3f5", "#c5dae0", "#7aa6bb", "#4a7b9b", "#3e5a89", "#553f7f", "#772965"]
    ).with_extremes(over="#220a40")
    norm = BoundaryNorm([0, 1, 2, 5, 10, 20, 40, 64], palette.N)
    selected = (
        "Ulm",
        "Eschweiler",
        "Bruchsal",
        "Mammendorf",
        "Fürstenwalde",
        "Midgard 3 K",
        "Midgard 4 K",
        "Midgard 5 K",
        PROBE if PROBE in models else "Benchmark +0.10 K",
        "Benchmark control",
    )
    fig, axes = plt.subplots(
        2, 5, figsize=(13.6, 6), sharex=True, sharey=True, layout="constrained"
    )
    edge = np.arange(-64, 65, 4)
    for ax, name in zip(axes.flat, selected):
        mesh = ax.pcolormesh(edge, edge, maps[name], cmap=palette, norm=norm)
        role = "DWD radar" if name in observations else "ERF"
        heading = name.replace(", ", "\n")
        ax.set(
            title=f"{heading}\n{role}",
            aspect="equal",
            xticks=[-50, 0, 50],
            yticks=[-50, 0, 50],
        )
    fig.supxlabel("Distance from square centre (km)")
    fig.colorbar(
        mesh,
        ax=list(axes.flat),
        extend="max",
        label="Three-hour rainfall (mm)",
        shrink=0.8,
    )
    fig.savefig(
        root / "rain-footprints.png",
        dpi=165,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.15,
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.1, 3.2), layout="constrained")
    for i, name in enumerate(("Fair control", "Fair +0.10 K")):
        lo, centre, hi = models[name]["final_wind_10_50_90_m_s"]
        ax.errorbar(
            centre,
            i,
            xerr=[[centre - lo], [hi - centre]],
            fmt="o",
            color="#366481",
            capsize=4,
        )
    ax.scatter(
        observed_wind,
        2 + np.linspace(-0.15, 0.15, len(observed_wind)),
        color="#a55b3d",
        s=28,
    )
    ax.set(
        xlabel="Wind speed near 250 m above ground (m/s)",
        yticks=[0, 1, 2],
        yticklabels=["Fair control", "Fair +0.10 K", "Lindenberg soundings"],
        ylim=(-0.55, 2.55),
        xlim=(0, None),
    )
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(root / "fair-winds.png", dpi=165, facecolor="white")
    plt.close(fig)

    lines = [
        "# Longer ERF ensemble compared with Earth observations",
        "",
        "The six-hour fair control and +0.10 K member share the same background sounding. "
        "Three Midgard storm runs vary the warm bubble across 3, 4 and 5 K and use identical "
        "initial background profiles, heating, boundaries and WSM6 cloud physics. Two "
        "members initialized with the ERF benchmark sounding provide a vigorous-storm comparison.",
        "",
        "## Rainfall on the same spatial and temporal scales",
        "",
        "Each row uses three consecutive one-hour totals over a 128 km square, averaged to "
        "nominal 4 km cells. The model uses area-averaged 2 km values inside the nest and "
        "4 km values outside. Earth uses DWD gauge-adjusted 1 km radar estimates. Wet area "
        "counts cells with at least 1 mm in three hours. The hourly core is the largest "
        "edge-connected patch reaching 5 mm in a single hour. The sample consists of documented "
        "convective episodes with fixed windows around the published event times. The numbers "
        "compare intensity and scale across analogues at different locations.",
        f"[DWD radar files]({RADAR}) · [DWD binary format]({RADAR_FORMAT})",
        "",
        "| Storm | Use | Hourly peaks (mm) | Peak 3 h (mm) | Square mean 3 h (mm) | "
        "Wet area (km²) | Largest hourly core (km²) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in {**observations, **models}.items():
        if row.get("end_seconds") == 21600:
            continue
        if name in observations:
            date = datetime.strptime(row["date"], "%y%m%d").date()
            name = f"[{name}, {date}]({row['event']})"
        hourly_profile = " / ".join(f"{v:.1f}" for v in row["hourly_peaks_mm"])
        lines.append(
            f"| {name} | {row.get('role', 'ERF')} | {hourly_profile} | "
            f"{row['total_peak_mm']:.1f} | {row['mean_total_mm']:.2f} | {row['wet_area_km2']:,} | "
            f"{row['largest_hourly_core_km2']:,} |"
        )
    lines += [
        "",
        "![Three-hour Earth and model rainfall on the same scale](rain-footprints.png)",
        "",
        "## Trigger calibration",
        "",
        "The fit uses the median Earth values from Ulm, Eschweiler and Bruchsal. "
        "The score is the mean absolute log ratio across hourly peak rain, three-hour wet area "
        "and largest hourly core. The ratios use offsets of 0.5 mm and one 4 km cell (16 km²) "
        "to keep scores finite for dry or weak runs. A lower score means a closer match on these "
        "three quantities. The widespread Mammendorf event provides an out-of-sample check. "
        "Fürstenwalde provides a separate low-rain example of severe convection.",
        "",
        "| Midgard trigger | Fit discrepancy | Mammendorf discrepancy |",
        "| --- | ---: | ---: |",
    ]
    for name in ranking:
        row = models[name]
        lines.append(
            f"| {name} | {row['fit_discrepancy']:.3f} | {row['holdout_discrepancy']:.3f} |"
        )
    best = ranking[0]
    holdout = min(ranking, key=lambda name: models[name]["holdout_discrepancy"])
    lines += [
        "",
        f"Among the trigger-only members, {best} had the lowest discrepancy on the fit cases "
        f"and {holdout} was closest to Mammendorf. "
        "The warm bubble represents the trigger in this idealized sounding. The result is a "
        "calibration of these prescribed storms and a comparison with a small Earth sample.",
        "",
    ]
    if PROBE in models:
        row = models[PROBE]
        lines += [
            "The separate lapse-rate member holds the trigger at 4 K and steepens the "
            "lower-atmosphere lapse rate by 0.8 K/km up to 2 km, with a temperature anomaly "
            "that tapers to zero by 4 km. Its fit and holdout discrepancies were "
            f"{row['fit_discrepancy']:.3f} and {row['holdout_discrepancy']:.3f}. The initial "
            "moisture and wind profiles are shared with the regular 4 K member.",
            "",
        ]
    candidate = summary["calibration_candidate"]
    row = models[candidate]
    targets = summary["fit_metric_medians"]
    lines += [
        f"The closest Midgard candidate overall was {candidate}. Its wet footprint covered "
        f"{row['wet_area_km2'] / targets['wet_area_km2']:.0%} of the fit-case median area, and "
        f"its strongest hourly core covered "
        f"{row['largest_hourly_core_km2'] / targets['largest_hourly_core_km2']:.0%} of the fit-case median.",
        "",
    ]
    lines += [
        "| ERF storm | Fraction of regional rain in the comparison square | Peak sampled updraft (m/s) |",
        "| --- | ---: | ---: |",
    ]
    for name, row in models.items():
        if row["end_seconds"] == 10800:
            fraction = row["fraction_regional_rain_in_square"]
            retention = f"{fraction:.1%}" if fraction is not None else "—"
            lines.append(
                f"| {name} | {retention} | {row['peak_sampled_updraft_m_s']:.1f} |"
            )
    lines.append("")
    lines += [
        "## Six-hour fair weather and winds",
        "",
        f"The first 15 mornings of August 2026 supplied {len(dry)} dry six-hour windows near "
        "Lindenberg, with dry defined as less than 1 mm in every 4 km cell. Window ends ran "
        "from 06:50 to 11:50 UTC. The balloon comparison uses nominal 12 UTC IGRA launches on "
        "the dry dates. Wind vectors were interpolated to 250 m above the station where the "
        "surrounding wind readings were within a 400 m pressure-derived height interval.",
        "[NOAA IGRA data and documentation](https://www.ncei.noaa.gov/products/weather-balloon/integrated-global-radiosonde-archive)",
        "",
        "| Fair member | Peak rain in the full model region (mm) | Final wind P10–P90 near 250 m (m/s) | Median (m/s) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in ("Fair control", "Fair +0.10 K"):
        row = models[name]
        lo, centre, hi = row["final_wind_10_50_90_m_s"]
        lines.append(
            f"| {name} | {row['peak_regional_precipitation_mm']:.2f} | {lo:.2f}–{hi:.2f} | {centre:.2f} |"
        )
    if observed_wind:
        lines += [
            "",
            f"The {len(observed_wind)} usable dry-day balloon wind readings ranged "
            f"from {min(observed_wind):.2f} to {max(observed_wind):.2f} m/s, with a median of "
            f"{np.median(observed_wind):.2f} m/s. The model bars show spatial percentiles at the end "
            "of a forecast. The balloon points are individual site observations on different days.",
        ]
    lines += [
        "",
        "![Fair model winds and Earth balloon readings](fair-winds.png)",
        "",
        "[Measurements and source-file checksums](summary.json) · "
        "[Reproduction commands](../../ATMOSPHERE_3D.md#longer-ensemble-and-earth-observations)",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--download-observations", action="store_true")
    modes.add_argument("--report", action="store_true")
    modes.add_argument(
        "--lapse-probe",
        metavar="CORE-LIST",
        help="run the steeper 4 K case on separate cores",
    )
    parser.add_argument("--cores", nargs=2, default=("0,1,2,3", "4,5,6,7"))
    args = parser.parse_args()
    core_groups = [group.split(",") for group in args.cores]
    if (
        any(
            len(group) != 4 or any(not item.isdecimal() for item in group)
            for group in core_groups
        )
        or len({int(cpu) for group in core_groups for cpu in group}) != 8
    ):
        parser.error("Provide two disjoint comma-delimited groups of four CPU core IDs")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.download_observations:
        download_observations(root / "observations")
    elif args.report:
        compare_members(root)
    elif args.lapse_probe:
        probe_cores = args.lapse_probe.split(",")
        if (
            len(probe_cores) < 2
            or any(not item.isdecimal() for item in probe_cores)
            or len({int(cpu) for cpu in probe_cores}) != len(probe_cores)
        ):
            parser.error(
                "The lapse probe requires two or more distinct comma-delimited CPU core IDs"
            )
        run_lapse_probe(root, args.lapse_probe)
    else:
        run_members(root, args.cores)


if __name__ == "__main__":
    main()
