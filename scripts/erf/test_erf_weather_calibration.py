#!/usr/bin/env python3
"""Calibrate fair-weather and mixed-phase storms in the live regional grid."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.erf.calibrate_atmosphere import lateral_sponge_deck
from scripts.erf.test_erf_parent import write_deck
from scripts.erf.test_erf_regional_storm import REPLAY_ENGINE, input_hashes, simulate
from scripts.erf.test_erf_storm_boundaries import digest
from scripts.erf.test_midgard_supercell import stock_settings
from weather.atmosphere.archive import atomic_json
from weather.atmosphere.backend import (
    checkpoint_time,
    completed_native_outputs,
    extract,
)
from weather.atmosphere.config import Atmosphere3DConfig
from weather.atmosphere.prepare import CP, RD, sounding

REGIONAL = ROOT / "runs/erf-regional-storm"
BENCHMARK = ROOT / "runs/midgard-supercell-stages/benchmark-sounding.txt"
CASES = ("fair-wsm6", "midgard-wsm6", "benchmark-wsm6")
STRONG_TRIGGER = "midgard-strong-trigger-wsm6"
PLOT_FIELDS = (
    "density pressure temp theta qv qc qi qrain qsnow qgraup z_velocity z_phys detJ"
)
RAIN_FIELDS = (
    "precip_total_accum precip_rain_accum precip_snow_accum precip_graupel_accum z_surf"
)
LABELS = {
    "midgard-kessler": "Midgard, Kessler",
    "fair-wsm6": "Fair, WSM6",
    "midgard-wsm6": "Midgard, WSM6",
    "benchmark-wsm6": "Benchmark sounding, WSM6",
    STRONG_TRIGGER: "Midgard, 5 K trigger",
}
LOCAL_COARSE = np.s_[16:48, 16:48]
NEST_COARSE = np.s_[28:44, 28:44]
NEST_LOCAL = np.s_[24:56, 24:56]


def regional_peak(coarse, fine):
    coarse = coarse.copy()
    coarse[..., *NEST_COARSE] = -np.inf
    if fine.max() >= coarse.max():
        values, spacing = fine, 2
        x0, y0 = (sl.start * 4 for sl in reversed(NEST_COARSE))
    else:
        values, spacing = coarse, 4
        x0 = y0 = 0
    index = np.unravel_index(values.argmax(), values.shape)
    y = y0 + (int(index[-2]) + 0.5) * spacing
    x = x0 + (int(index[-1]) + 0.5) * spacing
    width = coarse.shape[-1] * 4
    height = coarse.shape[-2] * 4
    return dict(
        value=float(values[index]),
        x_from_regional_centre_km=x - width / 2,
        y_from_regional_centre_km=y - height / 2,
        grid_spacing_km=spacing,
        distance_to_regional_edge_km=min(x, y, width - x, height - y),
    )


def lateral_sponge_weights(settings, det_j):
    # The ideal soundings initialize density to the hydrostatic base density
    # outside the seeded bubble. These experiments damp only the outer grid.
    if (
        settings.get("erf.sponge_type") != "Input_Sponge"
        or settings.get("erf.sounding_type") != "Ideal"
        or float(settings.get("erf.sponge_density", "-1")) >= 0
        or float(settings.get("midgard.pressure_pulse_fraction", "0")) != 0
        or any(
            settings.get(f"erf.use_z{side}_sponge_damping") == "true"
            for side in ("lo", "hi")
        )
    ):
        return None
    _, ny, nx = det_j.shape
    profile = np.zeros((ny, nx))
    for axis, coords in (
        ("x", (np.arange(nx)[None, :] + 0.5) * 4000),
        ("y", (np.arange(ny)[:, None] + 0.5) * 4000),
    ):
        if settings.get(f"erf.use_{axis}lo_sponge_damping") == "true":
            edge = float(settings[f"erf.{axis}lo_sponge_end"])
            profile += np.maximum((edge - coords) / edge, 0) ** 2
        if settings.get(f"erf.use_{axis}hi_sponge_damping") == "true":
            edge = float(settings[f"erf.{axis}hi_sponge_start"])
            width = (nx if axis == "x" else ny) * 4000 - edge
            profile += np.maximum((coords - edge) / width, 0) ** 2
    if profile[NEST_COARSE].any():
        return None
    return float(settings["erf.sponge_strength"]) * profile * det_j * 4000**2 * 500


def prepare_case(case, output, regional, benchmark, seconds):
    source = regional / "native"
    output.mkdir()
    for name in input_hashes(source).keys() - {"inputs"}:
        shutil.copyfile(source / name, output / name)
    settings = stock_settings(source / "inputs")
    settings.update(
        {
            "stop_time": str(seconds),
            "max_step": str(max(int(settings["max_step"]), seconds // 4 + 1)),
            "erf.moisture_model": "WSM6",
            "erf.plot_vars_1": PLOT_FIELDS,
            "erf.plot2d_vars_1": RAIN_FIELDS,
        }
    )
    if case == "fair-wsm6":
        config = Atmosphere3DConfig.from_dict(
            json.loads((regional / "parent/config.json").read_bytes())
        )
        pressure_hpa, theta_k, _ = np.loadtxt(source / "sounding.txt", max_rows=1)
        surface_k = theta_k * (pressure_hpa / 1000) ** (RD / CP)
        profile = sounding(replace(config, sounding="fair"), surface_k)
        np.savetxt(
            output / "sounding.txt",
            profile,
            header=f"{pressure_hpa:.12g} {profile[0, 1]:.12g} {profile[0, 2]:.12g}",
            comments="",
            fmt="%.12g",
        )
        settings["midgard.bubble_k"] = "0"
    elif case == "benchmark-wsm6":
        shutil.copyfile(benchmark, output / "sounding.txt")
    elif case == STRONG_TRIGGER:
        settings["midgard.bubble_k"] = "5"
    if case in ("fair-wsm6", "benchmark-wsm6"):
        shutil.copyfile(output / "sounding.txt", output / "inflow.txt")
        settings.update(lateral_sponge_deck(output, 256000, 0.003, width_m=24000))
    write_deck(output / "inputs", settings)


def prepare_continuation(source, output, seconds):
    _, completed = completed_native_outputs(source / "engine.log")
    previous = source / "continuation.json"
    if previous.is_file():
        completed.add(json.loads(previous.read_bytes())["checkpoint_name"])
    checkpoints = [
        source / name for name in completed if (source / name / "Header").is_file()
    ]
    if not checkpoints:
        raise ValueError(f"{source.name} has no completed checkpoint")
    checkpoint = max(checkpoints, key=checkpoint_time)
    start = checkpoint_time(checkpoint)
    if start >= seconds:
        raise ValueError(
            f"End time must be after the saved checkpoint at {start:g} seconds"
        )

    output.mkdir()
    for name in input_hashes(source).keys() - {"inputs"}:
        shutil.copyfile(source / name, output / name)
    shutil.copytree(checkpoint, output / checkpoint.name)
    settings = stock_settings(source / "inputs")
    settings.update(
        {
            "erf.restart": checkpoint.name,
            "stop_time": str(seconds),
            "max_step": str(max(int(settings["max_step"]), seconds // 4 + 1)),
        }
    )
    write_deck(output / "inputs", settings)
    for prefix in ("plt", "rain"):
        for frame in sorted(source.glob(prefix + "[0-9]*")):
            step = frame.name.removeprefix(prefix)
            if (
                step.isdigit()
                and 4 * int(step) <= start
                and (frame / "job_info").is_file()
            ):
                (output / frame.name).symlink_to(
                    os.path.relpath(frame.resolve(), output), target_is_directory=True
                )
    for name in ("mass_fluxes.csv", "boundary_fluxes.csv"):
        lines = (source / name).read_text().splitlines(keepends=True)
        # Restart records its initial boundary sample. The mass flux begins
        # on the following step, so keep the old mass total at the checkpoint.
        last_time = start if name == "mass_fluxes.csv" else np.nextafter(start, -np.inf)
        kept = [line for line in lines[1:] if float(line.split(",", 1)[0]) <= last_time]
        (output / name).write_text("".join([lines[0], *kept]))
    atomic_json(
        output / "continuation.json",
        dict(
            source=str(source),
            checkpoint_name=checkpoint.name,
            restart_seconds=start,
            duration_seconds=seconds,
        ),
    )


def measure(path, engine, seconds):
    extractor = engine.with_name("midgard_extract")

    def fields(prefix, time, level):
        plot = path / f"{prefix}{time // 4:05d}"
        if not (plot / "job_info").is_file():
            raise ValueError(f"{path.name} has no completed {plot.name}")
        model_time, result = extract(
            plot,
            extractor,
            level=level,
            index_origin=[56, 56, 0] if level == 1 else [0, 0, 0],
        )
        if model_time != time or not all(np.isfinite(a).all() for a in result.values()):
            raise ValueError(f"Bad fields at {time:g} seconds in {path.name}")
        return result

    terrain = fields("rain", 0, 1)["z_surf"][0]
    coarse_outside = np.ones((32, 32), dtype=bool)
    coarse_outside[12:28, 12:28] = False
    settings = stock_settings(path / "inputs")
    volume_series = []
    for time in range(0, seconds + 1, 300):
        outer, fine = (fields("plt", time, level) for level in (0, 1))
        if time == 0:
            base_density = outer["density"]
            sponge_weights = lateral_sponge_weights(settings, outer["detJ"])
        coarse_mass = outer["density"] * outer["detJ"] * 4000**2 * 500
        fine_mass = fine["density"] * fine["detJ"] * 2000**2 * 500
        correction = float(fine_mass.sum() - coarse_mass[:, *NEST_COARSE].sum())
        local_updraft = max(
            float(fine["z_velocity"].max()),
            float(outer["z_velocity"][:, *LOCAL_COARSE][:, coarse_outside].max()),
        )
        winds = np.hypot(fine["x_velocity"][0], fine["y_velocity"][0])
        frame = dict(
            seconds=time,
            local_dry_mass_kg=float(coarse_mass[:, *LOCAL_COARSE].sum()) + correction,
            regional_dry_mass_kg=float(coarse_mass.sum()) + correction,
            peak_local_updraft_m_s=local_updraft,
            peak_nest_updraft_m_s=float(fine["z_velocity"].max()),
            regional_peak_updraft=regional_peak(
                outer["z_velocity"], fine["z_velocity"]
            ),
            fine_lowest_pressure_hpa=float(fine["pressure"][0].mean() / 100),
            fine_lowest_wind_m_s=np.percentile(winds, [10, 50, 90, 99]).tolist(),
            fine_lowest_height_agl_m=float((fine["z_phys"][0] - terrain).mean()),
            fine_peak_cloud_water_g_kg=float(1000 * fine["qc"].max()),
        )
        if sponge_weights is not None:
            frame["sponge_dry_mass_rate_kg_s"] = float(
                np.sum(sponge_weights * (base_density - outer["density"]))
            )
        if "qi" in fine:
            frozen = fine["qi"] + fine["qsnow"] + fine["qgraup"]
            mixed = (fine["temp"] < 273.15) & (fine["qc"] >= 1e-5) & (frozen >= 1e-5)
            frame.update(
                peak_nest_frozen_water_g_kg=float(1000 * frozen.max()),
                peak_nest_graupel_g_kg=float(1000 * fine["qgraup"].max()),
                peak_nest_mixed_phase_updraft_m_s=float(
                    np.where(mixed, fine["z_velocity"], 0).max()
                ),
            )
        volume_series.append(frame)

    rain_series = []
    previous_rain = None
    for time in range(0, seconds + 1, 600):
        outer, fine = (fields("rain", time, level) for level in (0, 1))
        coarse_rain, fine_rain = (
            level["precip_total_accum"][0] for level in (outer, fine)
        )
        rain = coarse_rain[LOCAL_COARSE].repeat(2, 0).repeat(2, 1)
        rain[NEST_LOCAL] = fine_rain
        frozen_fallout = None
        if "precip_snow_accum" in fine:
            frozen_fallout = float(
                (fine["precip_snow_accum"] + fine["precip_graupel_accum"]).max()
            )
        frame = dict(
            seconds=time,
            peak_local_rain_mm=float(rain.max()),
            peak_fine_rain_mm=float(fine_rain.max()),
            peak_regional_precipitation_mm=regional_peak(coarse_rain, fine_rain)[
                "value"
            ],
            local_wet_area_km2=4 * int((rain >= 0.1).sum()),
            peak_frozen_fallout_in_fine_mm=frozen_fallout,
        )
        if previous_rain is not None:
            frame["regional_peak_10min_precipitation"] = regional_peak(
                coarse_rain - previous_rain[0], fine_rain - previous_rain[1]
            )
        rain_series.append(frame)
        previous_rain = coarse_rain, fine_rain

    first, last = volume_series[0], volume_series[-1]
    flux = np.loadtxt(path / "mass_fluxes.csv", delimiter=",", skiprows=1, ndmin=2)
    flux = flux[flux[:, 0] <= seconds]
    if (
        not len(flux)
        or flux[-1, 0] != seconds
        or not np.allclose(flux[:, 0], flux[:, 1].cumsum())
    ):
        raise ValueError(f"{path.name} has an incomplete regional dry-air flux record")
    regional_mass_change = last["regional_dry_mass_kg"] - first["regional_dry_mass_kg"]
    net_export = float(flux[:, 2].sum())
    residual = regional_mass_change + net_export
    initial_mass = first["regional_dry_mass_kg"]
    sponge_metrics = {}
    if "sponge_dry_mass_rate_kg_s" in first:
        sponge_mass = np.trapezoid(
            [f["sponge_dry_mass_rate_kg_s"] for f in volume_series],
            [f["seconds"] for f in volume_series],
        )
        sponge_metrics = dict(
            estimated_sponge_mass_change_pct=float(100 * sponge_mass / initial_mass),
            estimated_regional_mass_residual_after_sponge_pct=float(
                100 * (residual - sponge_mass) / initial_mass
            ),
        )
    optional_peaks = {
        "peak_fine_mixed_phase_updraft_m_s": "peak_nest_mixed_phase_updraft_m_s",
        "peak_fine_frozen_water_g_kg": "peak_nest_frozen_water_g_kg",
        "peak_fine_graupel_g_kg": "peak_nest_graupel_g_kg",
    }
    return (
        dict(
            path=str(path),
            local_mass_change_pct=100
            * (last["local_dry_mass_kg"] / first["local_dry_mass_kg"] - 1),
            regional_mass_change_pct=100
            * regional_mass_change
            / first["regional_dry_mass_kg"],
            regional_dry_mass_export_pct=100
            * net_export
            / first["regional_dry_mass_kg"],
            regional_mass_residual_pct=100 * residual / initial_mass,
            lowest_layer_pressure_change_hpa=last["fine_lowest_pressure_hpa"]
            - first["fine_lowest_pressure_hpa"],
            peak_local_updraft_m_s=max(
                f["peak_local_updraft_m_s"] for f in volume_series
            ),
            peak_nest_updraft_m_s=max(
                f["peak_nest_updraft_m_s"] for f in volume_series
            ),
            peak_fine_cloud_water_g_kg=max(
                f["fine_peak_cloud_water_g_kg"] for f in volume_series
            ),
            volumes=volume_series,
            rain=rain_series,
            **sponge_metrics,
            **{
                name: max((f[field] for f in volume_series if field in f), default=None)
                for name, field in optional_peaks.items()
            },
        ),
        rain,
    )


def build_report(root, regional, engine, seconds, cases):
    paths = {case: root / case for case in cases}
    if seconds <= 3600:
        paths = {"midgard-kessler": regional / "native", **paths}
    with ThreadPoolExecutor(max_workers=min(len(paths), 4)) as pool:
        results = list(pool.map(lambda p: measure(p, engine, seconds), paths.values()))
    metrics = {case: result[0] for case, result in zip(paths, results)}
    sensitivity = None
    sensitivity_path = root / STRONG_TRIGGER
    if (
        "midgard-wsm6" in metrics
        and STRONG_TRIGGER not in metrics
        and sensitivity_path.is_dir()
    ):
        common_end = int(stock_settings(sensitivity_path / "inputs")["stop_time"])
        completed = json.loads((sensitivity_path / "run.json").read_bytes())
        if common_end <= seconds and "wall_seconds" in completed:
            stronger, _ = measure(sensitivity_path, engine, common_end)
            sensitivity = dict(seconds=common_end, stronger=stronger)
    atomic_json(
        root / "summary.json",
        dict(seconds=seconds, cases=metrics, trigger_sensitivity=sensitivity),
    )
    write_report(
        root,
        seconds,
        metrics,
        dict(zip(paths, [result[1] for result in results])),
        sensitivity,
    )


def write_report(root, seconds, metrics, maps, sensitivity):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Rectangle

    colors = ("#687c8c", "#468089", "#b06343", "#615390", "#9d7844")
    long_run = seconds > 3600
    if long_run:
        fig, ((rain_ax, rate_ax), (up_ax, wind_ax)) = plt.subplots(
            2, 2, figsize=(10.5, 6.4), layout="constrained"
        )
        rate_ax.set(
            title="Regional peak in each 10 minutes", ylabel="Water equivalent (mm)"
        )
    else:
        fig, (rain_ax, up_ax, wind_ax) = plt.subplots(
            1, 3, figsize=(13.2, 4), layout="constrained"
        )
    for (case, row), color in zip(metrics.items(), colors):
        rain_ax.plot(
            [f["seconds"] / 60 for f in row["rain"]],
            [f["peak_local_rain_mm"] for f in row["rain"]],
            color=color,
            marker="o",
            markersize=3,
            label=LABELS[case],
        )
        up_ax.plot(
            [f["seconds"] / 60 for f in row["volumes"]],
            [f["peak_local_updraft_m_s"] for f in row["volumes"]],
            color=color,
            marker="o",
            markersize=3,
        )
        volumes = row["volumes"]
        if long_run:
            rate_ax.plot(
                [f["seconds"] / 60 for f in row["rain"][1:]],
                [
                    f["regional_peak_10min_precipitation"]["value"]
                    for f in row["rain"][1:]
                ],
                color=color,
            )
            up_ax.plot(
                [f["seconds"] / 60 for f in volumes],
                [f["regional_peak_updraft"]["value"] for f in volumes],
                color=color,
                linestyle="--",
            )
        wind = np.array([f["fine_lowest_wind_m_s"] for f in volumes])
        times = [f["seconds"] / 60 for f in volumes]
        wind_ax.fill_between(times, wind[:, 0], wind[:, 2], color=color, alpha=0.14)
        wind_ax.plot(times, wind[:, 1], color=color, marker="o", markersize=3)
    rain_ax.set(title="Peak accumulated precipitation", ylabel="Water equivalent (mm)")
    up_ax.set(
        title=(
            "Strongest updraft · region dashed"
            if long_run
            else "Strongest saved updraft"
        ),
        ylabel="Vertical wind (m/s)",
    )
    wind_ax.set(
        title="Wind at about 250 m above ground", ylabel="Horizontal wind (m/s)"
    )
    rain_ax.legend(frameon=False, loc="upper left", fontsize=8)
    for ax in fig.axes:
        ax.set(xlabel="Simulated time (minutes)", xlim=(0, seconds / 60))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "weather-evolution.png", dpi=165, facecolor="white")
    plt.close(fig)

    count = len(maps)
    fig, axes = plt.subplots(
        1,
        count,
        figsize=(3.3 * count, 4.0),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    bounds = [0, 0.1, 1, 2, 4, 8, 16, 32, 64]
    palette = ListedColormap(
        [
            "#f1f3f5",
            "#c5e1e4",
            "#8dbdcb",
            "#5a9bb5",
            "#4775a4",
            "#48518d",
            "#3b316e",
            "#291b4e",
        ]
    ).with_extremes(over="#100725")
    normal = BoundaryNorm(bounds, palette.N)
    grid = np.linspace(-64, 64, 65)
    for ax, (case, rain) in zip(axes.flat, maps.items()):
        artist = ax.pcolormesh(grid, grid, rain, cmap=palette, norm=normal)
        ax.add_patch(
            Rectangle((-16, -16), 64, 64, fill=False, ls="--", lw=1, ec="#273b4b")
        )
        ax.set(title=LABELS[case], aspect="equal")
        ax.set_xticks([-64, -32, 0, 32, 64])
    axes[0, 0].set_ylabel("North of domain centre (km)")
    fig.supxlabel("East of domain centre (km)")
    fig.colorbar(
        artist,
        ax=list(axes.flat),
        orientation="horizontal",
        ticks=bounds,
        shrink=0.78,
        extend="max",
        label="Accumulated precipitation (mm)",
    )
    fig.savefig(root / "rain-comparison.png", dpi=165, facecolor="white")
    plt.close(fig)

    descriptions = {
        "fair-wsm6": "The fair control used a drier, slower-wind profile with no warm bubble.",
        "midgard-wsm6": "The Midgard sounding used a 3 K warm bubble.",
        "benchmark-wsm6": "The benchmark used a 3 K warm bubble and the sounding sampled "
        "from the published ERF supercell run. Its wind profile set the reference for regional relaxation.",
    }
    lines = [
        "# Regional fair-weather and mixed-phase calibration",
        "",
        f"This comparison covers the first {seconds / 60:g} simulated minutes in the 256 km live "
        "regional layout with a 64 km shifted nest, prescribed summer heating, a slip-wall "
        "lid and regional damping.",
        *(descriptions[case] for case in metrics if case in descriptions),
        "",
        "| Run | Peak precipitation in local 128 km (mm) | Peak in 2 km nest (mm) | "
        "Peak local updraft (m/s) | Peak frozen water in nest (g/kg) | "
        "Local dry-air mass change (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case, row in metrics.items():
        rain = row["rain"][-1]
        frozen = row["peak_fine_frozen_water_g_kg"]
        ice = f"{frozen:.3f}" if frozen is not None else "—"
        lines.append(
            f"| {LABELS[case]} | {rain['peak_local_rain_mm']:.2f} | "
            f"{rain['peak_fine_rain_mm']:.2f} | {row['peak_local_updraft_m_s']:.2f} | "
            f"{ice} | {row['local_mass_change_pct']:+.3f} |"
        )
    if "fair-wsm6" in metrics:
        fair = metrics["fair-wsm6"]
        lines += [
            "",
            f"The fair control reached {fair['rain'][-1]['peak_regional_precipitation_mm']:.3f} mm "
            f"peak precipitation anywhere in the 256 km region. Regional dry-air mass "
            f"changed by {fair['regional_mass_change_pct']:+.3f}%.",
        ]
    lines += [
        "",
        "Local peaks use the fine grid within the nest and the 4 km grid elsewhere "
        "in the shared 128 km square. Frozen water is the sum of cloud ice, snow and "
        "graupel. The mixed-phase updraft diagnostic samples subfreezing fine cells "
        "with at least 0.01 g/kg of both cloud liquid and frozen water. The measurements "
        "include graupel and mixed-phase updraft maxima. WSM6 provides bulk ice species. "
        "The test measures convection and precipitation.",
        "",
        "![Evolution of accumulated precipitation, updrafts and winds](weather-evolution.png)",
        "",
        "![Rainfall in the shared region, with the fine nest outlined](rain-comparison.png)",
        "",
        "## Wind and pressure",
        "",
        "| Run | Final median wind (m/s) | Final spatial P10–P90 (m/s) | "
        "Final spatial P99 (m/s) | Mean pressure change (hPa) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for case, row in metrics.items():
        p10, median, p90, p99 = row["volumes"][-1]["fine_lowest_wind_m_s"]
        lines.append(
            f"| {LABELS[case]} | {median:.2f} | {p10:.2f}–{p90:.2f} | "
            f"{p99:.2f} | {row['lowest_layer_pressure_change_hpa']:+.2f} |"
        )
    lines += [
        "",
        "Wind and pressure use the lowest fine-grid layer, about 250 m above the ground. "
        "The wind curve shows the median and its shading covers the middle 80% of "
        "saved cells. Surface winds and gusts need their own validation.",
        "",
    ]
    if sensitivity is not None:
        common_end = sensitivity["seconds"]
        lines += [
            "## Trigger strength",
            "",
            f"A separate Midgard WSM6 run raised the initial warm bubble to 5 K. "
            f"The comparison uses the first {common_end / 60:g} minutes and keeps the "
            "background sounding, grid and physics fixed.",
            "",
            "| Warm bubble | Peak local precipitation (mm) | Peak local updraft (m/s) | "
            "Peak frozen water in nest (g/kg) |",
            "| --- | ---: | ---: | ---: |",
        ]
        for amplitude, sample in (
            (3, metrics["midgard-wsm6"]),
            (5, sensitivity["stronger"]),
        ):
            volumes = [f for f in sample["volumes"] if f["seconds"] <= common_end]
            rain = next(
                f["peak_local_rain_mm"]
                for f in sample["rain"]
                if f["seconds"] == common_end
            )
            peak_w = max(frame["peak_local_updraft_m_s"] for frame in volumes)
            ice = max(frame["peak_nest_frozen_water_g_kg"] for frame in volumes)
            lines.append(f"| {amplitude} K | {rain:.2f} | {peak_w:.2f} | {ice:.3f} |")
        lines.append("")
    if long_run:
        lines += [
            "## Regional evolution",
            "",
            "The rain time series shows the largest ten-minute accumulation anywhere in the "
            "region. Regional diagnostics use fine cells within the nest and coarse cells "
            "outside it. Peak locations in the data are relative to the regional centre.",
            "",
            "| Run | Final regional rain maximum (mm) | Strongest regional updraft (m/s) | "
            "Final regional dry-air mass change (%) | Mass residual after face flux (%) | "
            "Estimated sponge contribution (%) | Residual after sponge estimate (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for case, row in metrics.items():
            updraft = max(
                frame["regional_peak_updraft"]["value"] for frame in row["volumes"]
            )
            sponge, adjusted = (
                f"{row[key]:+.3f}" if key in row else "—"
                for key in (
                    "estimated_sponge_mass_change_pct",
                    "estimated_regional_mass_residual_after_sponge_pct",
                )
            )
            lines.append(
                f"| {LABELS[case]} | {row['rain'][-1]['peak_regional_precipitation_mm']:.2f} | "
                f"{updraft:.2f} | {row['regional_mass_change_pct']:+.3f} | "
                f"{row['regional_mass_residual_pct']:+.3f} | {sponge} | {adjusted} |"
            )
        lines += [
            "",
            "The outer sponge relaxes density toward the base sounding and can add or remove "
            "dry air. Its contribution is estimated by integrating the relaxation computed "
            "at each five-minute volume save.",
            "",
        ]
    if (root / "fair-restart-check/verification.json").is_file():
        lines += [
            "The fair control restarted from minute 30 on one MPI rank after running "
            "on four. All checked coarse and fine fields matched the uninterrupted "
            "run bit for bit. [Checkpoint comparison](fair-restart-check/verification.json)",
            "",
        ]
    lines.append(
        "[Time series and mixed-phase diagnostics](summary.json) · "
        "[Reproduction and longer-run commands](../../ATMOSPHERE_3D.md#short-weather-calibration)"
    )
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regional", type=Path, default=REGIONAL)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--engine-path", type=Path, default=REPLAY_ENGINE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=(*CASES, STRONG_TRIGGER))
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--continue-from",
        type=Path,
        help="restart a saved case into a new output directory",
    )
    parser.add_argument(
        "--report", action="store_true", help="summarize completed runs"
    )
    args = parser.parse_args()
    if min(args.ranks, args.jobs, args.seconds) < 1 or args.seconds % 600:
        parser.error("Use positive ranks and jobs and a duration in 600-second steps")
    engine, root = args.engine_path.resolve(), args.output.resolve()
    regional = args.regional.resolve()
    source = regional / "native"
    archived = json.loads((source / "run.json").read_bytes())
    provenance = json.loads(engine.with_name("provenance.json").read_bytes())
    if provenance != archived["engine"] or any(
        digest(engine.with_name(name)) != provenance[f"{name}_sha256"]
        for name in ("erf_exec", "midgard_extract")
    ):
        parser.error("Use the engine and extractor from the live regional run")
    if input_hashes(source) != archived["input_hashes"]:
        parser.error("The live regional inputs differ from their archived checksums")
    root.mkdir(parents=True, exist_ok=True)
    cases = tuple(dict.fromkeys(args.case or CASES))
    if args.report:
        build_report(root, regional, engine, args.seconds, cases)
        return
    if args.continue_from:
        previous = args.continue_from.resolve()
        run = json.loads((previous / "run.json").read_bytes())
        case = run["case"]
        if case not in (*CASES, STRONG_TRIGGER) or (args.case and cases != (case,)):
            parser.error("Choose the same weather case as the saved run")
        if run["engine"] != provenance or run["input_hashes"] != input_hashes(previous):
            parser.error(
                "Use exactly the recorded engine and inputs when continuing a case"
            )
        output = root / case
        prepare_continuation(previous, output, args.seconds)
        simulate(output, engine, args.ranks, provenance)
        return

    def run(case):
        output = root / case
        prepare_case(case, output, regional, args.benchmark.resolve(), args.seconds)
        simulate(output, engine, args.ranks, provenance)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run, cases))


if __name__ == "__main__":
    main()
