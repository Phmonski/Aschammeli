#!/usr/bin/env python3
"""Vary the model lid damping and nest footprint in the Midgard storm case."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.erf.calibrate_atmosphere import lateral_sponge_deck
from scripts.erf.test_erf_parent import run_command, write_deck
from scripts.erf.test_midgard_supercell import stock_settings
from weather.atmosphere.archive import atomic_json
from weather.atmosphere.backend import extract

# These are inclusive parent indices. The parent cells are 4 km wide.
FOOTPRINTS = {
    "centered": ((8, 8), (23, 23)),
    "shifted": ((12, 12), (27, 27)),
    "extended": ((8, 8), (27, 27)),
    "shifted-no-trigger": ((12, 12), (27, 27)),
    "shifted-lateral-sponge": ((12, 12), (27, 27)),
    "shifted-gentler-lid": ((12, 12), (27, 27)),
    "shifted-pressure-anchor": ((12, 12), (27, 27)),
}
REFERENCE = ROOT / "runs/midgard-supercell-stages/sounding-check/midgard-sounding"
ENGINE = ROOT / "build/erf-supercell-stages-fixed/bin/erf_exec"
RAYLEIGH = {
    "erf.rayleigh_zdamp": "6000",
    "erf.rayleigh_dampcoef": "0.02",
    **{f"erf.rayleigh_damp_{var}": "true" for var in "UVWT"},
}
LABELS = {
    "reference": "Centered, undamped",
    "centered": "Centered, damped",
    "shifted": "Shifted, damped",
    "extended": "Extended, damped",
    "shifted-no-trigger": "Shifted, no warm bubble",
    "shifted-lateral-sponge": "Shifted, lateral sponge",
    "shifted-gentler-lid": "Shifted, gentler lid damping",
    "shifted-pressure-anchor": "Shifted, pressure anchor",
}
PARENT_DX_KM, FINE_DX_KM = 4, 2
HALF_WIDTH_KM = 64
SAMPLE_TIMES = range(0, 3601, 600)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run_case(root, reference, engine, case, original, provenance):
    output = root / case
    output.mkdir()
    for name in sorted(original["input_hashes"].keys() - {"inputs"}):
        shutil.copyfile(reference / name, output / name)
    low, high = FOOTPRINTS[case]
    changed = {
        **RAYLEIGH,
        "erf.plot_per_1": "300",
        "erf.local.in_box_lo_indices_crse": " ".join(map(str, low)),
        "erf.local.in_box_hi_indices_crse": " ".join(map(str, high)),
    }
    if case == "shifted-no-trigger":
        changed["midgard.bubble_k"] = "0"
    if case == "shifted-gentler-lid":
        changed["erf.rayleigh_dampcoef"] = "0.003"
    if case == "shifted-pressure-anchor":
        changed["midgard.sounding_boundary"] = "true"
        changed.update(
            {f"{face}.type": "Outflow" for face in ("xlo", "xhi", "ylo", "yhi")}
        )
    if case == "shifted-lateral-sponge":
        changed.update(lateral_sponge_deck(output, 2 * HALF_WIDTH_KM * 1000, 0.003))
    inputs = stock_settings(reference / "inputs")
    write_deck(output / "inputs", {**inputs, **changed})
    command = [str(engine), "inputs"]
    metadata = dict(
        case=case,
        reference=str(reference),
        command=command,
        engine=provenance,
        changed_inputs={
            key: value for key, value in changed.items() if inputs.get(key) != value
        },
        input_hashes={
            path.name: digest(path)
            for path in output.iterdir()
            if path.name == "inputs" or path.suffix == ".txt"
        },
    )
    atomic_json(output / "run.json", metadata)
    start = monotonic()
    run_command(command, output)
    metadata["wall_seconds"] = monotonic() - start
    atomic_json(output / "run.json", metadata)
    print(f"Finished {case} in {metadata['wall_seconds']:.1f} seconds", flush=True)


def compare_case(path, engine, case, *, padding_km=0):
    low, high = FOOTPRINTS["centered" if case == "reference" else case]
    padding = padding_km // PARENT_DX_KM
    parent_box = tuple(slice(low[d], high[d] + 1) for d in (1, 0))
    fine_box = tuple(slice(2 * low[d], 2 * (high[d] + 1)) for d in (1, 0))
    fine_origin = [2 * (low[0] + padding), 2 * (low[1] + padding), 0]
    limits = [
        low[0] * PARENT_DX_KM - HALF_WIDTH_KM,
        (high[0] + 1) * PARENT_DX_KM - HALF_WIDTH_KM,
        low[1] * PARENT_DX_KM - HALF_WIDTH_KM,
        (high[1] + 1) * PARENT_DX_KM - HALF_WIDTH_KM,
    ]
    extract_exe = engine.with_name("midgard_extract")

    def fields(prefix, seconds, level):
        name = f"{prefix}{seconds // 4:05d}"
        # Native anisotropic AMR writes job_info after its data and can omit
        # the 3D plot filename from the engine log.
        if not (path / name / "job_info").is_file():
            raise ValueError(f"{path.name} has no completed {name}")
        time, values = extract(
            path / name,
            extract_exe,
            level=level,
            index_origin=fine_origin if level == 1 else [0, 0, 0],
        )
        if time != seconds or not all(np.isfinite(a).all() for a in values.values()):
            raise ValueError(f"Invalid {path.name}/{name} at level {level}")
        if level == 0 and padding:
            values = {
                name: array[:, padding:-padding, padding:-padding]
                for name, array in values.items()
            }
        return values

    parent_rain = fields("rain", 3600, 0)["precip_total_accum"][0]
    fine_rain = fields("rain", 3600, 1)["precip_total_accum"][0]
    # Repeat coarse values over their four fine-sized areas, then replace the
    # covered cells with the fine solution. This preserves area-weighted sums.
    rain = parent_rain.repeat(2, axis=0).repeat(2, axis=1)
    if rain[fine_box].shape != fine_rain.shape:
        raise ValueError(f"{path.name} has an unexpected refinement footprint")
    rain[fine_box] = fine_rain
    outer_band = np.ones(rain.shape, dtype=bool)
    outer_band[4:-4, 4:-4] = False
    coarse_interior = np.zeros(parent_rain.shape, dtype=bool)
    coarse_interior[2:-2, 2:-2] = True
    coarse_interior[parent_box] = False
    lid_edge = np.ones(parent_rain.shape, dtype=bool)
    lid_edge[1:-1, 1:-1] = False
    flux = None
    if not padding:
        flux = np.loadtxt(path / "mass_fluxes.csv", delimiter=",", skiprows=1, ndmin=2)
        if not np.allclose(flux[:, 0], flux[:, 1].cumsum()) or flux[-1, 0] != 3600:
            raise ValueError(f"{path.name} has an incomplete mass export record")

    py, px = np.unravel_index(fine_rain.argmax(), fine_rain.shape)
    peak_x = limits[0] + FINE_DX_KM * (px + 0.5)
    peak_y = limits[2] + FINE_DX_KM * (py + 0.5)
    peak_margin = min(
        peak_x - limits[0],
        limits[1] - peak_x,
        peak_y - limits[2],
        limits[3] - peak_y,
    )
    series = []
    for seconds in SAMPLE_TIMES:
        outer = fields("plt", seconds, 0)
        inner = fields("plt", seconds, 1)
        dz = 24000 / inner["density"].shape[0]
        coarse_mass = outer["density"] * outer["detJ"] * (PARENT_DX_KM * 1000) ** 2 * dz
        fine_mass = inner["density"] * inner["detJ"] * (FINE_DX_KM * 1000) ** 2 * dz
        dry_mass = (
            coarse_mass.sum()
            - coarse_mass[(slice(None), *parent_box)].sum()
            + fine_mass.sum()
        )
        dry_export = (
            float(flux[flux[:, 0] <= seconds, 2].sum()) if flux is not None else None
        )
        lid_wind = np.array([outer[f"{axis}_velocity"][-1][lid_edge] for axis in "xy"])
        lid_pressure = outer["pressure"][-1][lid_edge]
        if seconds == 0:
            initial_lid_wind = lid_wind
            initial_lid_pressure = lid_pressure
        # Compare the same physical interior on all layouts. The covered
        # parent cells are excluded so an updraft is counted at one resolution.
        coarse_w = np.where(coarse_interior, outer["z_velocity"], -np.inf)
        fine_w = inner["z_velocity"]
        if fine_w.max() >= coarse_w.max():
            w, x0, y0, dx, in_nest = fine_w, limits[0], limits[2], FINE_DX_KM, True
        else:
            w, x0, y0, dx, in_nest = (
                coarse_w,
                -HALF_WIDTH_KM,
                -HALF_WIDTH_KM,
                PARENT_DX_KM,
                False,
            )
        _, y, x = np.unravel_index(w.argmax(), w.shape)
        series.append(
            dict(
                seconds=seconds,
                peak_interior_updraft_m_s=float(w.max()),
                peak_updraft_xy_km=[x0 + dx * (x + 0.5), y0 + dx * (y + 0.5)],
                peak_updraft_in_nest=in_nest,
                upper_edge_wind_change_m_s=float(
                    np.linalg.norm(lid_wind - initial_lid_wind, axis=0).max()
                ),
                upper_edge_pressure_change_hpa=float(
                    np.abs(lid_pressure - initial_lid_pressure).max() / 100
                ),
                dry_air_mass_kg=float(dry_mass),
                outer_dry_air_export_kg=dry_export,
            )
        )

    total = rain.sum()
    initial_mass = series[0]["dry_air_mass_kg"]
    mass_change = (series[-1]["dry_air_mass_kg"] - initial_mass) / initial_mass
    final_export = series[-1]["outer_dry_air_export_kg"]
    net_export = final_export / initial_mass if final_export is not None else None
    metrics = dict(
        case=case,
        path=str(path),
        fine_bounds_km=limits,
        fine_cells=int(fine_w.size),
        peak_fine_rain_mm=float(fine_rain.max()),
        peak_fine_rain_xy_km=[peak_x, peak_y] if fine_rain.max() else None,
        peak_fine_rain_margin_km=float(peak_margin) if fine_rain.max() else None,
        peak_original_64_km_rain_mm=float(rain[16:48, 16:48].max()),
        peak_original_32_km_rain_mm=float(rain[24:40, 24:40].max()),
        mean_domain_rain_mm=float(rain.mean()),
        peak_outer_8_km_rain_mm=float(rain[outer_band].max()),
        outer_8_km_share_pct=(
            float(100 * rain[outer_band].sum() / total) if total else 0.0
        ),
        fine_rain_share_pct=float(100 * fine_rain.sum() / total) if total else 0.0,
        peak_updraft_m_s=max(frame["peak_interior_updraft_m_s"] for frame in series),
        dry_air_mass_change_pct=100 * mass_change,
        net_outer_dry_air_export_pct=(
            100 * net_export if net_export is not None else None
        ),
        dry_air_mass_residual_pct=(
            100 * (mass_change + net_export) if net_export is not None else None
        ),
        series=series,
    )
    return metrics, rain


def report(root, reference, engine, jobs):
    cases = [("reference", reference)]
    anchor_failures = []
    for name in (*FOOTPRINTS, "diagnostic-open-with-pressure-anchor"):
        directory = root / name
        if not directory.is_dir():
            continue
        if name.endswith("pressure-anchor") and (directory / "Backtrace.0").is_file():
            inputs = stock_settings(directory / "inputs")
            anchor_failures.append(
                {
                    "path": str(directory),
                    "lateral_boundary": inputs["xlo.type"],
                    "backtrace": "Backtrace.0",
                }
            )
        else:
            cases.append((name, directory))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(
            pool.map(lambda item: compare_case(item[1], engine, item[0]), cases)
        )
    metrics, rainfall = zip(*results)
    atomic_json(
        root / "summary.json",
        dict(cases=metrics, pressure_anchor_failures=anchor_failures),
    )
    write_report(root, metrics, rainfall, anchor_failures)


def write_report(root, metrics, rainfall, anchor_failures):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Rectangle

    by_case = {row["case"]: row for row in metrics}
    rain_bounds = [0, 0.1, 1, 2, 4, 8, 16, 32, 64]
    rain_colors = ListedColormap(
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
    normal = BoundaryNorm(rain_bounds, rain_colors.N)
    displayed = list(zip(metrics, rainfall))
    if "shifted-lateral-sponge" not in by_case:
        displayed = [
            pair for pair in displayed if pair[0]["case"] != "shifted-no-trigger"
        ]
    ncols = (len(displayed) + 1) // 2 if len(displayed) > 4 else 2
    nrows = (len(displayed) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.25 * ncols, 3.85 * nrows + 0.7),
        squeeze=False,
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    grid = np.linspace(-HALF_WIDTH_KM, HALF_WIDTH_KM, 65)
    for ax, (row, rain) in zip(axes.flat, displayed):
        x0, x1, y0, y1 = row["fine_bounds_km"]
        artist = ax.pcolormesh(grid, grid, rain, cmap=rain_colors, norm=normal)
        ax.add_patch(
            Rectangle(
                (x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", lw=1.1, ec="#273b4b"
            )
        )
        track = np.array(
            [
                frame["peak_updraft_xy_km"]
                for frame in row["series"]
                if frame["peak_interior_updraft_m_s"] >= 5
            ]
        )
        if len(track):
            ax.plot(
                *track.T,
                "-o",
                lw=1.2,
                ms=3.5,
                color="#ab5f24",
                markeredgecolor="white",
                markeredgewidth=0.4,
            )
        if row["case"] != "shifted-no-trigger":
            ax.scatter(
                0, 0, s=22, facecolors="none", edgecolors="#273b4b", linewidths=0.8
            )
        ax.set(
            title=LABELS[row["case"]],
            aspect="equal",
            xticks=[-64, -32, 0, 32, 64],
            yticks=[-64, -32, 0, 32, 64],
        )
    for ax in list(axes.flat)[len(displayed) :]:
        ax.set_visible(False)
    fig.supxlabel("East of the initial bubble (km)")
    fig.supylabel("North of the initial bubble (km)")
    fig.colorbar(
        artist,
        ax=list(axes.flat),
        orientation="horizontal",
        shrink=0.8,
        ticks=rain_bounds,
        extend="max",
        label="One-hour accumulated rain (mm)",
    )
    fig.savefig(root / "rain-and-storm-track.png", dpi=165, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.9), layout="constrained")
    for row in metrics:
        ax.plot(
            [frame["seconds"] / 60 for frame in row["series"]],
            [frame["upper_edge_wind_change_m_s"] for frame in row["series"]],
            marker="o",
            markersize=3,
            label=LABELS[row["case"]],
        )
    ax.set(
        title="Wind drift at the edge of the top model layer",
        xlabel="Simulated time (minutes)",
        ylabel="Largest change from initial wind (m/s)",
        xlim=(0, 60),
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(root / "upper-edge-wind.png", dpi=165, facecolor="white")
    plt.close(fig)

    lines = [
        "# ERF storm boundary and nest placement test",
        "",
        "Each run simulated one hour on the same 128 km square parent with 4 km cells, "
        "48 vertical layers, a 4-second timestep, open lateral faces, and a slip-wall "
        "lid. All nests used native two-way coupling and 2 km cells. The runs used the "
        "same terrain, heating, Midgard sounding and Kessler warm-rain physics. "
        "The triggered runs started with the same 3 K bubble at the domain centre.",
        "",
        "The undamped reference was carried forward from the previous experiment. "
        "The new runs apply Rayleigh damping from startup to velocity and "
        "potential-temperature perturbations in the upper 6 km. The standard coefficient "
        "is 0.02 per second at the top and the reference is the input sounding. "
        "The 64 km shifted nest moves 16 km east and 16 km north. The 80 km extended nest "
        "keeps the original west and south boundaries and extends the east and north "
        "faces by 16 km. All runs used one local CPU rank.",
        "",
        "| Run | Peak inside nest (mm) | Peak in original central 32 km (mm) | "
        "Peak-to-nest margin (km) | Rain outside nest (%) | Peak at parent edge (mm) | "
        "Upper-edge wind change (m/s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics:
        margin = row["peak_fine_rain_margin_km"]
        margin_label = f"{margin:g}" if margin is not None else "—"
        outside = (
            f"{100-row['fine_rain_share_pct']:.1f}"
            if row["mean_domain_rain_mm"]
            else "—"
        )
        lines.append(
            f"| {LABELS[row['case']]} | {row['peak_fine_rain_mm']:.2f} | "
            f"{row['peak_original_32_km_rain_mm']:.2f} | "
            f"{margin_label} | {outside} | "
            f"{row['peak_outer_8_km_rain_mm']:.3f} | "
            f"{row['series'][-1]['upper_edge_wind_change_m_s']:.2f} |"
        )
    lines += [
        "",
        "Parent-edge rain is measured in the outer 8 km of the 128 km domain. "
        "Upper-edge wind change is the largest vector difference from startup at "
        "a perimeter cell in the top layer. The rain totals use the fine solution "
        "inside its footprint and coarse cell areas elsewhere.",
        "",
        "![Rain, nest footprints and saved updraft tracks](rain-and-storm-track.png)",
        "",
        "The dashed box outlines the refinement footprint. The circle marks the initial "
        "bubble centre. The connected orange points mark the location of the strongest "
        "interior updraft at saved ten-minute samples with at least 5 m/s upward motion.",
        "",
        "![Upper-edge wind change from startup for each run](upper-edge-wind.png)",
        "",
    ]
    if "centered" in by_case and "reference" in by_case:
        old, new = by_case["reference"], by_case["centered"]
        lines += [
            "## Upper boundary",
            "",
            f"The centered comparison changed the one-hour upper-edge wind drift from "
            f"{old['series'][-1]['upper_edge_wind_change_m_s']:.2f} to "
            f"{new['series'][-1]['upper_edge_wind_change_m_s']:.2f} m/s. "
            f"The largest top-edge pressure change went from "
            f"{old['series'][-1]['upper_edge_pressure_change_hpa']:.2f} to "
            f"{new['series'][-1]['upper_edge_pressure_change_hpa']:.2f} hPa. "
            f"Peak rain inside that nest changed from {old['peak_fine_rain_mm']:.2f} "
            f"to {new['peak_fine_rain_mm']:.2f} mm.",
            "",
        ]
    if (
        "shifted" in by_case
        and "extended" in by_case
        and all(
            by_case[case]["peak_fine_rain_margin_km"] is not None
            for case in ("shifted", "extended")
        )
    ):
        shift, extend = by_case["shifted"], by_case["extended"]
        lines += [
            "## Refinement placement",
            "",
            f"The shifted and extended runs placed the peak rain cell "
            f"{shift['peak_fine_rain_margin_km']:g} and "
            f"{extend['peak_fine_rain_margin_km']:g} km from the nearest refinement "
            f"edge, respectively. Their common central 32 km peaks were "
            f"{shift['peak_original_32_km_rain_mm']:.2f} and "
            f"{extend['peak_original_32_km_rain_mm']:.2f} mm. "
            f"The extended run used {extend['fine_cells'] / shift['fine_cells']:.2f} "
            f"times as many fine cells.",
            "",
        ]
    if "shifted-no-trigger" in by_case:
        dry = by_case["shifted-no-trigger"]
        lines += [
            "## Trigger control",
            "",
            f"With the bubble amplitude set to zero, peak rain was "
            f"{dry['peak_fine_rain_mm']:.2f} mm inside the shifted nest and "
            f"{dry['peak_outer_8_km_rain_mm']:.3f} mm in the outer parent band. "
            f"The peak saved interior updraft was {dry['peak_updraft_m_s']:.2f} m/s. "
            "This control retains terrain, heating and the same moist sounding.",
            "",
        ]
    if "shifted" in by_case and "shifted-lateral-sponge" in by_case:
        shift, sponge = by_case["shifted"], by_case["shifted-lateral-sponge"]
        lines += [
            "## Lateral boundary",
            "",
            "A second shifted run added a 12 km sponge at each outer face of the "
            "parent. It relaxes horizontal winds toward the sounding at a peak damping "
            "coefficient of 0.003 per second. The sponge begins 4 km beyond the closest "
            "edge of the shifted nest.",
            "",
            f"The sponge changed the parent-edge rain peak from "
            f"{shift['peak_outer_8_km_rain_mm']:.3f} to "
            f"{sponge['peak_outer_8_km_rain_mm']:.3f} mm. Peak fine-grid rain was "
            f"{shift['peak_fine_rain_mm']:.2f} mm with upper damping alone and "
            f"{sponge['peak_fine_rain_mm']:.2f} mm with both damping layers. Peak "
            f"interior updrafts were {shift['peak_updraft_m_s']:.1f} and "
            f"{sponge['peak_updraft_m_s']:.1f} m/s, respectively.",
            "",
        ]
    if "shifted" in by_case and "shifted-gentler-lid" in by_case:
        shift, gentle = by_case["shifted"], by_case["shifted-gentler-lid"]
        end, gentler_end = shift["series"][-1], gentle["series"][-1]
        lines += [
            "## Upper damping strength",
            "",
            "A shifted-nest sensitivity run lowered the peak upper damping coefficient "
            "from 0.02 to 0.003 per second. The damping depth and variables were held fixed.",
            "",
            f"The gentler case changed the upper-edge wind drift from "
            f"{end['upper_edge_wind_change_m_s']:.2f} to "
            f"{gentler_end['upper_edge_wind_change_m_s']:.2f} m/s and the largest "
            f"upper-edge pressure change from {end['upper_edge_pressure_change_hpa']:.2f} "
            f"to {gentler_end['upper_edge_pressure_change_hpa']:.2f} hPa. Its "
            f"peak fine rain and parent-edge rain were {gentle['peak_fine_rain_mm']:.2f} "
            f"and {gentle['peak_outer_8_km_rain_mm']:.3f} mm, respectively.",
            "",
        ]
    if anchor_failures:
        boundaries = " and ".join(
            f"`{case['lateral_boundary']}`" for case in anchor_failures
        )
        lines += [
            "## Sounding-based pressure boundary",
            "",
            f"The existing sounding-based pressure adapter was tried with {boundaries} "
            "lateral faces on the shifted nest. The model stopped during the first "
            "timestep in the vertical scalar boundary fill. The input decks and "
            "backtraces are stored with each attempted run.",
            "",
        ]
    lines += [
        "## Domain dry-air mass",
        "",
        "| Run | Change in dry-air mass (%) | Net export through outer faces (%) | "
        "Budget residual (%) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in metrics:
        lines.append(
            f"| {LABELS[row['case']]} | {row['dry_air_mass_change_pct']:.2f} | "
            f"{row['net_outer_dry_air_export_pct']:.2f} | "
            f"{row['dry_air_mass_residual_pct']:.4f} |"
        )
    lines += [
        "",
        "Mass integrates density over both levels and excludes the covered coarse cells. "
        "The export uses ERF's step-integrated horizontal mass flux through the outer "
        "faces. Percentages use initial domain dry-air mass.",
        "",
    ]
    lines += [
        "This test covers one sounding, terrain patch and simulated hour.",
        "",
        "[Measurements and updraft tracks](summary.json) · "
        "[Reproduction commands](../../ATMOSPHERE_3D.md#testing-storm-boundaries)",
    ]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--engine-path", type=Path, default=ENGINE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=FOOTPRINTS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--report", action="store_true", help="analyze completed runs")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    reference, engine, root = (
        args.reference.resolve(),
        args.engine_path.resolve(),
        args.output.resolve(),
    )
    original = json.loads((reference / "summary.json").read_bytes())
    provenance = json.loads(engine.with_name("provenance.json").read_bytes())
    if provenance != original["engine"] or any(
        digest(engine.with_name(name)) != provenance[f"{name}_sha256"]
        for name in ("erf_exec", "midgard_extract")
    ):
        parser.error("Use the engine and extractor from the reference run")
    if any(
        digest(reference / name) != checksum
        for name, checksum in original["input_hashes"].items()
    ):
        parser.error("The reference inputs differ from their archived checksums")
    if args.report:
        report(root, reference, engine, args.jobs)
        return
    default_cases = (name for name in FOOTPRINTS if name != "shifted-pressure-anchor")
    cases = tuple(dict.fromkeys(args.case or default_cases))
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(run_case, root, reference, engine, case, original, provenance)
            for case in cases
        ]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
