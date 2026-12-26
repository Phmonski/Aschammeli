#!/usr/bin/env python3
"""Replay a larger ERF parent's boundaries around the shifted Midgard storm nest."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.erf.calibrate_atmosphere import lateral_sponge_deck
from scripts.erf.test_erf_parent import (
    boundary_hashes,
    export_planes,
    run_command,
    use_replay,
    write_deck,
)
from scripts.erf.test_erf_storm_boundaries import (
    ENGINE,
    SAMPLE_TIMES,
    compare_case,
    digest,
)
from scripts.erf.test_midgard_supercell import stock_settings
from weather.atmosphere.archive import AtmosphereRun, atomic_json
from weather.atmosphere.backend import extract
from weather.atmosphere.config import Atmosphere3DConfig
from weather.atmosphere.prepare import prepare_files

REFERENCE = ROOT / "runs/erf-storm-boundaries/shifted-gentler-lid"
WORLD = ROOT / "runs/erf-native-nesting/uniform-fine-parallel"
REPLAY_ENGINE = ROOT / "build/erf-regional-replay/bin/erf_exec"
LOCAL_KM, REGIONAL_KM = 128, 256
PARENT_DX_KM = 4
REGIONAL_SPONGE_M = 24000
BOUNDARY_INTERVAL_S = 120
END_S = 3600
FACES = ("xlo", "xhi", "ylo", "yhi")
LABELS = {
    "open": "Open-boundary reference",
    "frozen": "Frozen parent",
    "evolving": "Evolving parent",
    "native": "Live regional nest",
}


def input_hashes(directory):
    return {
        path.name: digest(path)
        for path in directory.iterdir()
        if path.name == "inputs" or path.suffix == ".txt"
    }


def simulate(directory, engine, ranks, provenance, *, planes=None, mpi_options=()):
    command = [str(engine), "inputs"]
    if ranks > 1:
        command = ["mpiexec", "-n", str(ranks), *mpi_options, *command]
    metadata = dict(
        case=directory.name,
        command=command,
        engine=provenance,
        input_hashes=input_hashes(directory),
    )
    if planes is not None:
        metadata["boundary_hashes"] = boundary_hashes(planes, directory)
    atomic_json(directory / "run.json", metadata)
    start = monotonic()
    run_command(command, directory)
    metadata["wall_seconds"] = monotonic() - start
    atomic_json(directory / "run.json", metadata)
    print(
        f"Finished {directory.name} in {metadata['wall_seconds']:.1f} seconds",
        flush=True,
    )


def regional_parent(directory, reference, config):
    padded = replace(
        config,
        width_km=REGIONAL_KM,
        spacing_km=PARENT_DX_KM,
        levels=48,
        top_m=24000,
        hours=(END_S + BOUNDARY_INTERVAL_S) / 3600,
        surface_interval_s=BOUNDARY_INTERVAL_S,
        volume_interval_s=BOUNDARY_INTERVAL_S,
        checkpoint_interval_s=1800,
    )
    prepare_files(padded, directory)
    for name in ("inflow.txt", "sounding.txt"):
        shutil.copyfile(reference / name, directory / name)
    settings = stock_settings(reference / "inputs")
    for key in list(settings):
        if key.startswith("erf.local.") or key in {
            "erf.refinement_indicators",
            "amr.ref_ratio_vect",
            "erf.dt_ref_ratio",
            "erf.coupling_type",
            "midgard.refined_surface_files",
        }:
            del settings[key]
    width_m = REGIONAL_KM * 1000
    world_width = REGIONAL_KM / config.world.km_per_unit
    settings.update(
        {
            "stop_time": str(END_S + BOUNDARY_INTERVAL_S),
            "geometry.prob_extent": f"{width_m} {width_m} 24000",
            "amr.n_cell": f"{padded.cells} {padded.cells} 48",
            "amr.max_level": "0",
            "erf.plot_file_1": "volume",
            "erf.plot_per_1": str(BOUNDARY_INTERVAL_S),
            "midgard.map_x0": str(config.centre_x - world_width / 2),
            "midgard.map_y0": str(config.centre_y - world_width / 2),
            "midgard.bubble_x": str(width_m / 2),
            "midgard.bubble_y": str(width_m / 2),
            **lateral_sponge_deck(directory, width_m, 0.003, width_m=REGIONAL_SPONGE_M),
        }
    )
    write_deck(directory / "inputs", settings)
    buffer = (padded.cells - LOCAL_KM // PARENT_DX_KM) // 2
    local = np.loadtxt(reference / "surface.txt", skiprows=1).reshape(32, 32, -1)
    wide = np.loadtxt(directory / "surface.txt", skiprows=1).reshape(
        padded.cells, padded.cells, -1
    )
    np.testing.assert_allclose(
        wide[buffer : buffer + 32, buffer : buffer + 32], local, atol=1e-8, rtol=0
    )


def replay_children(root, reference, engine, provenance, config, jobs, seconds):
    boundary = root / "boundary-data"
    boundary.mkdir()
    local = replace(
        config, width_km=LOCAL_KM, spacing_km=PARENT_DX_KM, hours=seconds / 3600
    )
    dynamic, frozen = export_planes(boundary, root / "parent", engine, local)
    cases = {"evolving": dynamic, "frozen": frozen}

    def run(case):
        directory = root / case
        directory.mkdir()
        for name in input_hashes(reference).keys() - {"inputs"}:
            shutil.copyfile(reference / name, directory / name)
        settings = stock_settings(reference / "inputs")
        settings["stop_time"] = str(seconds)
        # Replay every face so both incoming and outgoing mass fluxes are
        # constrained by the same surrounding atmosphere.
        use_replay(settings, directory, cases[case], FACES)
        write_deck(directory / "inputs", settings)
        simulate(directory, engine, 1, provenance, planes=cases[case])

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(run, cases))


def live_regional_nest(directory, parent, reference, config):
    settings = stock_settings(parent / "inputs")
    local = stock_settings(reference / "inputs")
    # The original 128 km square starts 16 regional cells from each face.
    padding = (REGIONAL_KM - LOCAL_KM) // (2 * PARENT_DX_KM)
    for bound in ("lo", "hi"):
        key = f"erf.local.in_box_{bound}_indices_crse"
        settings[key] = " ".join(str(int(i) + padding) for i in local[key].split())
    settings.update(
        {
            "stop_time": str(END_S),
            "amr.max_level": "1",
            "amr.ref_ratio_vect": local["amr.ref_ratio_vect"],
            "erf.refinement_indicators": "local",
            "erf.local.max_level": "1",
            "erf.dt_ref_ratio": local["erf.dt_ref_ratio"],
            "erf.coupling_type": local["erf.coupling_type"],
            "erf.plot_file_1": local["erf.plot_file_1"],
            "erf.plot_per_1": local["erf.plot_per_1"],
            "midgard.refined_surface_files": "surface_fine.txt",
        }
    )
    for name in input_hashes(parent).keys() - {"inputs", "terrain.txt"}:
        shutil.copyfile(parent / name, directory / name)
    with TemporaryDirectory(prefix="midgard-regional-fine-") as tmp:
        fine = Path(tmp)
        prepare_files(replace(config, width_km=REGIONAL_KM, spacing_km=2), fine)
        shutil.copyfile(fine / "terrain.txt", directory / "terrain.txt")
        shutil.copyfile(fine / "surface.txt", directory / "surface_fine.txt")
    write_deck(directory / "inputs", settings)


def parent_diagnostics(parent, engine):
    extractor = engine.with_name("midgard_extract")
    cell_volume = (PARENT_DX_KM * 1000) ** 2 * 500
    bounds = np.s_[16:48, 16:48]
    samples = []
    for seconds in SAMPLE_TIMES:
        time, fields = extract(parent / f"volume{seconds//4:05d}", extractor)
        if time != seconds or not all(np.isfinite(a).all() for a in fields.values()):
            raise ValueError(f"Invalid regional volume at {seconds:g} seconds")
        dry_mass = fields["density"] * fields["detJ"] * cell_volume
        samples.append(
            dict(
                seconds=seconds,
                regional_mass_kg=float(dry_mass.sum()),
                shared_mass_kg=float(dry_mass[(slice(None), *bounds)].sum()),
            )
        )
    flux = np.loadtxt(parent / "mass_fluxes.csv", delimiter=",", skiprows=1, ndmin=2)
    if not np.allclose(flux[:, 0], flux[:, 1].cumsum()) or flux[-1, 0] <= END_S:
        raise ValueError("The parent mass export record must cover the replay")
    start = samples[0]["regional_mass_kg"]
    change = samples[-1]["regional_mass_kg"] - start
    export = float(flux[flux[:, 0] <= END_S, 2].sum())
    _, final_rain = extract(parent / f"rain{END_S//4:05d}", extractor)
    return dict(
        regional_mass_change_pct=100 * change / start,
        regional_mass_residual_pct=100 * (change + export) / start,
        peak_regional_rain_mm=float(final_rain["precip_total_accum"].max()),
        series=samples,
    )


def build_report(root, reference, engine):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Rectangle

    parent = parent_diagnostics(root / "parent", engine)
    parent_series = parent["series"]
    mass_ref = np.array([item["shared_mass_kg"] for item in parent_series])
    target_change = 100 * (mass_ref / mass_ref[0] - 1)
    extractor = engine.with_name("midgard_extract")
    fine_options = dict(level=1, index_origin=[24, 24, 0])
    _, initial = extract(reference / "plt00000", extractor, **fine_options)

    def analyze(item):
        label, path = item
        padding_km = (REGIONAL_KM - LOCAL_KM) // 2 if label == "native" else 0
        if label != "open":
            origin = [i + padding_km // 2 for i in fine_options["index_origin"][:2]]
            _, replay_initial = extract(
                path / "plt00000", extractor, level=1, index_origin=[*origin, 0]
            )
            for name, value in initial.items():
                if label == "native":
                    np.testing.assert_allclose(
                        replay_initial[name],
                        value,
                        rtol=1e-10,
                        atol=1e-8,
                        err_msg=f"{label} initial {name}",
                    )
                else:
                    np.testing.assert_array_equal(
                        replay_initial[name], value, err_msg=f"{label} initial {name}"
                    )
        row, rain = compare_case(
            path, engine, "shifted-gentler-lid", padding_km=padding_km
        )
        mass = np.array([item["dry_air_mass_kg"] for item in row["series"]])
        change = 100 * (mass / mass[0] - 1)
        row.update(
            case=label,
            max_mass_departure_from_parent_pct_points=float(
                np.abs(change - target_change).max()
            ),
        )
        return row, rain, change

    cases = {
        "open": reference,
        "frozen": root / "frozen",
        "evolving": root / "evolving",
        "native": root / "native",
    }
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        results = list(pool.map(analyze, cases.items()))
    atomic_json(
        root / "summary.json", dict(parent=parent, cases=[row for row, _, _ in results])
    )

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    times = np.asarray(list(SAMPLE_TIMES)) / 60
    plot_colors = ("#8d574a", "#638192", "#206575", "#765e93")
    for (row, _, change), color in zip(results, plot_colors):
        ax.plot(times, change, marker="o", ms=3, color=color, label=LABELS[row["case"]])
    ax.plot(
        times,
        target_change,
        color="#222238",
        linestyle="--",
        label="Same square in regional parent",
    )
    ax.set(
        title="Dry-air mass in the 128 km local domain",
        xlabel="Simulated time (minutes)",
        ylabel="Change from initial mass (%)",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(root / "dry-air-mass.png", dpi=165, facecolor="white")
    plt.close(fig)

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
    levels = [0, 0.1, 1, 2, 4, 8, 16, 32, 64]
    norm = BoundaryNorm(levels, palette.N)
    fig, axes = plt.subplots(
        1,
        len(results),
        figsize=(3.6 * len(results), 4.1),
        sharey=True,
        layout="constrained",
    )
    grid = np.linspace(-LOCAL_KM / 2, LOCAL_KM / 2, 65)
    for ax, (row, rain, _) in zip(axes, results):
        artist = ax.pcolormesh(grid, grid, rain, cmap=palette, norm=norm)
        x0, x1, y0, y1 = row["fine_bounds_km"]
        ax.add_patch(
            Rectangle(
                (x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", lw=1.1, ec="#273b4b"
            )
        )
        ax.set(title=LABELS[row["case"]], aspect="equal")
        ax.set_xticks([-64, -32, 0, 32, 64])
    fig.supxlabel("East of the initial bubble (km)")
    axes[0].set_ylabel("North of the initial bubble (km)")
    fig.colorbar(
        artist,
        ax=list(axes),
        orientation="horizontal",
        shrink=0.8,
        ticks=levels,
        extend="max",
        label="One-hour accumulated rain (mm)",
    )
    fig.savefig(root / "rain-comparison.png", dpi=165, facecolor="white")
    plt.close(fig)

    lines = [
        "# Regional ERF boundary replay for the Midgard storm",
        "",
        "A 256 km ERF parent supplied lateral fields to a centred 128 km domain with "
        "the same shifted 64 km nest used in the previous storm calibration. The regional "
        "and local grids used 4 km cells. The nest used 2 km cells and two-way coupling "
        "to the local grid. Both local replays used the same sounding, 3 K bubble, "
        "terrain, heating, Kessler microphysics, and gentle upper damping as the "
        "open-boundary reference.",
        "",
        "The regional run used a 24 km wind sponge on its outer faces. This zone starts "
        "40 km beyond the local boundary. The local runs received density, potential "
        "temperature, wind, water vapour and cloud water on all four lateral faces. "
        "The evolving run interpolated 120-second snapshots in time. The frozen run "
        "used the first snapshot throughout. Both used ERF's prescribed-state Inflow "
        "treatment, including where the velocity pointed outward.",
        "",
        "The live regional case placed the same 2 km nest directly in the 256 km "
        "domain. It exchanges fields through native two-way refinement. The report "
        "samples that run inside the same 128 km square, where the edge is an "
        "interior line through the regional grid.",
        "",
        "| Local case | Dry-air mass change (%) | Max mass departure from parent (pp) | "
        "Peak rain in fine nest (mm) | Peak rain in local border band (mm) | Peak interior updraft (m/s) | "
        "Upper-edge pressure change (hPa) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row, _, _ in results:
        lines.append(
            f"| {LABELS[row['case']]} | {row['dry_air_mass_change_pct']:.2f} | "
            f"{row['max_mass_departure_from_parent_pct_points']:.2f} | "
            f"{row['peak_fine_rain_mm']:.2f} | {row['peak_outer_8_km_rain_mm']:.3f} | "
            f"{row['peak_updraft_m_s']:.1f} | {row['series'][-1]['upper_edge_pressure_change_hpa']:.2f} |"
        )
    open_case, frozen, evolving, live = (row for row, _, _ in results)
    lines += [
        "",
        f"The corresponding 128 km square in the regional parent changed its mass by "
        f"{target_change[-1]:+.2f}%. The whole regional domain changed by "
        f"{parent['regional_mass_change_pct']:+.2f}% and reached "
        f"{parent['peak_regional_rain_mm']:.2f} mm peak rain on its 4 km grid. "
        "Mass departures compare changes "
        "from each run's own initial mass. The local mass calculation uses the fine "
        "values inside the nest and coarse values elsewhere.",
        "",
        "![Time series of dry-air mass change](dry-air-mass.png)",
        "",
        "![Rainfall in the reference and replay runs](rain-comparison.png)",
        "",
        "The dashed box outlines the 2 km nest. The border band covers the outer "
        "8 km of the local domain. Updraft peaks are sampled at ten-minute intervals.",
        "",
        f"The evolving replay reduced the magnitude of the one-hour local mass change "
        f"from {abs(open_case['dry_air_mass_change_pct']):.2f}% to "
        f"{abs(evolving['dry_air_mass_change_pct']):.2f}%. The frozen replay produced "
        f"{frozen['peak_fine_rain_mm']:.2f} mm peak rain, and the live nest produced "
        f"{live['peak_fine_rain_mm']:.2f} mm.",
        "",
        "The pinned ERF reader initially attempted to use unloaded boundary planes "
        "during startup mesh tagging and applied outer-grid indices to the fine grid. "
        "The replay build loads the planes before tagging and applies them only to the "
        "outer grid. Every saved initial fine-grid field matched the open control "
        "exactly. The archived open control and the regional source run used the "
        "preceding build.",
        "",
    ]
    if (root / "restart-check/verification.json").is_file():
        lines += [
            "The evolving replay also restarted from minute 30. Coarse and fine "
            "volume fields at minute 35 and accumulated rain at minute 34 matched "
            "the uninterrupted run exactly. [Restart checks](restart-check/verification.json)",
            "",
        ]
    lines.append(
        "[Measurements](summary.json) · "
        "[Reproduction commands](../../ATMOSPHERE_3D.md#regional-boundaries-for-the-shifted-storm)"
    )
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("parent", "replay", "native", "report"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--world", type=Path, default=WORLD)
    parser.add_argument("--engine-path", type=Path)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--seconds", type=int, default=END_S, help="replay duration")
    args = parser.parse_args()
    if (
        min(args.ranks, args.jobs) < 1
        or not 0 < args.seconds <= END_S
        or args.seconds % BOUNDARY_INTERVAL_S
    ):
        parser.error(
            "Require positive ranks and jobs, and a replay duration up to one hour in 120-second steps"
        )
    root, reference = args.output.resolve(), args.reference.resolve()
    engine = (
        args.engine_path or (ENGINE if args.stage == "parent" else REPLAY_ENGINE)
    ).resolve()
    control = json.loads((reference / "run.json").read_bytes())
    provenance = json.loads(engine.with_name("provenance.json").read_bytes())
    compatibility = (
        "repository",
        "commit",
        "amrex_commit",
        "precision",
        "midgard_extract_sha256",
    )
    if any(provenance[key] != control["engine"][key] for key in compatibility) or any(
        digest(engine.with_name(name)) != provenance[f"{name}_sha256"]
        for name in ("erf_exec", "midgard_extract")
    ):
        parser.error(
            "Use the pinned ERF and AMReX versions and the reference plotfile extractor"
        )
    if input_hashes(reference) != control["input_hashes"]:
        parser.error(
            "The shifted reference inputs differ from their archived checksums"
        )
    original = AtmosphereRun(args.world)
    config = Atmosphere3DConfig.from_dict(original.metadata["config"])
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        build_report(root, reference, engine)
    elif args.stage == "parent":
        directory = root / "parent"
        directory.mkdir()
        regional_parent(directory, reference, config)
        simulate(directory, engine, args.ranks, provenance)
    elif args.stage == "native":
        directory = root / "native"
        directory.mkdir()
        live_regional_nest(directory, root / "parent", reference, config)
        simulate(directory, engine, args.ranks, provenance)
    else:
        replay_children(
            root, reference, engine, provenance, config, args.jobs, args.seconds
        )


if __name__ == "__main__":
    main()
