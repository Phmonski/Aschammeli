"""Transfer the ERF supercell to Midgard in matched stages."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.erf.test_erf_parent import write_deck
from weather.atmosphere.archive import AtmosphereRun, atomic_json
from weather.atmosphere.backend import ERFBackend, extract
from weather.atmosphere.config import Atmosphere3DConfig
from weather.atmosphere.prepare import erf_inputs, prepare_files

CASES = ("flat", "terrain", "forcing", "nested", "midgard-sounding")
WIDTH_KM, TOP_M, LEVELS = 128, 24000, 48
DX_KM = 2
FINE_ORIGIN = [16, 16, 0]
END_S = 3600


def stock_settings(path):
    settings = {}
    for line in path.read_text().splitlines():
        value = line.partition("#")[0].strip()
        if value:
            name, argument = value.split("=", 1)
            settings[name.strip()] = argument.strip()
    return settings


def sample_sounding(benchmark, engine, root):
    source = root / "source-sounding"
    source.mkdir(exist_ok=True)
    sample = source / "plt00000"
    if not (sample / "job_info").is_file():
        shutil.copyfile(benchmark / "inputs", source / "inputs")
        command = [
            engine,
            "inputs",
            "amr.n_cell=75 50 48",
            "max_step=0",
            "stop_time=3600",
            "erf.check_int=-1",
            "erf.plot_int_1=-1",
            "erf.plot_per_1=300",
            "erf.plot_vars_1=pressure theta qv x_velocity y_velocity density temp",
            "erf.v=0",
            "amr.v=0",
            "midgard.enabled=false",
        ]
        with (source / "engine.log").open("w") as log:
            subprocess.run(
                command, cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True
            )
    seconds, fields = extract(sample, engine.with_name("midgard_extract"))
    if seconds != 0:
        raise ValueError("The source sounding needs the benchmark's initial fields")
    heights = TOP_M / LEVELS * (np.arange(LEVELS) + 0.5)
    profile = np.array(
        [fields[key][:, 5, 5] for key in ("theta", "qv", "x_velocity", "y_velocity")]
    ).T
    # This column is outside the warm bubble. The input format also needs
    # the analytic surface values and one sample at the model top.
    profile[:, 1] *= 1000
    surface = [300, 14, -12, 0]
    top = 1.5 * profile[-1] - 0.5 * profile[-2]
    path = root / "benchmark-sounding.txt"
    np.savetxt(
        path,
        np.column_stack((np.r_[0, heights, TOP_M], np.vstack((surface, profile, top)))),
        fmt="%.12g",
        header="1000 300 14",
        comments="",
    )
    return path


def prepare_case(
    case,
    base,
    benchmark,
    control_sounding,
    world_sounding,
    output,
    duration,
    top_boundary,
):
    output.mkdir()
    nested = case in ("nested", "midgard-sounding")
    terrain = case != "flat"
    forcing = case in ("forcing", "nested", "midgard-sounding")
    config = replace(
        base,
        terrain=terrain,
        forcing=forcing,
        width_km=WIDTH_KM,
        spacing_km=4 if nested else DX_KM,
        top_m=TOP_M,
        levels=LEVELS,
        hours=duration / 3600,
        surface_interval_s=120,
        volume_interval_s=600,
        checkpoint_interval_s=1800,
        max_timestep_s=4,
    )
    surface, profile = prepare_files(config, output)
    if nested:
        with TemporaryDirectory(prefix="midgard-storm-refinement-") as temp:
            fine = Path(temp)
            prepare_files(replace(config, spacing_km=DX_KM), fine)
            shutil.copyfile(fine / "terrain.txt", output / "terrain.txt")
            shutil.copyfile(fine / "surface.txt", output / "surface_fine.txt")
    sounding = world_sounding if case == "midgard-sounding" else control_sounding
    for name in ("sounding.txt", "inflow.txt"):
        shutil.copyfile(sounding, output / name)

    settings = stock_settings(benchmark / "inputs")
    settings.pop("geometry.prob_lo")
    settings.pop("geometry.prob_hi")
    settings.update(
        {
            "erf.prob_name": "UserDefined",
            "erf.init_type": "input_sounding",
            "erf.sounding_type": "Ideal",
            "erf.input_sounding_file": "sounding.txt",
            "geometry.prob_extent": "128000 128000 24000",
            "geometry.is_periodic": "0 0 0",
            "amr.n_cell": f"{config.cells} {config.cells} {LEVELS}",
            "amr.max_grid_size": "32",
            "amr.no_box_split_dir": "2",
            "amrex.async_out": "false",
            "xlo.type": "Open",
            "xhi.type": "Open",
            "ylo.type": "Open",
            "yhi.type": "Open",
            "zhi.type": top_boundary,
            "erf.terrain_type": "StaticFittedMesh",
            "erf.terrain_file_name": "terrain.txt",
            "erf.terrain_smoothing": "0",
            "erf.fixed_dt": "4",
            "erf.fixed_fast_dt": "1",
            "stop_time": str(duration),
            "erf.v": "0",
            "amr.v": "0",
            "erf.sum_interval": "-1",
            "erf.plot_int_1": "-1",
            "erf.plot_per_1": "600",
            "erf.plot_vars_1": "density pressure theta qv z_velocity qc qrain z_phys detJ",
            "erf.plot2d_file_1": "rain",
            "erf.plot2d_per_1": "120",
            "erf.plot2d_vars_1": "precip_total_accum z_surf",
            "erf.check_int": "-1",
            "erf.check_per": "1800",
        }
    )
    midgard = [
        line.split(" = ", 1)
        for line in erf_inputs(
            config, surface, profile, bubble_offset_km=(0, 0)
        ).splitlines()
        if line.startswith("midgard.")
    ]
    settings.update(midgard)
    settings.update(
        {
            "midgard.sounding_boundary": "false",
            "midgard.bubble_k": "3",
            "midgard.bubble_vertical_radius_m": "2000",
        }
    )
    if nested:
        settings.update(
            {
                "amr.max_level": "1",
                "amr.ref_ratio_vect": "2 2 1",
                "erf.coupling_type": "TwoWay",
                "erf.dt_ref_ratio": "1",
                "erf.refinement_indicators": "local",
                "erf.local.in_box_lo_indices_crse": "8 8",
                "erf.local.in_box_hi_indices_crse": "23 23",
                "erf.local.max_level": "1",
                "midgard.refined_surface_files": "surface_fine.txt",
            }
        )
    write_deck(output / "inputs", settings)
    return nested


def upper_lateral_wind(fields):
    speed = np.hypot(fields["x_velocity"][-1], fields["y_velocity"][-1])
    edge = np.ones(speed.shape, dtype=bool)
    edge[1:-1, 1:-1] = False
    return float(speed[edge].max())


def measure(output, engine, nested, duration):
    options = dict(level=1, index_origin=FINE_ORIGIN) if nested else {}
    ex = engine.with_name("midgard_extract")
    # Use the same 64 km footprint on the uniform and refined meshes.
    section = np.s_[:, :] if nested else np.s_[16:48, 16:48]
    series = []
    for plot in sorted(output.glob("plt[0-9]*")):
        seconds, fields = extract(plot, ex, **options)
        if not all(np.isfinite(value).all() for value in fields.values()):
            raise ValueError(f"Nonfinite volume fields at {seconds:g} seconds")
        if nested:
            _, parent = extract(plot, ex, level=0)
        else:
            parent = fields
        series.append(
            dict(
                seconds=seconds,
                peak_w_in_64_km_m_s=float(
                    fields["z_velocity"][(slice(None), *section)].max()
                ),
                top_outer_edge_peak_horizontal_wind_m_s=upper_lateral_wind(parent),
            )
        )
    if not series or series[-1]["seconds"] != duration:
        raise ValueError("Volume outputs did not reach the requested duration")
    rain_onset = None
    rain = None
    for plot in sorted(output.glob("rain[0-9]*")):
        seconds, fields = extract(plot, ex, **options)
        rain = fields["precip_total_accum"][0]
        if not np.isfinite(rain).all():
            raise ValueError(f"Nonfinite rain field at {seconds:g} seconds")
        if rain_onset is None and rain[section].max() >= 0.1:
            rain_onset = seconds
    if rain is None or seconds != duration:
        raise ValueError("Rain outputs did not reach the requested duration")
    inside = rain[section]
    core = inside[8:24, 8:24]
    if nested:
        _, outer = extract(plot, ex, level=0)
        domain_rain = outer["precip_total_accum"][0]
        outer_cells = 2
    else:
        domain_rain = rain
        outer_cells = 4
    # Eight kilometres is an exact number of cells on both outer meshes.
    outer_band = np.ones(domain_rain.shape, dtype=bool)
    outer_band[outer_cells:-outer_cells, outer_cells:-outer_cells] = False
    peak_y, peak_x = np.unravel_index(inside.argmax(), inside.shape)
    return dict(
        peak_w_in_64_km_m_s=max(item["peak_w_in_64_km_m_s"] for item in series),
        peak_rain_in_64_km_mm=float(inside.max()),
        peak_rain_in_32_km_mm=float(core.max()),
        peak_rain_in_outer_8_km_mm=float(domain_rain[outer_band].max()),
        mean_rain_in_64_km_mm=float(inside.mean()),
        wet_area_in_64_km_km2=float(np.sum(inside >= 0.1) * DX_KM**2),
        first_saved_rain_at_least_point_one_mm_s=rain_onset,
        peak_rain_position_km=(
            [float(2 * peak_x - 31), float(2 * peak_y - 31)]
            if rain_onset is not None
            else None
        ),
        series=series,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument(
        "--benchmark", type=Path, default=ROOT / "runs/erf-supercell-2km"
    )
    parser.add_argument(
        "--world",
        type=Path,
        default=ROOT / "runs/erf-native-nesting/uniform-fine-parallel",
    )
    parser.add_argument("--engine-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seconds", type=int, default=END_S)
    parser.add_argument(
        "--top-boundary",
        choices=("SlipWall", "HO_Outflow"),
        default="SlipWall",
        help="model lid (default: SlipWall; HO_Outflow matches the stock supercell)",
    )
    args = parser.parse_args()
    if (
        args.ranks < 1
        or args.jobs < 1
        or not 0 < args.seconds <= END_S
        or args.seconds % 600
    ):
        parser.error(
            "Require positive ranks and jobs, and a duration of 600 to 3600 seconds in 600-second steps"
        )
    engine, root = args.engine_path.resolve(), args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    world = AtmosphereRun(args.world)
    config = Atmosphere3DConfig.from_dict(world.metadata["config"])
    provenance = ERFBackend(config).provenance(engine)
    source_sounding = sample_sounding(args.benchmark.resolve(), engine, root)
    cases = args.case or CASES[:4]

    def run_case(case):
        output = root / case
        nested = prepare_case(
            case,
            config,
            args.benchmark.resolve(),
            source_sounding,
            world.directory / "native/sounding.txt",
            output,
            args.seconds,
            args.top_boundary,
        )
        command = [str(engine), "inputs"]
        if args.ranks > 1:
            command = ["mpiexec", "-n", str(args.ranks), *command]
        inputs = {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in output.iterdir()
            if p.suffix == ".txt" or p.name == "inputs"
        }
        metadata = dict(
            case=case,
            duration_seconds=args.seconds,
            top_boundary=args.top_boundary,
            command=command,
            engine=provenance,
            input_hashes=inputs,
        )
        atomic_json(output / "run.json", metadata)
        print(f"Starting {case}", flush=True)
        start = monotonic()
        with (output / "engine.log").open("w") as log:
            result = subprocess.run(
                command, cwd=output, stdout=log, stderr=subprocess.STDOUT
            )
        if result.returncode:
            raise RuntimeError(
                f"{case} failed with code {result.returncode}. See {output / 'engine.log'}"
            )
        metadata["wall_seconds"] = monotonic() - start
        metadata.update(measure(output, engine, nested, args.seconds))
        atomic_json(output / "summary.json", metadata)
        print(
            f"Finished {case}: {metadata['peak_rain_in_64_km_mm']:.2f} mm, {metadata['peak_w_in_64_km_m_s']:.1f} m/s",
            flush=True,
        )
        return metadata

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        summaries = list(pool.map(run_case, cases))
    atomic_json(root / "summary.json", dict(cases=summaries))


if __name__ == "__main__":
    main()
