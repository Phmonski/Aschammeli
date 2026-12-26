"""Run and measure ERF sensitivity to lateral boundary distance and grid spacing."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import label

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from weather.atmosphere.archive import AtmosphereRun, atomic_json
from weather.atmosphere.backend import ERFBackend
from weather.atmosphere.config import Atmosphere3DConfig
from weather.atmosphere.prepare import sample_domain
from weather.config import RunConfig

TRIALS = {
    "baseline": {},
    "wider-domain": {"width_km": 96},
    "finer-cells": {"spacing_km": 1},
    "shorter-timestep": {"max_timestep_s": 2.5},
    "lateral-sponge": {},
}
RAIN_THRESHOLD_MM = 0.1


def lateral_sponge_deck(native, domain_width_m, strength, *, width_m=12000):
    """Write the sounding's winds and return lateral sponge settings."""
    inner_high_m = domain_width_m - width_m
    profile = native / "sponge_wind.txt"
    wind = np.loadtxt(native / "inflow.txt", skiprows=1, usecols=(0, 3, 4))
    np.savetxt(profile, wind, fmt="%.12g")
    settings = {
        "erf.sponge_type": "Input_Sponge",
        "erf.sponge_strength": strength,
        "erf.input_sponge_file": profile.name,
    }
    for axis in ("x", "y"):
        settings[f"erf.use_{axis}lo_sponge_damping"] = "true"
        settings[f"erf.use_{axis}hi_sponge_damping"] = "true"
        settings[f"erf.{axis}lo_sponge_end"] = width_m
        settings[f"erf.{axis}hi_sponge_start"] = inner_high_m
    return settings


def prepare_lateral_sponge(writer, strength):
    native = writer.directory / "native"
    settings = lateral_sponge_deck(native, writer.config.width_km * 1000, strength)
    profile = native / settings["erf.input_sponge_file"]
    deck = native / "inputs"
    with deck.open("a") as f:
        f.writelines(f"{key} = {value}\n" for key, value in settings.items())
    hashes = {
        path.name: sha256(path.read_bytes()).hexdigest() for path in (deck, profile)
    }
    writer.metadata["input_hashes"].update(hashes)
    writer.metadata["inputs_sha256"] = hashes[deck.name]
    writer.metadata["calibration"]["lateral_sponge"] = dict(
        width_km=settings["erf.xlo_sponge_end"] / 1000, strength_per_s=strength
    )


def run_trial(args):
    if args.sponge_strength is not None and (
        args.trial != "lateral-sponge"
        or not np.isfinite(args.sponge_strength)
        or args.sponge_strength <= 0
    ):
        raise ValueError("Supply a finite positive sponge strength for lateral-sponge")
    base = Atmosphere3DConfig(
        world=RunConfig(season="summer"),
        centre_x=0,
        centre_y=0,
        width_km=64,
        spacing_km=2,
        levels=48,
        hours=args.hours,
        sounding="storm",
        ranks=args.ranks,
        max_timestep_s=5,
        checkpoint_interval_s=3600,
    )
    terrain = sample_domain(base)
    surface_k = (
        float(np.mean(terrain["climate_temperature"] + 0.006 * terrain["elevation_m"]))
        + 273.15
    )
    bubble_km = base.width_km * np.random.default_rng(base.seed).uniform(
        -0.04, 0.04, size=2
    )
    backend = ERFBackend(replace(base, **TRIALS[args.trial]))
    writer = backend.prepare(
        args.output, sounding_temperature_k=surface_k, bubble_offset_km=bubble_km
    )
    writer.metadata["calibration"] = dict(
        trial=args.trial,
        reference_width_km=base.width_km,
        sounding_temperature_k=surface_k,
        bubble_offset_km=bubble_km.tolist(),
    )
    if args.trial == "lateral-sponge":
        prepare_lateral_sponge(writer, args.sponge_strength or 0.01)
    writer.save_metadata()
    last_quarter = -1

    def progress(seconds, total):
        nonlocal last_quarter
        quarter = int(seconds) // 900
        if quarter > last_quarter:
            print(f"{args.trial}: {seconds:g}/{total:g} s", flush=True)
            last_quarter = quarter

    backend.run(args.output, progress=progress)


def nearest_edge_km(run):
    west, east, south, north = run.terrain["extent"]
    x, y = run.terrain["x"], run.terrain["y"]
    dx = np.minimum(x - west, east - x)
    dy = np.minimum(y - south, north - y)
    return (
        np.minimum(dx[None, :], dy[:, None])
        * run.metadata["config"]["world"]["km_per_unit"]
    )


def rms(a):
    return float(np.sqrt(np.mean(np.square(a, dtype=float))))


def largest_patch_km2(amount, spacing):
    wet = amount >= RAIN_THRESHOLD_MM
    patches, _ = label(wet)
    return float(np.bincount(patches[wet]).max() * spacing**2) if wet.any() else 0.0


def inspect(run, end):
    start = run.times("surface")[0]
    spacing = run.metadata["config"]["spacing_km"]
    first = run.read(start, "surface")
    final = run.read(end, "surface")
    rain = final["precipitation_accumulated"] - first["precipitation_accumulated"]
    nearest = nearest_edge_km(run)
    peak = np.unravel_index(rain.argmax(), rain.shape)
    total = rain.sum()
    end_hour = final.get("hourly_precipitation")
    volume_times = [t for t in run.times() if start <= t <= end]
    return dict(
        path=str(run.directory),
        status=run.metadata["status"],
        engine=run.metadata["engine"],
        config=run.metadata["config"],
        surface_window_s=[start, end],
        peak_updraft_m_s=(
            max(float(run.read(t)["w"].max()) for t in volume_times)
            if volume_times
            else None
        ),
        latest_volume_s=volume_times[-1] if volume_times else None,
        mean_fallout_mm=float(rain.mean()),
        peak_fallout_mm=float(rain[peak]),
        peak_fallout_distance_from_boundary_km=(
            float(nearest[peak]) if total > 0 else None
        ),
        end_hour_largest_patch_km2=(
            largest_patch_km2(end_hour, spacing)
            if end_hour is not None and end - start >= 3600
            else None
        ),
        edge_bands=[
            dict(
                within_km=cutoff,
                area_fraction=float(band.mean()),
                fallout_fraction=float(rain[band].sum() / total) if total > 0 else None,
                pressure_change_rms_pa=rms(
                    final["absolute_pressure"][band] - first["absolute_pressure"][band]
                ),
                pressure_change_interior_rms_pa=(
                    rms(
                        final["absolute_pressure"][~band]
                        - first["absolute_pressure"][~band]
                    )
                    if not band.all()
                    else None
                ),
            )
            for cutoff in (4, 8, 10, 16, 24)
            if (band := nearest < cutoff).any()
        ],
    )


def core_slice(run, width, spacing):
    config = run.metadata["config"]
    dx = config["spacing_km"]
    margin = (config["width_km"] - width) / (2 * dx)
    ratio = round(spacing / dx)
    cells = round(width / spacing)
    if (
        margin < 0
        or cells < 1
        or not np.isclose(margin, round(margin))
        or not np.isclose(ratio, spacing / dx)
        or not np.isclose(cells, width / spacing)
    ):
        raise ValueError(f"Core does not align with the grids: {run.directory}")
    lo = round(margin)
    return np.s_[lo : lo + cells * ratio, lo : lo + cells * ratio], ratio, cells


def core_differences(seconds, field, reference):
    fallout = (
        field["precipitation_accumulated"] - reference["precipitation_accumulated"]
    )
    pressure = field["absolute_pressure"] - reference["absolute_pressure"]
    mean_pressure = float(pressure.mean())
    return dict(
        seconds=seconds,
        fallout_mae_mm=float(np.abs(fallout).mean()),
        pressure_change_difference_rms_pa=rms(pressure),
        pressure_change_mean_difference_pa=mean_pressure,
        pressure_change_pattern_difference_rms_pa=rms(pressure - mean_pressure),
        wind_change_difference_rms_m_s=rms(
            np.hypot(field["u"] - reference["u"], field["v"] - reference["v"])
        ),
    )


def compare_core(runs, width, end):
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Core width must be finite and positive")
    if len(runs) < 2:
        raise ValueError("Core comparison needs at least two archives")
    centres = [np.asarray(r.terrain["extent"]).reshape(2, 2).mean(axis=1) for r in runs]
    scales = [r.metadata["config"]["world"]["km_per_unit"] for r in runs]
    if (
        not np.allclose(centres, centres[0], rtol=0, atol=1e-10)
        or len(set(scales)) != 1
    ):
        raise ValueError("Core comparison needs the same map centre and map scale")
    spacing = max(r.metadata["config"]["spacing_km"] for r in runs)
    shared = sorted(set.intersection(*(set(r.times("surface")) for r in runs)))
    shared = [t for t in shared if t <= end]
    if len(shared) < 2 or shared[-1] != end:
        raise ValueError("Core comparison needs common start and end snapshots")
    keys = ("precipitation_accumulated", "absolute_pressure", "u", "v")
    results = []
    for i, run in enumerate(runs):
        section, ratio, cells = core_slice(run, width, spacing)

        def core(time):
            fields = run.read(time, "surface")
            return {
                key: fields[key][section]
                .reshape(cells, ratio, cells, ratio)
                .mean(axis=(1, 3), dtype=float)
                for key in keys
            }

        first = core(shared[0])
        series = [
            {key: array - first[key] for key, array in core(t).items()} for t in shared
        ]
        if i == 0:
            reference = series
        rain = series[-1]["precipitation_accumulated"]
        final = run.read(end, "surface")
        last_hour = final.get("hourly_precipitation")
        results.append(
            dict(
                path=str(run.directory),
                mean_fallout_mm=float(rain.mean()),
                peak_fallout_mm=float(rain.max()),
                end_hour_largest_patch_km2=(
                    largest_patch_km2(
                        last_hour[section]
                        .reshape(cells, ratio, cells, ratio)
                        .mean(axis=(1, 3)),
                        spacing,
                    )
                    if last_hour is not None and end - shared[0] >= 3600
                    else None
                ),
                series=[
                    core_differences(t, a, b)
                    for t, a, b in zip(shared, series, reference)
                ],
            )
        )
    return dict(width_km=width, comparison_spacing_km=spacing, runs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run one controlled storm trial")
    run.add_argument("trial", choices=tuple(TRIALS))
    run.add_argument("--ranks", type=int, default=1)
    run.add_argument("--hours", type=float, default=2)
    run.add_argument(
        "--sponge-strength", type=float, help="lateral damping rate in s⁻¹"
    )
    run.add_argument("--output", type=Path, required=True)
    measure = sub.add_parser("inspect", help="measure ERF archives at a common time")
    measure.add_argument("directories", type=Path, nargs="+")
    measure.add_argument("--through-seconds", type=int)
    measure.add_argument(
        "--core-km", type=float, help="compare centred physical interiors"
    )
    measure.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "run":
            run_trial(args)
            return
        runs = [AtmosphereRun(path) for path in args.directories]
        common = set.intersection(*(set(r.times("surface")) for r in runs))
        if args.through_seconds is not None:
            common &= {args.through_seconds}
        if not common:
            raise ValueError("No common surface snapshot at the requested time")
        end = max(common)
        result = dict(
            wet_hour_threshold_mm=RAIN_THRESHOLD_MM,
            runs=[inspect(r, end) for r in runs],
        )
        if args.core_km is not None:
            result["shared_core"] = compare_core(runs, args.core_km, end)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output, result)
    except (ValueError, OSError, FloatingPointError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
