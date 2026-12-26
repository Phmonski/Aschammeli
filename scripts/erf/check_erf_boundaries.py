"""Measure the dry pressure wave returned by three ERF lateral boundary treatments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from weather.atmosphere.archive import atomic_json
from weather.atmosphere.backend import ERFBackend, extract
from weather.atmosphere.config import Atmosphere3DConfig
from weather.atmosphere.prepare import erf_inputs, prepare_files

WIDTH_KM = 64
SPACING_KM = 2
CADENCE_S = 2
END_S = 84
INCIDENT_THROUGH_S = 40
RETURN_FROM_S = 50
PROBE_X_KM = 9  # measured from the west edge of the 64 km domain
PULSE_X_KM = 16
PULSE_RADIUS_KM = 6
PULSE_PRESSURE_FRACTION = 0.001
CASES = {
    "wide-reference": (112, "Outflow", True),
    "midgard-anchored": (WIDTH_KM, "Outflow", True),
    "erf-outflow": (WIDTH_KM, "Outflow", False),
    "erf-open": (WIDTH_KM, "Open", False),
}


def dry_configuration(engine, width, spacing=SPACING_KM, seconds=END_S):
    return Atmosphere3DConfig(
        centre_x=0,
        centre_y=0,
        width_km=width,
        spacing_km=spacing,
        levels=24,
        top_m=12000,
        hours=seconds / 3600,
        ranks=1,
        engine_path=str(engine),
        max_timestep_s=1,
        forcing=False,
        terrain=False,
        surface_interval_s=CADENCE_S,
        volume_interval_s=CADENCE_S,
        checkpoint_interval_s=seconds,
    )


def pulse_inputs(config, directory, anchored=True):
    terrain, profile = prepare_files(config, directory)
    profile[:, 1] = 320
    profile[:, 2:] = 0
    for filename in ("sounding.txt", "inflow.txt"):
        np.savetxt(directory / filename, profile, header="1013.25 320 0", comments="")
    # The wider reference adds padding on all sides. Its pulse and probe keep
    # the same physical positions as in the 64 km cases.
    padding = (config.width_km - WIDTH_KM) / 2
    settings = dict(
        line.split(" = ", 1)
        for line in erf_inputs(config, terrain, profile).splitlines()
    )
    settings.update(
        {
            "max_step": "3000",
            "midgard.enabled": str(anchored).lower(),
            "midgard.pressure_pulse_fraction": str(PULSE_PRESSURE_FRACTION),
            "midgard.pressure_pulse_x": str((PULSE_X_KM + padding) * 1000),
            "midgard.pressure_pulse_radius": str(PULSE_RADIUS_KM * 1000),
            "erf.les_type": "None",
            "erf.pbl_type": "None",
            "erf.use_coriolis": "false",
            "erf.rayleigh_damp_W": "false",
            "erf.plot_vars_1": "pressure",
            "erf.plot2d_per_1": "-1",
            "erf.check_per": "-1",
            "zlo.type": "SlipWall",
        }
    )
    return settings


def run_case(root, engine, name):
    width, boundary, anchored = CASES[name]
    directory = root / name
    config = dry_configuration(engine, width)
    settings = pulse_inputs(config, directory, anchored)
    for side in ("xlo", "xhi", "ylo", "yhi"):
        settings[f"{side}.type"] = boundary
    (directory / "inputs").write_text(
        "".join(f"{key} = {value}\n" for key, value in settings.items())
    )
    print(f"Starting {name}", flush=True)
    with (directory / "engine.log").open("w") as log:
        result = subprocess.run(
            [engine, "inputs"], cwd=directory, stdout=log, stderr=subprocess.STDOUT
        )
    if result.returncode:
        raise RuntimeError(f"{name} failed. See {directory / 'engine.log'}")

    return pulse_pressure(directory, config, engine.with_name("midgard_extract"))


def pulse_pressure(directory, config, extractor):
    padding = (config.width_km - WIDTH_KM) / 2
    x_index = int((PROBE_X_KM + padding) / config.spacing_km)
    y = config.cells // 2
    pressure = {}
    for plot in sorted(directory.glob("volume[0-9]*")):
        seconds, fields = extract(plot, extractor)
        field = fields["pressure"]
        if not np.isfinite(field).all():
            raise RuntimeError(f"Non-finite pressure in {plot}")
        pressure[seconds] = float(field[0, y - 1 : y + 1, x_index].mean())
    times = np.arange(0, round(config.hours * 3600) + 1, config.volume_interval_s)
    if set(pressure) != set(times):
        raise RuntimeError(f"Missing or off-cadence pressure snapshots in {directory}")
    return np.array([pressure[t] - pressure[0] for t in times])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--engine-path", type=Path, default=Atmosphere3DConfig().engine()
    )
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Jobs must be positive")
    engine = args.engine_path.resolve()
    try:
        provenance = ERFBackend(
            Atmosphere3DConfig(engine_path=str(engine))
        ).provenance()
        args.output.mkdir(parents=True, exist_ok=False)
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(CASES))) as pool:
            values = list(pool.map(partial(run_case, args.output, engine), CASES))
        times = np.arange(0, END_S + 1, CADENCE_S)
        reference = values[0]
        before = times <= INCIDENT_THROUGH_S
        after = np.flatnonzero(times >= RETURN_FROM_S)
        incident_peak = float(np.max(np.abs(reference[before])))
        if incident_peak < 1:
            raise RuntimeError(
                "The reference pulse was not detected. Rebuild ERF with the pressure-pulse hook."
            )
        comparisons = {}
        for name, series in zip(list(CASES)[1:], values[1:]):
            excess = series - reference
            peak = after[np.argmax(np.abs(excess[after]))]
            comparisons[name] = dict(
                early_max_difference_pa=float(np.max(np.abs(excess[before]))),
                returned_peak_difference_pa=float(excess[peak]),
                returned_peak_time_s=int(times[peak]),
                ratio_to_incident_peak=float(abs(excess[peak]) / incident_peak),
            )
        atomic_json(
            args.output / "summary.json",
            dict(
                engine=provenance,
                spacing_km=SPACING_KM,
                probe_from_narrow_west_edge_km=PROBE_X_KM,
                pulse_from_narrow_west_edge_km=PULSE_X_KM,
                pulse_half_width_km=PULSE_RADIUS_KM,
                pulse_pressure_fraction=PULSE_PRESSURE_FRACTION,
                incident_through_s=INCIDENT_THROUGH_S,
                return_from_s=RETURN_FROM_S,
                reference_incident_peak_pa=incident_peak,
                times_s=times.tolist(),
                pressure_change_pa={
                    name: data.tolist() for name, data in zip(CASES, values)
                },
                comparisons=comparisons,
            ),
        )
        print(f"Saved {args.output / 'summary.json'}")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
