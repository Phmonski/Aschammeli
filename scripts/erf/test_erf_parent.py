"""Compare a coarse 3D parent with fixed and frozen lateral boundary controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.erf.calibrate_atmosphere import compare_core, core_slice, inspect
from scripts.erf.check_erf_boundaries import (
    CADENCE_S,
    END_S,
    INCIDENT_THROUGH_S,
    RETURN_FROM_S,
    WIDTH_KM,
    dry_configuration,
    pulse_inputs,
    pulse_pressure,
)
from weather.atmosphere.archive import AtmosphereRun, atomic_json
from weather.atmosphere.backend import ERFBackend, completed_native_outputs
from weather.atmosphere.config import Atmosphere3DConfig

REPLAY_FIELDS = "density theta velocity qv qc"


def write_deck(path, settings):
    path.write_text("".join(f"{key} = {value}\n" for key, value in settings.items()))


def run_command(command, directory):
    print(f"Starting {directory.name}", flush=True)
    with (directory / "engine.log").open("w") as log:
        result = subprocess.run(
            command, cwd=directory, stdout=log, stderr=subprocess.STDOUT
        )
    if result.returncode:
        raise RuntimeError(f"{directory.name} failed. See {directory / 'engine.log'}")


def wet_reference(path, engine):
    archive = AtmosphereRun(path)
    config = Atmosphere3DConfig.from_dict(archive.metadata["config"])
    calibration = archive.metadata.get("calibration", {})
    if not {"sounding_temperature_k", "bubble_offset_km"} <= calibration.keys():
        raise ValueError(
            "Wet reference must record its sounding and warm-bubble location"
        )
    if config.width_km != 64 or config.spacing_km != 2:
        raise ValueError("Wet reference must use a 64 km domain with 2 km cells")
    return archive, replace(config, ranks=1, engine_path=str(engine)), calibration


def prepare_wet(config, calibration, path):
    backend = ERFBackend(config)
    writer = backend.prepare(
        path,
        sounding_temperature_k=calibration["sounding_temperature_k"],
        bubble_offset_km=calibration["bubble_offset_km"],
    )
    return backend, writer


def create_parent(args):
    if args.case == "dry":
        config = dry_configuration(args.engine_path, 112, 4, END_S + 2 * CADENCE_S)
        args.output.mkdir(parents=True, exist_ok=False)
        settings = pulse_inputs(config, args.output)
        settings["erf.plot_vars_1"] = (
            "pressure density theta x_velocity y_velocity z_velocity qv qc"
        )
        write_deck(args.output / "inputs", settings)
        run_command([args.engine_path, "inputs"], args.output)
    else:
        reference, config, calibration = wet_reference(args.reference, args.engine_path)
        duration = reference.hours * 3600 + 120
        config = replace(
            config,
            width_km=128,
            spacing_km=4,
            hours=duration / 3600,
            surface_interval_s=120,
            volume_interval_s=120,
        )
        backend, writer = prepare_wet(config, calibration, args.output)
        writer.metadata["calibration"] = dict(calibration, trial="wet-parent")
        writer.save_metadata()
        backend.run(args.output)


def export_planes(root, parent_native, engine, config):
    completed, _ = completed_native_outputs(parent_native / "engine.log")
    plots = sorted(
        (p for p in parent_native.glob("volume[0-9]*") if p.name in completed),
        key=lambda p: int(p.name.removeprefix("volume")),
    )
    if len(plots) < 3:
        raise ValueError(
            f"The parent needs at least three completed volumes: {parent_native}"
        )
    manifest = root / "parent-volumes.txt"
    manifest.write_text("".join(f"{path.resolve()}\n" for path in plots))
    dynamic = root / "dynamic-planes"
    command = [
        engine.with_name("midgard_extract"),
        "--boundary-planes",
        manifest,
        dynamic,
        str(config.cells),
        str(config.width_km * 1000),
    ]
    run_command(command, root)
    timestamps = np.loadtxt(dynamic / "time.dat", ndmin=2)
    if timestamps[0, 1] != 0 or timestamps[-1, 1] <= config.hours * 3600:
        raise ValueError(
            "The parent boundary series must start at zero and extend past the child end time"
        )

    # Keep the cadence, decoder, and first state identical. Only the time
    # variation differs, so this control isolates the effect of parent evolution.
    frozen = root / "frozen-planes"
    frozen.mkdir()
    (frozen / "time.dat").write_bytes((dynamic / "time.dat").read_bytes())
    first = dynamic / f"bndry_output{int(timestamps[0, 0]):05d}"
    for step in timestamps[:, 0]:
        (frozen / f"bndry_output{int(step):05d}").symlink_to(
            os.path.relpath(first, frozen), target_is_directory=True
        )
    return dynamic, frozen


def use_replay(settings, directory, planes, sides, outlet_anchor=False):
    settings.update(
        {
            "midgard.sounding_boundary": str(outlet_anchor).lower(),
            "erf.input_bndry_planes": "1",
            "erf.bndry_file": os.path.relpath(planes, directory),
            "erf.bndry_input_var_names": REPLAY_FIELDS,
        }
    )
    if outlet_anchor:
        settings["midgard.replayed_faces"] = " ".join(
            str(int(side in sides)) for side in ("xlo", "xhi", "ylo", "yhi")
        )
    for side in sides:
        settings[f"{side}.type"] = "Inflow"


def boundary_hashes(planes, relative_to):
    hashes = {}
    cache = {}
    files = [planes / "time.dat"]
    for snapshot in sorted(planes.glob("bndry_output*")):
        files.extend(p for p in snapshot.rglob("*") if p.is_file())
    for path in files:
        physical_file = path.resolve()
        if physical_file not in cache:
            cache[physical_file] = sha256(path.read_bytes()).hexdigest()
        hashes[os.path.relpath(path, relative_to)] = cache[physical_file]
    return hashes


def dry_children(args, config, planes):
    controls = json.loads(args.reference.read_text())
    times = np.arange(0, END_S + 1, CADENCE_S)
    if list(controls["times_s"]) != times.tolist():
        raise ValueError(
            "The dry reference archive needs the same snapshot times as the children"
        )
    reference = np.array(controls["pressure_change_pa"]["wide-reference"])

    def run_child(item):
        name, source = item
        directory = args.output / name
        settings = pulse_inputs(config, directory)
        use_replay(settings, directory, source, ("xlo",))
        write_deck(directory / "inputs", settings)
        run_command([args.engine_path, "inputs"], directory)
        return pulse_pressure(
            directory, config, args.engine_path.with_name("midgard_extract")
        )

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        replayed = list(pool.map(run_child, planes.items()))
    series = dict(
        wide_reference=reference,
        fixed_sounding=np.array(controls["pressure_change_pa"]["midgard-anchored"]),
        **dict(zip(planes, replayed)),
    )
    early = times <= INCIDENT_THROUGH_S
    late = times >= RETURN_FROM_S
    incident = float(np.max(np.abs(reference[early])))
    return dict(
        times_s=times.tolist(),
        reference_incident_peak_pa=incident,
        early_window_s=[0, INCIDENT_THROUGH_S],
        later_window_s=[RETURN_FROM_S, END_S],
        pressure_change_pa={key: a.tolist() for key, a in series.items()},
        comparisons={
            key: dict(
                early_max_difference_pa=float(
                    np.max(np.abs(a[early] - reference[early]))
                ),
                later_peak_difference_pa=float(
                    np.max(np.abs(a[late] - reference[late]))
                ),
            )
            for key, a in series.items()
            if key != "wide_reference"
        },
    )


def dry_mass(fields, section=np.s_[:, :]):
    density = fields["density"][(slice(None), *section)].astype(float)
    volume = fields["cell_volume"][(slice(None), *section)]
    return float(np.sum(density * volume, dtype=float))


def write_parent_outlets(path, parent, reference, config):
    parent_spacing = parent.metadata["config"]["spacing_km"]
    section, _, _ = core_slice(parent, config.width_km, parent_spacing)
    _, east, _, north = reference.terrain["extent"]
    half_cell = config.spacing_km / (2 * config.world.km_per_unit)
    x, y = reference.terrain["x"], reference.terrain["y"]
    points = np.concatenate(
        [
            np.column_stack((y, np.full_like(y, east + half_cell))),
            np.column_stack((np.full_like(x, north + half_cell), x)),
        ]
    )
    times = parent.times()
    if len(times) < 3 or times[0] != 0 or times[-1] <= config.hours * 3600:
        raise ValueError("Outlet snapshots must start at zero and span the child run")
    initial_parent_mass = dry_mass(parent.read(0), section)
    initial_child_mass = dry_mass(reference.read(0))
    if (
        min(initial_parent_mass, initial_child_mass) <= 0
        or not np.isfinite([initial_parent_mass, initial_child_mass]).all()
    ):
        raise ValueError(
            "Initial parent and child air mass must be finite and positive"
        )
    with path.open("w") as tape:
        tape.write(
            f"{config.cells} {config.levels} {len(times)} {initial_child_mass:.17g}\n"
        )
        for seconds in times:
            fields = parent.read(seconds)
            mass_ratio = dry_mass(fields, section) / initial_parent_mass
            data = np.stack(
                (fields["height_msl"], fields["absolute_pressure"]), axis=-1
            )
            sample = RegularGridInterpolator(
                (parent.terrain["y"], parent.terrain["x"]), np.moveaxis(data, 0, 2)
            )(points)
            if not np.isfinite(sample).all() or not np.isfinite(mass_ratio):
                raise ValueError(
                    f"Invalid parent pressure or mass at {seconds:g} seconds"
                )
            tape.write(f"{seconds:.17g} {mass_ratio:.17g}\n")
            np.savetxt(tape, sample.reshape(-1, 2), fmt="%.12g")


def wet_children(args, reference, config, calibration, planes, parent):
    outlet_file = None
    if args.parent_outlets:
        outlet_file = args.output / "parent-outlet-pressure.txt"
        write_parent_outlets(outlet_file, parent, reference, config)
        outlet_digest = sha256(outlet_file.read_bytes()).hexdigest()
        dynamic = planes["time_varying_parent"]
        if args.mass_feedback_gain is None:
            variants = [
                ("parent_pressure", dynamic, 0),
                ("parent_pressure_with_mass_feedback", dynamic, 1),
            ]
        else:
            variants = [
                ("parent_pressure_with_mass_feedback", dynamic, args.mass_feedback_gain)
            ]
    else:
        variants = [(name, source, 0) for name, source in planes.items()]

    def run_child(item):
        name, source, mass_feedback_gain = item
        destination = args.output / name
        _, writer = prepare_wet(config, calibration, destination)
        native = destination / "native"
        deck = native / "inputs"
        settings = dict(line.split(" = ", 1) for line in deck.read_text().splitlines())
        use_replay(
            settings,
            native,
            source,
            ("xlo", "ylo"),
            args.outlet_anchor or args.parent_outlets,
        )
        if outlet_file:
            outlet_path = os.path.relpath(outlet_file, native)
            settings["midgard.parent_outlet_file"] = outlet_path
            settings["midgard.parent_mass_feedback"] = str(
                mass_feedback_gain > 0
            ).lower()
            if mass_feedback_gain:
                settings["midgard.parent_mass_feedback_gain"] = str(mass_feedback_gain)
            writer.metadata["input_hashes"][outlet_path] = outlet_digest
        write_deck(deck, settings)
        digest = sha256(deck.read_bytes()).hexdigest()
        writer.metadata["inputs_sha256"] = digest
        writer.metadata["input_hashes"]["inputs"] = digest
        writer.metadata["input_hashes"].update(boundary_hashes(source, native))
        writer.metadata["calibration"] = dict(
            calibration,
            trial=name,
            boundary_planes=settings["erf.bndry_file"],
            sounding_pressure_at_outlets=args.outlet_anchor,
            parent_pressure_at_outlets=args.parent_outlets,
            outlet_mass_feedback=mass_feedback_gain > 0,
            outlet_mass_feedback_gain=mass_feedback_gain,
        )
        writer.save_metadata()
        run_command(
            [
                sys.executable,
                ROOT / "aschammeli.py",
                "run-3d",
                "--prepared",
                destination,
            ],
            destination,
        )
        run = AtmosphereRun(destination)
        if run.metadata["status"] != "complete" or run.hours != config.hours:
            raise RuntimeError(f"Incomplete child forecast: {destination}")
        return run

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        runs = [reference, *pool.map(run_child, variants)]
    end = round(config.hours * 3600)
    result = dict(
        runs=[inspect(run, end) for run in runs],
        shared_core=compare_core(runs, 32, end),
    )
    if args.parent_outlets and len(runs) == 3:
        result["mass_feedback_vs_pressure_only_core"] = compare_core(runs[1:], 32, end)
    elif not args.parent_outlets:
        result["time_varying_vs_frozen_core"] = compare_core(
            [runs[2], runs[1]], 32, end
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("parent", "replay"))
    parser.add_argument("case", choices=("dry", "wet"))
    parser.add_argument(
        "--parent", type=Path, help="completed coarse parent directory for replay"
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="dry pulse summary or fixed-sounding storm archive",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine-path", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--through-seconds", type=int, help="end a wet replay at a saved control time"
    )
    outlets = parser.add_mutually_exclusive_group()
    outlets.add_argument(
        "--outlet-anchor",
        action="store_true",
        help="keep sounding pressure on wet replay outlets",
    )
    outlets.add_argument(
        "--parent-outlets",
        action="store_true",
        help="replay parent pressure on wet outlets, with and without mass feedback",
    )
    parser.add_argument(
        "--mass-feedback-gain",
        type=float,
        help="run a single feedback case at this gain with --parent-outlets",
    )
    args = parser.parse_args()
    if args.jobs not in (1, 2):
        parser.error("Jobs must be 1 or 2")
    if args.mass_feedback_gain is not None and (
        not args.parent_outlets
        or not np.isfinite(args.mass_feedback_gain)
        or args.mass_feedback_gain <= 0
    ):
        parser.error(
            "Mass feedback gain must be finite, positive and used with --parent-outlets"
        )
    wet_replay = args.stage == "replay" and args.case == "wet"
    if (
        args.outlet_anchor or args.parent_outlets or args.through_seconds is not None
    ) and not wet_replay:
        parser.error("Outlet settings and through-seconds apply to wet replay")
    if (args.stage == "replay" and args.parent is None) or (
        (args.stage == "replay" or args.case == "wet") and args.reference is None
    ):
        parser.error(
            "Supply --parent and --reference for replay, and --reference for a wet parent"
        )
    args.engine_path = args.engine_path.resolve()
    args.output = args.output.resolve()
    try:
        provenance = ERFBackend(
            Atmosphere3DConfig(engine_path=str(args.engine_path))
        ).provenance()
        if args.stage == "parent":
            create_parent(args)
            return
        if args.case == "dry":
            config = dry_configuration(args.engine_path, WIDTH_KM)
            parent_native = args.parent
        else:
            reference, config, calibration = wet_reference(
                args.reference, args.engine_path
            )
            if args.through_seconds is not None:
                if (
                    args.through_seconds not in reference.times("surface")
                    or not 0 < args.through_seconds <= reference.hours * 3600
                ):
                    raise ValueError(
                        "Wet replay must end at a saved control time after zero"
                    )
                config = replace(config, hours=args.through_seconds / 3600)
            parent = AtmosphereRun(args.parent)
            if (
                parent.metadata["status"] != "complete"
                or reference.metadata["status"] != "complete"
            ):
                raise ValueError(
                    "Wet replay needs complete parent and fixed-sounding archives"
                )
            parent_config = Atmosphere3DConfig.from_dict(parent.metadata["config"])
            shared = ("centre_x", "centre_y", "levels", "top_m")
            if any(
                getattr(parent_config, key) != getattr(config, key) for key in shared
            ) or (parent_config.world.km_per_unit != config.world.km_per_unit):
                raise ValueError(
                    "Parent and child must share the centre, scale and vertical grid"
                )
            parent_native = args.parent / "native"
        args.output.mkdir(parents=True, exist_ok=False)
        dynamic, frozen = export_planes(
            args.output, parent_native, args.engine_path, config
        )
        planes = {"time_varying_parent": dynamic, "frozen_parent": frozen}
        if args.case == "dry":
            result = dry_children(args, config, planes)
        else:
            result = wet_children(args, reference, config, calibration, planes, parent)
        atomic_json(
            args.output / "summary.json",
            dict(
                engine=provenance,
                parent=str(args.parent.resolve()),
                inflow_faces=["xlo"] if args.case == "dry" else ["xlo", "ylo"],
                sounding_pressure_at_outlets=args.outlet_anchor,
                parent_pressure_at_outlets=args.parent_outlets,
                **result,
            ),
        )
        print(f"Saved {args.output / 'summary.json'}")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
