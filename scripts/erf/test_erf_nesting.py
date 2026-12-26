"""Run the matched Midgard storm on a native ERF nest or a uniform fine grid."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.erf.test_erf_parent import prepare_wet, wet_reference, write_deck
from weather.atmosphere.prepare import erf_inputs, prepare_files

OUTER_KM = 128
OUTER_SPACING_KM = 4


def prepare_nest(config, calibration, path):
    backend, writer = prepare_wet(config, calibration, path)
    native = path / "native"
    coarse = replace(config, width_km=OUTER_KM, spacing_km=OUTER_SPACING_KM)
    fine = replace(config, width_km=OUTER_KM)
    surface_temp = calibration["sounding_temperature_k"]
    lower = (OUTER_KM - config.width_km) // (2 * OUTER_SPACING_KM)
    upper = coarse.cells - lower - 1
    with TemporaryDirectory(prefix="erf-nest-inputs-") as scratch:
        staging = Path(scratch)
        coarse_terrain, profile = prepare_files(
            coarse, staging / "coarse", sounding_temperature_k=surface_temp
        )
        prepare_files(fine, staging / "fine", sounding_temperature_k=surface_temp)
        shutil.copyfile(staging / "coarse/surface.txt", native / "surface.txt")
        shutil.copyfile(staging / "fine/surface.txt", native / "surface_fine.txt")
        shutil.copyfile(staging / "fine/terrain.txt", native / "terrain.txt")
    deck = erf_inputs(
        coarse,
        coarse_terrain,
        profile,
        bubble_offset_km=calibration["bubble_offset_km"],
    )
    settings = dict(line.split(" = ", 1) for line in deck.splitlines())
    settings.update(
        {
            "amrex.async_out": "false",
            "amr.max_level": "1",
            "amr.ref_ratio_vect": "2 2 1",
            "erf.dt_ref_ratio": "1",
            "erf.coupling_type": "TwoWay",
            "erf.refinement_indicators": "local",
            "erf.local.in_box_lo_indices_crse": f"{lower} {lower}",
            "erf.local.in_box_hi_indices_crse": f"{upper} {upper}",
            "erf.local.max_level": "1",
            "midgard.refined_surface_files": "surface_fine.txt",
        }
    )
    write_deck(native / "inputs", settings)
    writer.metadata["native_plot_level"] = 1
    writer.metadata["coarse_config"] = coarse.to_dict()
    writer.metadata["fine_index_origin"] = [2 * lower, 2 * lower, 0]
    writer.metadata["interpretation"] = (
        "Fine level of a static two-way ERF nest inside a 128 km parent. "
        "Surface air fields are the lowest model layer."
    )
    writer.metadata["input_hashes"] = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in native.iterdir()
        if p.is_file()
    }
    writer.metadata["inputs_sha256"] = writer.metadata["input_hashes"]["inputs"]
    return backend, writer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("nested", "uniform-fine"))
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--engine-path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--nest-width-km", default=64, type=int)
    parser.add_argument("--through-seconds", type=int)
    args = parser.parse_args()
    try:
        reference, config, calibration = wet_reference(
            args.reference, args.engine_path.resolve()
        )
        if reference.metadata["status"] != "complete":
            raise ValueError("Use a complete 64 km storm archive as the reference")
        end = (
            args.through_seconds
            if args.through_seconds is not None
            else reference.hours * 3600
        )
        if (
            end <= 0
            or end not in reference.times("surface")
            or end not in reference.times()
        ):
            raise ValueError(
                "End time must match a saved surface and volume time in the reference"
            )
        config = replace(config, hours=end / 3600, checkpoint_interval_s=1800)
        if args.case == "nested":
            width = args.nest_width_km
            margin = (OUTER_KM - width) / 2
            if width < 32 or margin < 4 * OUTER_SPACING_KM or margin % OUTER_SPACING_KM:
                raise ValueError(
                    "The centre-aligned nest must span at least 32 km and leave four coarse cells on each side"
                )
            backend, writer = prepare_nest(
                replace(config, width_km=width), calibration, args.output
            )
        else:
            backend, writer = prepare_wet(
                replace(config, width_km=OUTER_KM), calibration, args.output
            )
        writer.metadata["calibration"] = dict(calibration, trial=args.case)
        writer.save_metadata()
        previous = -1

        def progress(seconds, total):
            nonlocal previous
            period = int(seconds // config.surface_interval_s)
            if period != previous:
                print(f"{args.case}: {seconds:g}/{total:g} s", flush=True)
                previous = period

        backend.run(args.output, progress=progress)
        print(f"Completed {args.output}")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
