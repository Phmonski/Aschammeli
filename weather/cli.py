"""Desktop launcher and reproducible batch workflow."""

import argparse
from datetime import datetime
import json
from pathlib import Path

from .config import ROOT, RunConfig, SEASONS, DEFAULT_KM_PER_UNIT
from .version import APP_TITLE, VERSION


def main(argv=None):
    parser = argparse.ArgumentParser(description=f"{APP_TITLE} — weather for Midgard")
    parser.add_argument("--version", action="version", version=f"{APP_TITLE} {VERSION}")
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("run", help="simulate and save hourly results")
    run.add_argument("--region", default="alba_chryseia")
    run.add_argument("--season", choices=SEASONS, default="spring")
    run.add_argument("--d20", type=int, default=10)
    run.add_argument("--hours", type=int, default=24)
    run.add_argument("--km-per-unit", type=float, default=DEFAULT_KM_PER_UNIT)
    run.add_argument("--elevation-metres", type=float, default=4500)
    run.add_argument("--resolution", type=int, choices=(1, 2, 4), default=1)
    run.add_argument("--start-hour", type=float, default=6)
    defaults = RunConfig()
    for option in (
        "sun_orbit_radius",
        "sun_patch_radius",
        "sun_mean_y",
        "sun_seasonal_shift",
        "sun_edge_fraction",
        "sun_year_days",
        "sun_tilt_degrees",
        "cloud_shading",
        "cloud_night_insulation",
        "solar_land_heating",
        "solar_water_heating",
        "land_thermal_hours",
        "water_thermal_hours",
        "prevailing_wind_kmh",
        "wind_drag_scale",
        "moisture_column_kg_m2",
        "circulation_hours",
        "synoptic_strength",
        "thermal_pressure_strength",
        "convection_strength",
        "portal_strength",
        "portal_temperature_c",
        "portal_cooling_hours",
        "d20_influence",
    ):
        run.add_argument(
            "--" + option.replace("_", "-"),
            type=float,
            default=getattr(defaults, option),
        )
    run.add_argument("--weather-seed", type=int, default=defaults.weather_seed)
    run.add_argument("--geography", default=str(ROOT / "generated_geography"))
    run.add_argument("--geography-config", default=str(ROOT / "geography_config.json"))
    run.add_argument("--output", type=Path)
    run.add_argument("--animation", type=Path)
    gui = sub.add_parser("gui", help="open the desktop viewer")
    gui.add_argument("directory", nargs="?", type=Path)
    query = sub.add_parser("query", help="weather at a map point and saved hour")
    query.add_argument("directory", type=Path)
    query.add_argument("--x", type=float, required=True)
    query.add_argument("--y", type=float, required=True)
    query.add_argument("--hour", type=int, required=True)
    export = sub.add_parser("animate", help="export a saved run to GIF or MP4")
    export.add_argument("directory", type=Path)
    export.add_argument("output", type=Path)
    from .plotting import FIELDS

    export.add_argument("--field", default="temperature", choices=tuple(FIELDS))
    export.add_argument(
        "--view", choices=("global", "continental", "local"), default="local"
    )
    export.add_argument("--fps", type=int, default=6)
    export.add_argument("--stride", type=int, default=1)
    sub.add_parser("regions", help="list available party regions")
    args = parser.parse_args(argv)
    try:
        if args.command in (None, "gui"):
            from .gui import launch

            launch(getattr(args, "directory", None))
        elif args.command == "regions":
            raw = json.loads((ROOT / "geography_config.json").read_text())
            for name in raw["LOCAL_REGIONS"]:
                print(name)
        elif args.command == "run":
            from .model import Simulation

            output = args.output or ROOT / "runs" / datetime.now().strftime(
                "%Y%m%d-%H%M%S-%f"
            )
            fields = {
                k: v
                for k, v in vars(args).items()
                if k not in ("command", "output", "animation")
            }
            simulation = Simulation(RunConfig(**fields))
            print(
                "Grids: "
                + ", ".join(
                    f"{s.name} {s.nx}×{s.ny}, dx={s.dx:g}" for s in simulation.specs
                ),
                flush=True,
            )
            simulation.run(
                output, progress=lambda h, n: print(f"Hour {h}/{n}", flush=True)
            )
            print(f"Saved {output}")
            if args.animation:
                from .results import WeatherRun
                from .plotting import export_animation

                export_animation(WeatherRun(output), args.animation)
        elif args.command == "query":
            from .results import WeatherRun

            print(
                json.dumps(
                    WeatherRun(args.directory).query(args.x, args.y, args.hour),
                    indent=2,
                )
            )
        elif args.command == "animate":
            from .results import WeatherRun
            from .plotting import export_animation

            print(
                export_animation(
                    WeatherRun(args.directory),
                    args.output,
                    args.field,
                    args.view,
                    args.fps,
                    args.stride,
                )
            )
    except (ValueError, OSError, FloatingPointError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
