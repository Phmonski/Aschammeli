"""Commands for running and exploring the 3D atmosphere."""

from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path

from ..config import ROOT, RunConfig, SEASONS
from .config import Atmosphere3DConfig


def add_commands(sub):
    p = sub.add_parser("run-3d", help="simulate and save a local ERF forecast")
    for name, kind in (
        ("centre_x", float),
        ("centre_y", float),
        ("width_km", float),
        ("spacing_km", float),
        ("levels", int),
        ("top_m", float),
        ("hours", float),
        ("turning_rate_s", float),
        ("cfl", float),
        ("max_timestep_s", float),
        ("seed", int),
        ("ranks", int),
        ("surface_interval_s", int),
        ("volume_interval_s", int),
        ("checkpoint_interval_s", int),
    ):
        p.add_argument("--" + name.replace("_", "-"), type=kind)
    p.add_argument("--sounding", choices=("d20", "fair", "storm"))
    p.add_argument("--engine-path")
    p.add_argument("--region")
    p.add_argument("--season", choices=SEASONS)
    p.add_argument("--d20", type=int)
    p.add_argument(
        "--world-config",
        type=Path,
        help="JSON world settings for geography and thermal forcing",
    )
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--resume", type=Path, help="resume latest checkpoint in an existing run"
    )
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--prepared", type=Path, help="execute a previously prepared run")
    p.add_argument(
        "--no-forcing",
        action="store_true",
        help="disable Midgard heating/cooling for validation",
    )
    p.add_argument(
        "--flat-terrain", action="store_true", help="flat terrain validation case"
    )
    q = sub.add_parser(
        "query-3d", help="query a saved 3D time, altitude, or vertical profile"
    )
    q.add_argument("directory", type=Path)
    q.add_argument("--x", required=True, type=float)
    q.add_argument("--y", required=True, type=float)
    q.add_argument("--seconds", required=True, type=float)
    q.add_argument("--altitude-m", type=float)
    q.add_argument("--profile", action="store_true")
    v = sub.add_parser("view-3d", help="maps and profiles for a saved 3D atmosphere")
    v.add_argument("directory", type=Path)


def handle(args):
    from .archive import AtmosphereRun

    if args.command == "view-3d":
        from .gui import launch

        launch(args.directory)
        return
    if args.command == "query-3d":
        run = AtmosphereRun(args.directory)
        result = (
            run.profile(args.x, args.y, args.seconds)
            if args.profile
            else run.query(
                args.x, args.y, seconds=args.seconds, altitude_m=args.altitude_m
            )
        )
        print(
            json.dumps(result, default=lambda a: a.tolist(), allow_nan=False, indent=2)
        )
        return
    from .backend import ERFBackend

    if args.resume or args.prepared:
        if args.resume and args.prepared:
            raise ValueError("Choose either --resume or --prepared")
        config = Atmosphere3DConfig.from_dict(
            AtmosphereRun(args.resume or args.prepared).metadata["config"]
        )
        if args.output is not None or args.prepare_only:
            raise ValueError(
                "--resume/--prepared cannot be combined with --output or --prepare-only"
            )
        output = args.resume or args.prepared
    else:
        config = Atmosphere3DConfig()
        output = args.output or ROOT / "runs" / datetime.now().strftime(
            "3d-%Y%m%d-%H%M%S-%f"
        )
    world = config.world
    if args.world_config:
        world = RunConfig.from_dict(json.loads(args.world_config.read_text()))
    world = replace(
        world,
        **{
            k: getattr(args, k)
            for k in ("region", "season", "d20")
            if getattr(args, k) is not None
        },
    )
    updates = {
        k: getattr(args, k)
        for k in config.__dataclass_fields__
        if k != "world" and hasattr(args, k) and getattr(args, k) is not None
    }
    if args.no_forcing:
        updates["forcing"] = False
    if args.flat_terrain:
        updates["terrain"] = False
    config = replace(config, world=world, **updates)
    backend = ERFBackend(config)
    print(
        f"Local 3D: {config.cells} × {config.cells} × {config.levels}; dx={config.spacing_km:g} km",
        flush=True,
    )
    if args.prepare_only:
        backend.prepare(output)
        print(f"Prepared {output}")
    else:
        last = [-1]

        def progress(seconds, total):
            minute = int(seconds // 60)
            if minute != last[0]:
                print(f"Simulation {seconds:g}/{total:g} seconds", flush=True)
                last[0] = minute

        backend.run(output, progress=progress, resume=bool(args.resume))
        print(f"Saved {output}")
