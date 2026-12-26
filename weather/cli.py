"""Desktop launcher and batch commands for the 3D atmosphere."""

import argparse
import json
from pathlib import Path

from .atmosphere.cli import add_commands, handle
from .config import ROOT
from .version import APP_TITLE, VERSION


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=f"{APP_TITLE} — 3D weather for Midgard"
    )
    parser.add_argument("--version", action="version", version=f"{APP_TITLE} {VERSION}")
    sub = parser.add_subparsers(dest="command")
    add_commands(sub)
    gui = sub.add_parser("gui", help="start a forecast or open the 3D viewer")
    gui.add_argument("directory", nargs="?", type=Path)
    sub.add_parser("regions", help="list available regions")
    args = parser.parse_args(argv)
    try:
        if args.command in (None, "gui"):
            from .atmosphere.gui import launch

            launch(getattr(args, "directory", None))
        elif args.command == "regions":
            regions = json.loads((ROOT / "geography_config.json").read_text())
            print("\n".join(regions["LOCAL_REGIONS"]))
        else:
            handle(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
