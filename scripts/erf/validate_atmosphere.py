#!/usr/bin/env python3
"""Report physical fields, sampled budgets and cost of a completed 3D run."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from weather.atmosphere.diagnostics import report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    result = report(args.directory)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("series", "engine")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
