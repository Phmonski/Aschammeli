"""Serialization helpers for portable NumPy geography products."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from .grids import GeographyGrid


def save_arrays(filename: str | Path, arrays: Mapping[str, NDArray[Any]]) -> None:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def save_grid(filename: str | Path, grid: GeographyGrid) -> None:
    save_arrays(filename, grid.arrays)


def save_metadata(filename: str | Path, metadata: Mapping[str, Any]) -> None:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
