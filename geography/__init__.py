"""Canonical geography preprocessing and query API for Midgard."""

from .config import (
    DetailedMapConfig,
    GeographyConfig,
    GridBounds,
    ImagePolygonConfig,
    MountainChainConfig,
    LocalRegionConfig,
)
from .coordinates import SvgWorldTransform
from .extraction import TERRAIN_CLASSES, build_canonical
from .grids import GeographyGrid, MidgardGeography

__all__ = [
    "GeographyConfig",
    "DetailedMapConfig",
    "GeographyGrid",
    "GridBounds",
    "ImagePolygonConfig",
    "MountainChainConfig",
    "LocalRegionConfig",
    "MidgardGeography",
    "SvgWorldTransform",
    "TERRAIN_CLASSES",
    "build_canonical",
]
