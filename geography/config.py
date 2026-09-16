"""Configuration and safe reuse of geometry constants from the weather model."""

from __future__ import annotations

import ast
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GridBounds:
    """Axis-aligned world-coordinate grid bounds."""

    x0: float
    y0: float
    width: float
    height: float


@dataclass(frozen=True)
class LocalRegionConfig:
    """Named Level-2 region derived from one or more SVG image footprints."""

    name: str
    source_labels: tuple[str, ...]
    margin: float


@dataclass(frozen=True)
class ImagePolygonConfig:
    """Named biome polygon in normalized detailed-map image coordinates."""

    name: str
    points: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class MountainChainConfig:
    """Placement guide for organic relief in normalized detailed-map coordinates."""

    name: str
    points: tuple[tuple[float, float], ...]
    width: float
    peak: float


@dataclass(frozen=True)
class DetailedMapConfig:
    """A detailed raster registered through an existing SVG image footprint."""

    name: str
    filename: Path
    source_label: str
    usable_rect: tuple[float, float, float, float]
    mountain_ranges: tuple[MountainChainConfig, ...] = ()
    forest_swamp_region: ImagePolygonConfig | None = None


@dataclass(frozen=True)
class GeographyConfig:
    """All parameters needed for deterministic geography generation."""

    source_svg: Path
    watercolor_map: Path
    simulation_file: Path
    overrides_file: Path | None
    world_radius: float
    svg_world_center_x: float
    svg_world_center_y: float
    svg_world_radius: float
    canonical_dx: float
    source_render_width: int
    global_dx: float
    continent_x0: float
    continent_y0: float
    continent_nx: int
    continent_ny: int
    continent_dx: float
    continent_dy: float
    local_dx: float
    local_regions: tuple[LocalRegionConfig, ...]
    detailed_maps: tuple[DetailedMapConfig, ...]
    reference_temperature: float
    pole_temperature_drop: float
    elevation_lapse: float
    coast_humidity_scale: float
    world_map: Path | None = None
    random_seed: int = 1729

    @property
    def continent_bounds(self) -> GridBounds:
        return GridBounds(
            self.continent_x0,
            self.continent_y0,
            self.continent_nx * self.continent_dx,
            self.continent_ny * self.continent_dy,
        )

    def to_metadata(self) -> dict[str, Any]:
        result = asdict(self)
        for key in (
            "source_svg",
            "watercolor_map",
            "simulation_file",
            "overrides_file",
            "world_map",
        ):
            value = result[key]
            result[key] = None if value is None else str(value)
        for item in result["detailed_maps"]:
            item["filename"] = str(item["filename"])
        return result

    @classmethod
    def from_file(cls, filename: str | Path) -> "GeographyConfig":
        """Load JSON (also valid YAML 1.2) and reuse solver geometry via AST."""

        config_path = Path(filename).resolve()
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        base = config_path.parent

        def resolve(value: str | None) -> Path | None:
            if value is None:
                return None
            candidate = Path(value)
            return (
                candidate if candidate.is_absolute() else (base / candidate).resolve()
            )

        simulation_file = resolve(raw["simulation_file"])
        assert simulation_file is not None
        if raw.get("reuse_simulation_geometry", True):
            solver = read_numeric_constants(simulation_file)
            raw["WORLD_RADIUS"] = solver.get("WORLD_RADIUS", raw["WORLD_RADIUS"])
            raw["GLOBAL_DX"] = solver.get("GLOBAL_CELL_SIZE", raw["GLOBAL_DX"])
            for name in (
                "CONTINENT_X0",
                "CONTINENT_Y0",
                "CONTINENT_NX",
                "CONTINENT_NY",
                "CONTINENT_DX",
                "CONTINENT_DY",
            ):
                raw[name] = solver.get(name, raw[name])

        return cls(
            source_svg=resolve(raw["source_svg"]),  # type: ignore[arg-type]
            watercolor_map=resolve(raw["watercolor_map"]),  # type: ignore[arg-type]
            simulation_file=simulation_file,
            overrides_file=resolve(raw.get("overrides_file")),
            world_radius=float(raw["WORLD_RADIUS"]),
            svg_world_center_x=float(raw["SVG_WORLD_CENTER_X"]),
            svg_world_center_y=float(raw["SVG_WORLD_CENTER_Y"]),
            svg_world_radius=float(raw["SVG_WORLD_RADIUS"]),
            canonical_dx=float(raw["CANONICAL_DX"]),
            source_render_width=int(raw["SOURCE_RENDER_WIDTH"]),
            global_dx=float(raw["GLOBAL_DX"]),
            continent_x0=float(raw["CONTINENT_X0"]),
            continent_y0=float(raw["CONTINENT_Y0"]),
            continent_nx=int(raw["CONTINENT_NX"]),
            continent_ny=int(raw["CONTINENT_NY"]),
            continent_dx=float(raw["CONTINENT_DX"]),
            continent_dy=float(raw["CONTINENT_DY"]),
            local_dx=float(raw["LOCAL_DX"]),
            local_regions=tuple(
                LocalRegionConfig(
                    name=name,
                    source_labels=tuple(specification["source_labels"]),
                    margin=float(specification.get("margin", 1.0)),
                )
                for name, specification in raw["LOCAL_REGIONS"].items()
            ),
            detailed_maps=tuple(
                DetailedMapConfig(
                    name=name,
                    filename=resolve(specification["file"]),  # type: ignore[arg-type]
                    source_label=specification["source_label"],
                    usable_rect=tuple(
                        float(value)
                        for value in specification.get(
                            "usable_rect", [0.0, 0.0, 1.0, 1.0]
                        )
                    ),  # type: ignore[arg-type]
                    mountain_ranges=tuple(
                        MountainChainConfig(
                            name=item["name"],
                            points=tuple(
                                tuple(float(value) for value in point)
                                for point in item["points"]
                            ),
                            width=float(item["width"]),
                            peak=float(item["peak"]),
                        )
                        for item in specification.get("mountain_ranges", [])
                    ),
                    forest_swamp_region=(
                        ImagePolygonConfig(
                            name=specification["forest_swamp_region"]["name"],
                            points=tuple(
                                tuple(float(value) for value in point)
                                for point in specification["forest_swamp_region"][
                                    "points"
                                ]
                            ),
                        )
                        if "forest_swamp_region" in specification
                        else None
                    ),
                )
                for name, specification in raw["DETAILED_MAPS"].items()
            ),
            reference_temperature=float(raw["REFERENCE_TEMPERATURE"]),
            pole_temperature_drop=float(raw["POLE_TEMPERATURE_DROP"]),
            elevation_lapse=float(raw["ELEVATION_LAPSE"]),
            coast_humidity_scale=float(raw["COAST_HUMIDITY_SCALE"]),
            world_map=resolve(raw.get("world_map", "map/weltkarte.jpg")),
            random_seed=int(raw.get("RANDOM_SEED", 1729)),
        )


def read_numeric_constants(filename: str | Path) -> dict[str, int | float]:
    """Read simple module constants without importing/executing the solver."""

    tree = ast.parse(Path(filename).read_text(encoding="utf-8"), filename=str(filename))
    values: dict[str, int | float] = {}
    pending: list[ast.Assign] = []
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        if not isinstance(node.targets[0], ast.Name):
            continue
        try:
            value = _evaluate_numeric(node.value, values)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            pending.append(node)
            continue
        values[node.targets[0].id] = value
    for node in pending:
        name = node.targets[0].id  # type: ignore[union-attr]
        try:
            values[name] = _evaluate_numeric(node.value, values)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            pass
    return values


def _evaluate_numeric(node: ast.expr, values: dict[str, int | float]) -> int | float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate_numeric(node.operand, values)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _evaluate_numeric(node.left, values)
        right = _evaluate_numeric(node.right, values)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
    raise TypeError(f"not a simple numeric expression: {ast.dump(node)}")
