"""SI-unit settings for the experimental local atmosphere."""

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path

from ..config import ROOT, RunConfig


@dataclass(frozen=True)
class Atmosphere3DConfig:
    world: RunConfig = field(default_factory=RunConfig)
    centre_x: float | None = None
    centre_y: float | None = None
    width_km: float = 240.0
    spacing_km: float = 2.0
    levels: int = 64
    top_m: float = 24000.0
    hours: float = 6.0
    sounding: str = "d20"
    seed: int = 1729
    engine_path: str = str(ROOT / "build/erf/bin/erf_exec")
    ranks: int = 4
    surface_interval_s: int = 300
    volume_interval_s: int = 900
    checkpoint_interval_s: int = 900
    cfl: float = 0.5
    max_timestep_s: float = 10.0
    turning_rate_s: float = 0.18 / 3600  # positive means clockwise
    forcing: bool = True
    terrain: bool = True

    def __post_init__(self):
        if (self.centre_x is None) != (self.centre_y is None):
            raise ValueError("Supply both centre coordinates, or neither")
        if self.centre_x is not None and not all(
            math.isfinite(v) for v in (self.centre_x, self.centre_y)
        ):
            raise ValueError("Centre coordinates must be finite")
        for name in ("width_km", "spacing_km", "top_m", "hours"):
            v = getattr(self, name)
            if isinstance(v, bool) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"{name} must be finite and positive")
        n = self.width_km / self.spacing_km
        if n < 8 or not math.isclose(n, round(n), abs_tol=1e-8):
            raise ValueError(
                "Width must contain an integer number of at least eight cells"
            )
        for name in (
            "levels",
            "ranks",
            "surface_interval_s",
            "volume_interval_s",
            "checkpoint_interval_s",
        ):
            v = getattr(self, name)
            if type(v) is not int or v <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.levels < 16 or not 12000 <= self.top_m <= 40000:
            raise ValueError("Use at least 16 layers and a model top from 12 to 40 km")
        if self.sounding not in ("d20", "fair", "storm"):
            raise ValueError("Sounding must be d20, fair, or storm")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an integer in [0, 2**32)")
        if (
            3600 % self.surface_interval_s
            or self.volume_interval_s % self.surface_interval_s
        ):
            raise ValueError("Surface cadence must divide one hour and volume cadence")
        if self.checkpoint_interval_s % self.surface_interval_s:
            raise ValueError("Checkpoint cadence must be a multiple of surface cadence")
        if not math.isclose(self.hours * 3600, round(self.hours * 3600)):
            raise ValueError("Duration must be a whole number of seconds")
        if not math.isfinite(self.cfl) or not 0 < self.cfl <= 0.8:
            raise ValueError("Dynamical CFL must lie in (0, 0.8]")
        if not math.isfinite(self.max_timestep_s) or not 0 < self.max_timestep_s <= 60:
            raise ValueError("Maximum dynamical timestep must lie in (0, 60] seconds")
        if not math.isfinite(self.turning_rate_s) or self.turning_rate_s <= 0:
            raise ValueError("Clockwise turning rate must be finite and positive")

    @property
    def cells(self):
        return round(self.width_km / self.spacing_km)

    @property
    def severity(self):
        return {"fair": 0.0, "storm": 1.0}.get(
            self.sounding, (20 - self.world.d20) / 19
        )

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        values["world"] = RunConfig.from_dict(values["world"])
        return cls(**values)

    def engine(self):
        return Path(self.engine_path).expanduser().resolve()
