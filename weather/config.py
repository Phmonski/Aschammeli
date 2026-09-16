"""Serializable run settings; time is always measured in hours."""

from dataclasses import asdict, dataclass
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[1]
SEASONS = ("spring", "summer", "autumn", "winter")
# Original Level-1 reference: 90 units × 110 km/unit = 9,900 km.
DEFAULT_KM_PER_UNIT = 110.0


@dataclass(frozen=True)
class RunConfig:
    region: str = "alba_chryseia"
    season: str = "spring"
    d20: int = 10  # low = harsh, high = fair; also the reproducible seed
    d20_influence: float = (
        0.05  # maximum evaporation bias; half as much for pressure acceleration
    )
    hours: int = 24
    km_per_unit: float = DEFAULT_KM_PER_UNIT
    elevation_metres: float = 4500.0
    # Resolution multiplier 2 or 4 is useful for quick campaign previews.
    resolution: int = 1
    geography: str = str(ROOT / "generated_geography")
    geography_config: str = str(ROOT / "geography_config.json")
    start_hour: float = 6.0
    # Model units; the orbit is an east/height circle, not a circle on the map.
    sun_orbit_radius: float = 50.0
    sun_patch_radius: float = 85.0
    sun_mean_y: float = 5.0
    sun_seasonal_shift: float = 80.0
    sun_tilt_degrees: float = 23.5
    sun_edge_fraction: float = 0.20
    sun_year_days: float = 365.0
    solar_land_heating: float = 2.0  # K/hour at maximum sunlight
    solar_water_heating: float = 0.12
    land_thermal_hours: float = 24.0
    water_thermal_hours: float = 240.0
    cloud_shading: float = 0.65  # fraction of sunlight blocked by full cloud
    cloud_night_insulation: float = 0.60  # reduction of cooling under full cloud
    prevailing_wind_kmh: float = 0.0  # optional weak global-only circulation
    wind_drag_scale: float = 0.25
    moisture_column_kg_m2: float = 3000.0  # effective precipitating air column
    circulation_hours: float = 168.0
    synoptic_strength: float = 0.25  # hPa/hour, unresolved upper-air forcing
    thermal_pressure_strength: float = 0.04  # hPa/(K hour)
    convection_strength: float = 1.0
    weather_seed: int = 1729  # future disturbances; independent of initial severity
    portal_strength: float = 1.0
    portal_temperature_c: float = -35.0
    portal_cooling_hours: float = 12.0

    def __post_init__(self):
        if self.season not in SEASONS:
            raise ValueError(f"Season must be one of {SEASONS}")
        if type(self.d20) is not int or not 1 <= self.d20 <= 20:
            raise ValueError("D20 must be an integer from 1 to 20")
        if not math.isfinite(self.d20_influence) or not 0 <= self.d20_influence <= 0.15:
            raise ValueError("D20 influence must be between 0 and 0.15")
        if type(self.hours) is not int or not 1 <= self.hours <= 8760:
            raise ValueError("Duration must be an integer from 1 to 8760 hours")
        if self.resolution not in (1, 2, 4):
            raise ValueError("Resolution multiplier must be 1, 2, or 4")
        for name in ("km_per_unit", "elevation_metres", "moisture_column_kg_m2"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in (
            "sun_orbit_radius",
            "sun_patch_radius",
            "sun_year_days",
            "land_thermal_hours",
            "water_thermal_hours",
            "circulation_hours",
            "portal_cooling_hours",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in (
            "sun_seasonal_shift",
            "solar_land_heating",
            "solar_water_heating",
            "prevailing_wind_kmh",
            "wind_drag_scale",
            "synoptic_strength",
            "thermal_pressure_strength",
            "convection_strength",
            "portal_strength",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not math.isfinite(self.sun_mean_y):
            raise ValueError("sun_mean_y must be finite")
        if type(self.weather_seed) is not int or not 0 <= self.weather_seed < 2**32:
            raise ValueError("weather_seed must be an integer in [0, 2**32)")
        if (
            not math.isfinite(self.portal_temperature_c)
            or not -80 <= self.portal_temperature_c <= 0
        ):
            raise ValueError("portal_temperature_c must be between -80 and 0")
        if (
            not math.isfinite(self.sun_tilt_degrees)
            or not 0 <= self.sun_tilt_degrees < 45
        ):
            raise ValueError("sun_tilt_degrees must be between 0 and 45 (exclusive)")
        for name in ("cloud_shading", "cloud_night_insulation"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if (
            not math.isfinite(self.sun_edge_fraction)
            or not 0 < self.sun_edge_fraction <= 1
        ):
            raise ValueError("sun_edge_fraction must be between 0 (exclusive) and 1")
        if not math.isfinite(self.start_hour) or not 0 <= self.start_hour < 24:
            raise ValueError("Start hour must be between 0 and 24")

    def to_dict(self):
        return asdict(self)

    @property
    def d20_multipliers(self):
        """Small, symmetric run-wide biases; neither forces an event nor changes its thresholds."""
        bias = self.d20_influence * (21 - 2 * self.d20) / 19
        return {"evaporation": 1 + bias, "pressure_acceleration": 1 + 0.5 * bias}

    @classmethod
    def from_dict(cls, values):
        """Read archives without applying new physics to older saved settings."""
        values = dict(values)
        values.setdefault("d20_influence", 0.0)
        for name in ("sun_tilt_degrees", "cloud_shading", "cloud_night_insulation"):
            values.setdefault(name, 0.0)
        # Pre-solar archives and the first solar model used a 60-unit shift.
        values.setdefault("sun_seasonal_shift", 60.0)
        return cls(**values)
