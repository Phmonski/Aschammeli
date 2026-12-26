"""World geography, calendar, and thermal forcing settings for ERF."""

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
    d20: int = 10  # low = harsh sounding, high = fair sounding
    km_per_unit: float = DEFAULT_KM_PER_UNIT
    elevation_metres: float = 4500.0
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
    portal_strength: float = 1.0
    portal_temperature_c: float = -35.0
    portal_cooling_hours: float = 12.0

    def __post_init__(self):
        if self.season not in SEASONS:
            raise ValueError(f"Season must be one of {SEASONS}")
        if type(self.d20) is not int or not 1 <= self.d20 <= 20:
            raise ValueError("D20 must be an integer from 1 to 20")
        for name in (
            "km_per_unit",
            "elevation_metres",
            "sun_orbit_radius",
            "sun_patch_radius",
            "sun_year_days",
            "land_thermal_hours",
            "water_thermal_hours",
            "portal_cooling_hours",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in (
            "sun_seasonal_shift",
            "solar_land_heating",
            "solar_water_heating",
            "portal_strength",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not math.isfinite(self.sun_mean_y):
            raise ValueError("sun_mean_y must be finite")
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
        if (
            not math.isfinite(self.sun_edge_fraction)
            or not 0 < self.sun_edge_fraction <= 1
        ):
            raise ValueError("sun_edge_fraction must be between 0 (exclusive) and 1")
        if not math.isfinite(self.start_hour) or not 0 <= self.start_hour < 24:
            raise ValueError("Start hour must be between 0 and 24")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        """Read world settings from current and previous ERF archives."""
        values = dict(values)
        if values.pop("d20_influence", 0) != 0:
            raise ValueError(
                "The 3D engine supports initial-condition-only D20 influence"
            )
        # Previous ERF versions embedded a common settings object in metadata.
        # These fields never affected ERF inputs or checkpoint compatibility.
        for key in (
            "hours",
            "resolution",
            "cloud_shading",
            "cloud_night_insulation",
            "prevailing_wind_kmh",
            "wind_drag_scale",
            "moisture_column_kg_m2",
            "circulation_hours",
            "synoptic_strength",
            "thermal_pressure_strength",
            "convection_strength",
            "weather_seed",
            "synoptic_wavelength_scale",
        ):
            values.pop(key, None)
        return cls(**values)
