"""Smooth geographic seasonal profiles shared by all nests.

The profile numbers are explicit fantasy calibration targets, not observed
weather. Radiation produces departures around this seasonal background.
"""

import hashlib
import json
from pathlib import Path
import numpy as np
from .solar import SEASON_PHASE

PROFILE_PATH = Path(__file__).with_name("climate_profiles.json")


class RegionalClimate:
    def __init__(self, config, extent, profiles=None):
        self.config = config
        self.extent = np.asarray(extent, dtype=float)
        self.document = (
            json.loads(PROFILE_PATH.read_text()) if profiles is None else profiles
        )
        self.profiles = self.document["profiles"]
        self.portal = self.document["portal"]
        if min(self.portal["radius"]) <= 0:
            raise ValueError("Portal footprint radii must be positive")
        self.sha256 = hashlib.sha256(
            json.dumps(self.document, sort_keys=True).encode()
        ).hexdigest()
        for p in self.profiles:
            if min(p["radius"]) <= 0:
                raise ValueError("Climate profile radii must be positive")
            for season in ("winter", "summer"):
                if not -80 <= p[season + "_c"] <= 60:
                    raise ValueError(
                        "Climate temperatures must be between -80 and 60 °C"
                    )
                for field in ("rh", "soil"):
                    if not 0 <= p[season + "_" + field] <= 1:
                        raise ValueError("Climate moisture fractions must be in [0,1]")

    def coordinates(self, x, y):
        a, b, c, d = self.extent
        return (np.asarray(x) - a) / (b - a), (d - np.asarray(y)) / (d - c)

    def sample(self, x, y, water, height):
        x, y, water, height = np.broadcast_arrays(x, y, water, height)
        xx, yy = self.coordinates(x, y)
        # Smooth background extends into unmapped seas without a 50°C southern
        # ocean or an extrapolated temperature plunge beyond the map.
        mean = np.clip(24 - 0.55 * (y + 4), -22, 27)
        amplitude = np.clip(5 + 0.12 * (y + 4), 4, 14)
        base = dict(
            winter_c=mean - amplitude,
            summer_c=mean + amplitude,
            winter_rh=np.full(x.shape, 0.72),
            summer_rh=np.full(x.shape, 0.68),
            winter_soil=np.full(x.shape, 0.60),
            summer_soil=np.full(x.shape, 0.55),
        )
        total = np.full(x.shape, 0.04)
        result = {key: value * total for key, value in base.items()}
        for p in self.profiles:
            distance = ((xx - p["centre"][0]) / p["radius"][0]) ** 2 + (
                (yy - p["centre"][1]) / p["radius"][1]
            ) ** 2
            taper = np.clip(1 - distance / 4, 0, 1) ** 2
            weight = taper / (distance + 0.04) ** 3
            total += weight
            for key in result:
                result[key] += weight * p[key]
        result = {key: value / total for key, value in result.items()}
        annual = 0.5 * (result["summer_c"] + result["winter_c"])
        amplitude = 0.5 * (result["summer_c"] - result["winter_c"]) * (1 - 0.65 * water)
        result.update(
            annual_temperature=annual,
            temperature_amplitude=amplitude,
            water=water,
            height=height,
        )
        return ClimateColumn(self.config, result, self.portal_weight(x, y))

    def portal_weight(self, x, y):
        # Centre and footprint are map-relative so they follow source registration.
        xx, yy = self.coordinates(x, y)
        centre = self.portal["centre"]
        radius = self.portal["radius"]
        r2 = ((xx - centre[0]) / radius[0]) ** 2 + ((yy - centre[1]) / radius[1]) ** 2
        return np.exp(-0.5 * r2) * np.clip(1 - r2 / 9, 0, 1) ** 2


class ClimateColumn:
    def __init__(self, config, data, portal):
        self.config, self.data, self.portal = config, data, portal

    def summer_fraction(self, hour):
        phase = SEASON_PHASE[self.config.season] + 2 * np.pi * hour / (
            24 * self.config.sun_year_days
        )
        return 0.5 * (1 + np.sin(phase))

    def at(self, hour):
        f = self.summer_fraction(hour)
        d = self.data
        temperature = d["annual_temperature"] + d["temperature_amplitude"] * (2 * f - 1)
        temperature = (1 - d["water"]) * temperature + d["water"] * np.maximum(
            temperature, -1.8
        )
        temperature -= 0.006 * d["height"]
        rh = (1 - f) * d["winter_rh"] + f * d["summer_rh"]
        rh = (1 - d["water"]) * rh + d["water"] * 0.84
        soil = (1 - f) * d["winter_soil"] + f * d["summer_soil"]
        return temperature, rh, soil

    def portal_rate(self, temperature):
        return (
            self.config.portal_strength
            * self.portal
            * (temperature > self.config.portal_temperature_c)
            / self.config.portal_cooling_hours
        )
