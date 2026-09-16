"""Stream hourly snapshots to disk; query the finest available grid on demand."""

from dataclasses import asdict
from functools import lru_cache
import json
import hashlib
from importlib.metadata import version
import platform
from pathlib import Path

import numpy as np

from .model import GridSpec, OUTPUT, interpolate
from .version import APP_NAME, VERSION, RELEASE_LABEL
from .phenomena import (
    VERSION as PHENOMENA_VERSION,
    RULES,
    OUTPUT_FIELDS as PHENOMENA_FIELDS,
    CATEGORICAL_FIELDS,
    LEVEL_NAMES,
    EVENT_NAMES,
    diagnose,
    diagnose_grid,
    indicators,
    indicator_summary,
)


class RunWriter:
    def __init__(self, directory, simulation):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if any(self.directory.iterdir()):
            raise FileExistsError(f"Output directory must be empty: {self.directory}")
        self.metadata = {
            "format_version": 1,
            "status": "running",
            "completed_hours": 0,
            "application": {
                "name": APP_NAME,
                "version": VERSION,
                "release": RELEASE_LABEL,
            },
            "config": simulation.config.to_dict(),
            "world_radius": simulation.radius,
            "reference_map_size_km": simulation.reference_size_km,
            "geography_sha256": simulation.geography_hash,
            "d20_semantics": "low rolls favor harsh weather; high rolls favor fair weather",
            "model_sha256": hashlib.sha256(
                Path(__file__).with_name("model.py").read_bytes()
            ).hexdigest(),
            "dynamics_version": 4,
            "d20_multipliers": simulation.config.d20_multipliers,
            "climate": {
                "profiles": simulation.regional_climate.document,
                "map_extent": simulation.regional_climate.extent.tolist(),
                "sha256": simulation.regional_climate.sha256,
            },
            "forcing_sha256": hashlib.sha256(
                Path(__file__).with_name("forcing.py").read_bytes()
            ).hexdigest(),
            "climate_sha256": hashlib.sha256(
                Path(__file__).with_name("climate.py").read_bytes()
            ).hexdigest(),
            "convection_sha256": hashlib.sha256(
                Path(__file__).with_name("convection.py").read_bytes()
            ).hexdigest(),
            "moisture_sha256": hashlib.sha256(
                Path(__file__).with_name("moisture.py").read_bytes()
            ).hexdigest(),
            "solar_sha256": hashlib.sha256(
                Path(__file__).with_name("solar.py").read_bytes()
            ).hexdigest(),
            "radiation_sha256": hashlib.sha256(
                Path(__file__).with_name("radiation.py").read_bytes()
            ).hexdigest(),
            "phenomena": {
                "version": PHENOMENA_VERSION,
                "rules": RULES,
                "levels": LEVEL_NAMES,
                "event_codes": EVENT_NAMES,
                "interpretation": "Diagnostic signals, not probabilities; thunder, hail and blizzard are proxies",
                "sha256": hashlib.sha256(
                    Path(__file__).with_name("phenomena.py").read_bytes()
                ).hexdigest(),
            },
            "dependencies": {
                "python": platform.python_version(),
                **{name: version(name) for name in ("fipy", "numpy", "scipy")},
            },
            "grids": [asdict(s) for s in simulation.specs],
            "units": {
                "sunlight": "fraction of maximum clear-sky light (instantaneous)",
                "surface_sunlight": "fraction of maximum light after cloud shading (instantaneous)",
                "cloud_cover": "fraction, diagnosed from relative humidity (instantaneous)",
                "radiative_tendency": "K/hour, total radiative temperature tendency (instantaneous)",
                "solar_heating": "K/hour, net radiative anomaly (instantaneous)",
                "temperature": "degC",
                "pressure": "hPa anomaly",
                "u": "model units/hour",
                "v": "model units/hour",
                "humidity": "kg/kg",
                "relative_humidity": "%",
                "wind_speed": "km/h",
                "precipitation": "mm/h, previous hour mean",
                "accumulated_precipitation": "mm water equivalent",
            },
        }
        self.simulation = simulation
        self.metadata["units"].update(
            {
                key: "ordinal indicator level 0..3, not probability"
                for key in LEVEL_NAMES
            }
        )
        self.metadata["units"].update(
            weather_events="categorical dominant event code 0..5",
            convective_energy="J/kg, reduced energy proxy, not sounding-derived CAPE",
            convective_precipitation="mm/h, estimated convective share of preceding hour",
            climate_temperature="degC, seasonal target including altitude",
            synoptic_tendency="hPa/hour, prescribed unresolved upper-air tendency",
            portal_cooling="K/hour, instantaneous one-sided cooling tendency",
            front_strength="K/100 km, potential-temperature gradient magnitude",
            snowfall_water_equivalent="mm/h water equivalent, preceding hour partitioned by endpoint temperature",
            wind_convergence="1/hour, positive horizontal convergence",
        )
        self._save_metadata()
        terrain = {
            f"{i}_{k}": v
            for i, d in enumerate(simulation.domains)
            for k, v in d.terrain.items()
        }
        np.savez_compressed(
            self.directory / "terrain.npz", **terrain, **simulation.map_terrain
        )

    def _save_metadata(self):
        temporary = self.directory / "metadata.tmp"
        temporary.write_text(json.dumps(self.metadata, indent=2) + "\n")
        temporary.replace(self.directory / "metadata.json")

    def write(self, hour, snapshots):
        temporary = self.directory / f"hour_{hour:05d}.tmp.npz"
        np.savez_compressed(
            temporary,
            **{f"{i}_{k}": v for i, s in enumerate(snapshots) for k, v in s.items()},
        )
        temporary.replace(self.directory / f"hour_{hour:05d}.npz")
        self.metadata["completed_hours"] = hour
        self.metadata["internal_steps"] = self.simulation.step_counts.copy()
        self._save_metadata()

    def finish(self, status):
        self.metadata["status"] = status
        self._save_metadata()


class WeatherRun:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "metadata.json").read_text())
        if self.metadata.get("format_version") != 1:
            raise ValueError("Unsupported weather run format")
        self.specs = [GridSpec(**s) for s in self.metadata["grids"]]
        self.hours = int(self.metadata["completed_hours"])
        with np.load(self.directory / "terrain.npz", allow_pickle=False) as data:
            self.terrain = {k: data[k] for k in data.files}

    @lru_cache(maxsize=3)
    def frame(self, hour):
        if type(hour) is not int or not 0 <= hour <= self.hours:
            raise ValueError(f"Hour must be an integer from 0 to {self.hours}")
        with np.load(
            self.directory / f"hour_{hour:05d}.npz", allow_pickle=False
        ) as data:
            frame = {k: data[k] for k in data.files}
        # Existing runs gain read-only diagnostics without rewriting weather or
        # requiring a new simulation. New archives retain their stored signals.
        for level, spec in enumerate(self.specs):
            missing = [key for key in PHENOMENA_FIELDS if f"{level}_{key}" not in frame]
            if missing:
                base = {
                    key: frame[f"{level}_{key}"]
                    for key in (
                        "u",
                        "v",
                        "temperature",
                        "relative_humidity",
                        "precipitation",
                    )
                }
                derived = diagnose_grid(
                    base,
                    spec.dx,
                    self.metadata["config"]["km_per_unit"],
                    self.terrain[f"{level}_valid_mask"].astype(bool),
                )
                frame.update({f"{level}_{key}": derived[key] for key in missing})
        return frame

    def grid_at(self, x, y):
        if (
            not np.isfinite([x, y]).all()
            or x * x + y * y > self.metadata["world_radius"] ** 2
        ):
            raise ValueError("Point lies outside the Midgard disk")
        for i in (2, 1, 0):
            if self.specs[i].contains(x, y):
                return i
        raise ValueError("No grid covers this point")

    def query(self, x, y, hour):
        # Queries deliberately use stored whole hours. No invented intermediate weather.
        frame = self.frame(hour)
        level = self.grid_at(x, y)
        spec = self.specs[level]
        sample = lambda values: float(
            interpolate(spec, values, np.array([x]), np.array([y]))[0]
        )
        values = {
            k: sample(frame[f"{level}_{k}"])
            for k in OUTPUT
            if k not in CATEGORICAL_FIELDS and f"{level}_{k}" in frame
        }
        values["elevation"] = (
            sample(self.terrain[f"{level}_elevation"])
            * self.metadata["config"]["elevation_metres"]
        )
        values.update(
            x=x,
            y=y,
            hour=hour,
            grid=spec.name,
            resolution_km=spec.dx * self.metadata["config"]["km_per_unit"],
        )
        speed = np.hypot(values["u"], values["v"])
        values["wind_speed"] = speed * self.metadata["config"]["km_per_unit"]
        values["wind_from_degrees"] = float(
            (np.degrees(np.arctan2(-values["u"], -values["v"])) + 360) % 360
        )
        if "sunlight" in values:
            # Evaluate the analytic illumination for precise dawn/dusk queries.
            from .config import RunConfig
            from .solar import SolarForcing

            config = RunConfig.from_dict(self.metadata["config"])
            sun = SolarForcing(config)
            values["sunlight"] = float(sun.illumination(x, y, hour))
            values["daylight"] = values["sunlight"] > 0
            if "surface_sunlight" in values:
                values["surface_sunlight"] = values["sunlight"] * (
                    1 - config.cloud_shading * values["cloud_cover"]
                )
        # Diagnose from interpolated weather, never interpolated category codes.
        # This keeps point snowfall/alerts consistent with its displayed T/wind.
        point_signals = diagnose(
            values["temperature"],
            values["relative_humidity"],
            values["wind_speed"],
            values["precipitation"],
            values["wind_convergence"],
            rules=self.metadata.get("phenomena", {}).get("rules"),
            convective_precipitation=values.get("convective_precipitation"),
        )
        values.update(
            {
                key: int(value) if key in CATEGORICAL_FIELDS else float(value)
                for key, value in point_signals.items()
            }
        )
        values["summary"] = describe(values)
        values["phenomena"] = indicators(values)
        values["phenomena_summary"] = indicator_summary(values)
        values["phenomena_source"] = (
            "archived rules applied at point"
            if "phenomena" in self.metadata
            else "derived from archived weather"
        )
        return values


def describe(values):
    rain, temp, rh, wind = (
        values[k]
        for k in ("precipitation", "temperature", "relative_humidity", "wind_speed")
    )
    if rain >= 0.1:
        kind = "snow" if temp <= 0 else "sleet" if temp < 2 else "rain"
        sky = ("Heavy " if rain >= 4 else "Light " if rain < 1 else "Steady ") + kind
    elif rh > 95 and wind < 8:
        sky = "Mist or fog likely"
    elif rh > 85:
        sky = "Overcast"
    elif rh > 65:
        sky = "Partly cloudy"
    else:
        sky = "Mostly clear"
    direction = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[
        int((values["wind_from_degrees"] + 22.5) // 45) % 8
    ]
    breeze = "calm" if wind < 2 else f"wind from {direction} at {wind:.0f} km/h"
    return f"{sky}, {temp:.1f} °C; {breeze}."
