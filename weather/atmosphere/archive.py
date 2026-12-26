"""Atomic, compressed format-2 snapshots and terrain-aware vertical queries."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from .prepare import saturation_mixing_ratio

UNITS = {
    "density": "kg m-3",
    "temperature": "K",
    "potential_temperature": "K",
    "absolute_pressure": "Pa",
    "u": "m s-1",
    "v": "m s-1",
    "w": "m s-1",
    "height_msl": "m",
    "relative_humidity": "%",
    "wind_speed": "m s-1",
    "qv": "kg kg-1 dry air",
    "qc": "kg kg-1 dry air",
    "qi": "kg kg-1 dry air",
    "qr": "kg kg-1 dry air",
    "qs": "kg kg-1 dry air",
    "qg": "kg kg-1 dry air",
    "precipitation_accumulated": "kg m-2",
    "rain_accumulated": "kg m-2",
    "snow_accumulated": "kg m-2",
    "graupel_accumulated": "kg m-2",
    "precipitation": "mm h-1",
    "hourly_precipitation": "mm h-1",
    "cell_volume": "m3",
    "thermal_tendency": "K s-1",
    "sensible_flux": "kg K m-2 s-1",
    "moisture_flux": "kg m-2 s-1",
    "thunder_potential": "1",
    "hail_potential": "1",
    "integrated_qv": "kg m-2",
    "integrated_qc": "kg m-2",
    "integrated_qi": "kg m-2",
    "integrated_qr": "kg m-2",
    "integrated_qs": "kg m-2",
    "integrated_qg": "kg m-2",
    "z_surf": "m",
}


def dataset(*args, **kwargs):
    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        raise RuntimeError("3D archives need: pip install -r requirements.txt") from exc
    return Dataset(*args, **kwargs)


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


class ArchiveWriter:
    def __init__(self, directory, config, terrain, provenance=None, *, resume=False):
        self.directory = Path(directory)
        self.config, self.terrain = config, terrain
        if resume:
            self.metadata = json.loads((self.directory / "metadata.json").read_text())
        else:
            self.metadata = {
                "format_version": 2,
                "backend": "erf",
                "status": "prepared",
                "config": config.to_dict(),
                "engine": provenance or {},
                "surface_times": [],
                "volume_times": [],
                "completed_seconds": 0,
                "world_radius": float(terrain["world_radius"]),
                "units": UNITS,
                "interpretation": "Local 3D experiment with prescribed sounding inflow; no world-grid coupling. Surface air fields are the lowest model layer.",
                "terrain_source_spacing_km": float(
                    terrain.get("source_spacing_km", 27.5)
                ),
                "d20_semantics": "initial conditions only",
                "hydrometeors": "bulk water species; graupel is not a distinct hail prediction; lightning is not simulated",
            }
        for stream in ("surface", "volume"):
            (self.directory / stream).mkdir(exist_ok=True)
        self.save_metadata()

    def save_metadata(self):
        atomic_json(self.directory / "metadata.json", self.metadata)

    def write(self, stream, seconds, fields):
        if (
            stream not in ("surface", "volume")
            or not np.isfinite(seconds)
            or seconds < 0
        ):
            raise ValueError("Invalid snapshot stream or time")
        seconds = float(seconds)
        expected = ((self.config.levels,) if stream == "volume" else ()) + (
            self.config.cells,
            self.config.cells,
        )
        for name, a in fields.items():
            if np.shape(a) != expected:
                raise ValueError(f"{name} has shape {np.shape(a)}; expected {expected}")
            if not np.isfinite(a).all():
                raise FloatingPointError(f"Nonfinite {name} at {seconds} s")
            if name in (
                "density",
                "absolute_pressure",
                "temperature",
                "cell_volume",
            ) and np.any(a <= 0):
                raise FloatingPointError(f"Nonpositive {name} at {seconds} s")
            if name in ("qv", "qc", "qi", "qr", "qs", "qg") and np.any(a < -1e-12):
                raise FloatingPointError(f"Negative {name} at {seconds} s")
        if stream == "volume" and np.any(np.diff(fields["height_msl"], axis=0) <= 0):
            raise ValueError("Physical heights must increase in every column")
        name = f"{seconds:015.6f}.nc"
        target = self.directory / stream / name
        temporary = target.with_suffix(".tmp.nc")
        with dataset(temporary, "w", format="NETCDF4") as f:
            f.createDimension("time", 1)
            for axis in ("y", "x"):
                f.createDimension(axis, self.config.cells)
                v = f.createVariable(axis, "f8", (axis,))
                v.units = "Midgard map units"
                v[:] = self.terrain[axis]
            if stream == "volume":
                f.createDimension("z", self.config.levels)
                z = f.createVariable("z", "i4", ("z",))
                z.long_name = "terrain-following model layer index; see height_msl for physical altitude"
                z[:] = np.arange(self.config.levels)
            time = f.createVariable("time", "f8", ("time",))
            time.units = "seconds since simulation start"
            time[:] = [seconds]
            dimensions = (
                ("time", "z", "y", "x") if stream == "volume" else ("time", "y", "x")
            )
            for key, a in fields.items():
                v = f.createVariable(
                    key,
                    "f8" if "accumulated" in key else "f4",
                    dimensions,
                    compression="zlib",
                    complevel=2,
                    shuffle=True,
                )
                v.units = UNITS.get(key, "1")
                v.coordinates = "height_msl y x" if key != "height_msl" else "y x"
                v[0] = a
            f.backend = "ERF"
            f.vertical_reference = "height above the Midgard plane (MSL)"
        temporary.replace(target)
        times = self.metadata[stream + "_times"]
        if seconds not in times:
            times.append(seconds)
            times.sort()
        self.metadata["completed_seconds"] = max(
            self.metadata["completed_seconds"], seconds
        )
        self.save_metadata()

    def finish(self, status, **details):
        self.metadata.update(status=status, **details)
        self.save_metadata()


class AtmosphereRun:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "metadata.json").read_text())
        if (
            self.metadata.get("format_version") != 2
            or self.metadata.get("backend") != "erf"
        ):
            raise ValueError("Not an ERF format-2 run")
        with np.load(self.directory / "terrain.npz", allow_pickle=False) as a:
            self.terrain = {k: a[k] for k in a.files}
        self.hours = self.metadata["completed_seconds"] / 3600

    def times(self, stream="volume"):
        return tuple(self.metadata[stream + "_times"])

    def frame_path(self, seconds, stream):
        if seconds not in self.times(stream):
            raise ValueError(f"No {stream} snapshot at {seconds:g} seconds")
        return self.directory / stream / f"{seconds:015.6f}.nc"

    def fields(self, seconds, stream):
        with dataset(self.frame_path(seconds, stream)) as f:
            return tuple(
                name for name in f.variables if name not in ("time", "x", "y", "z")
            )

    @lru_cache(maxsize=8)
    def read_field(self, seconds, stream, field):
        with dataset(self.frame_path(seconds, stream)) as f:
            return np.asarray(f[field][0])

    @lru_cache(maxsize=3)
    def read(self, seconds, stream="volume"):
        with dataset(self.frame_path(seconds, stream)) as f:
            return {
                name: np.asarray(v[0])
                for name, v in f.variables.items()
                if name not in ("time", "x", "y", "z")
            }

    def grid_at(self, x, y):
        a, b, c, d = self.terrain["extent"]
        if not np.isfinite([x, y]).all() or not a <= x < b or not c <= y < d:
            raise ValueError("Point lies outside the local 3D domain")
        return 0

    def _sample(self, array, x, y):
        self.grid_at(x, y)
        xx, yy = self.terrain["x"], self.terrain["y"]
        coords = [[(y - yy[0]) / (yy[1] - yy[0])], [(x - xx[0]) / (xx[1] - xx[0])]]
        return float(map_coordinates(array, coords, order=1, mode="nearest")[0])

    def profile(self, x, y, seconds):
        self.grid_at(x, y)
        fields = self.read(seconds)
        column = {
            key: np.array([self._sample(layer, x, y) for layer in a])
            for key, a in fields.items()
        }
        above = column["height_msl"] > self._sample(self.terrain["elevation_m"], x, y)
        if not np.any(above):
            raise ValueError("No sampled atmosphere above terrain at this point")
        return {key: a[above] for key, a in column.items()}

    def slice(self, seconds, field, altitude_m=None):
        if altitude_m is None:
            return self.read_field(seconds, "surface", field)
        if not np.isfinite(altitude_m):
            raise ValueError("Altitude must be finite")
        height = self.read_field(seconds, "volume", "height_msl")
        values = self.read_field(seconds, "volume", field)
        # No vertical extrapolation, including the gap between terrain and first cell.
        hi = (height < altitude_m).sum(axis=0).clip(1, height.shape[0] - 1)
        lo = hi - 1
        take = lambda a, k: np.take_along_axis(a, k[None], axis=0)[0]
        zlo, zhi = take(height, lo), take(height, hi)
        result = take(values, lo) + (take(values, hi) - take(values, lo)) * (
            altitude_m - zlo
        ) / (zhi - zlo)
        return np.ma.masked_where(
            (altitude_m < height[0])
            | (altitude_m > height[-1])
            | (altitude_m <= self.terrain["elevation_m"]),
            result,
        )

    def query(self, x, y, hour=0, *, seconds=None, altitude_m=None):
        seconds = hour * 3600 if seconds is None else seconds
        self.grid_at(x, y)
        if altitude_m is None:
            fields = self.read(seconds, "surface")
            values = {key: self._sample(a, x, y) for key, a in fields.items()}
        else:
            p = self.profile(x, y, seconds)
            height = p["height_msl"]
            if not np.isfinite(altitude_m) or not height[0] <= altitude_m <= height[-1]:
                raise ValueError("Altitude lies outside the sampled atmospheric column")
            values = {
                key: float(np.interp(altitude_m, height, a)) for key, a in p.items()
            }
        values.update(
            seconds=seconds,
            x=x,
            y=y,
            grid="local_3d",
            altitude_reference="MSL",
            sample=(
                "lowest model layer" if altitude_m is None else "altitude interpolation"
            ),
        )
        return values


def normalize_volume(raw, config):
    mapping = {
        "temp": "temperature",
        "theta": "potential_temperature",
        "pressure": "absolute_pressure",
        "x_velocity": "u",
        "y_velocity": "v",
        "z_velocity": "w",
        "z_phys": "height_msl",
        "qrain": "qr",
        "qsnow": "qs",
        "qgraup": "qg",
    }
    result = {mapping.get(k, k): a for k, a in raw.items()}
    result["cell_volume"] = (
        result.pop("detJ")
        * (config.spacing_km * 1000) ** 2
        * config.top_m
        / config.levels
    )
    result["relative_humidity"] = (
        100
        * result["qv"]
        / saturation_mixing_ratio(result["temperature"], result["absolute_pressure"])
    )
    result["wind_speed"] = np.hypot(result["u"], result["v"])
    # Explicit, uncalibrated environmental potentials, not hail/lightning events.
    mixed = (result["temperature"] < 273.15) & (result["temperature"] > 233.15)
    result["thunder_potential"] = (
        mixed
        * np.clip(result["w"] / 10, 0, 1)
        * np.clip(np.minimum(result["qc"], result["qi"] + result["qg"]) / 0.001, 0, 1)
    )
    result["hail_potential"] = (
        mixed
        * np.clip((result["w"] - 5) / 15, 0, 1)
        * np.clip(np.minimum(result["qc"], result["qg"]) / 0.001, 0, 1)
    )
    return result


def normalize_surface(raw):
    mapping = {
        "temp_k_0": "temperature",
        "pressure_k_0": "absolute_pressure",
        "qv_k_0": "qv",
        "u_east_k_0": "u",
        "v_north_k_0": "v",
        "w_k_0": "w",
        "height_msl_k_0": "height_msl",
        "precip_total_accum": "precipitation_accumulated",
        "precip_rain_accum": "rain_accumulated",
        "precip_snow_accum": "snow_accumulated",
        "precip_graupel_accum": "graupel_accumulated",
        "sens_flux": "sensible_flux",
        "laten_flux": "moisture_flux",
    }
    result = {mapping.get(k, k): a[0] for k, a in raw.items()}
    result["relative_humidity"] = (
        100
        * result["qv"]
        / saturation_mixing_ratio(result["temperature"], result["absolute_pressure"])
    )
    result["wind_speed"] = np.hypot(result["u"], result["v"])
    return result
