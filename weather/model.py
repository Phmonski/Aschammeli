"""Reduced P/u/v/T/q atmosphere, using FiPy finite volumes on three grids.

One-way nesting: each child receives spatially and temporally interpolated
parent boundary states. Output cadence is 1 hour, independently of CFL substeps.
The disk uses a staircase mask with zero transport across its rim.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
import fipy as fp
from fipy.solvers.scipy import LinearLUSolver

from geography import GeographyConfig, MidgardGeography, GridBounds, SvgWorldTransform
from .config import RunConfig
from .solar import SolarForcing
from .radiation import cloud_fraction, darkness_weight, radiative_terms
from .phenomena import OUTPUT_FIELDS as PHENOMENA_FIELDS, diagnose_grid
from .moisture import saturation, moist_adjustment
from .climate import RegionalClimate
from .forcing import SynopticForcing
from .convection import convective_adjustment

STATE = ("pressure", "u", "v", "temperature", "humidity", "convective_energy")
OUTPUT = (
    STATE
    + (
        "relative_humidity",
        "wind_speed",
        "precipitation",
        "accumulated_precipitation",
        "sunlight",
        "solar_heating",
        "cloud_cover",
        "surface_sunlight",
        "radiative_tendency",
        "climate_temperature",
        "synoptic_tendency",
        "portal_cooling",
        "convective_precipitation",
        "front_strength",
    )
    + PHENOMENA_FIELDS
)


def prevailing_flow(x, y, radius, speed):
    """Divergence-free return circulation, zero at the continuous disk rim.

    u = -d(psi)/dy, v = d(psi)/dx for psi = -speed*y*(1-r²/R²)².
    This prescribed background supplies unresolved large-scale momentum.
    """
    window = np.maximum(1 - (x * x + y * y) / radius**2, 0.0)
    return (
        speed * window * (window - 4 * y * y / radius**2),
        4 * speed * x * y / radius**2 * window,
    )


@dataclass(frozen=True)
class GridSpec:
    name: str
    x0: float
    y0: float
    nx: int
    ny: int
    dx: float

    @property
    def x(self):
        return self.x0 + (np.arange(self.nx) + 0.5) * self.dx

    @property
    def y(self):
        return self.y0 + (np.arange(self.ny) + 0.5) * self.dx

    @property
    def extent(self):
        return (
            self.x0,
            self.x0 + self.nx * self.dx,
            self.y0,
            self.y0 + self.ny * self.dx,
        )

    def contains(self, x, y):
        a, b, c, d = self.extent
        return a <= x <= b and c <= y <= d


def interpolate(spec, values, x, y):
    coords = [
        (np.asarray(y) - spec.y[0]) / spec.dx,
        (np.asarray(x) - spec.x[0]) / spec.dx,
    ]
    return map_coordinates(
        np.asarray(values).reshape(spec.ny, spec.nx), coords, order=1, mode="nearest"
    )


class InitialWeather:
    """Continuous seeded synoptic fields give every grid the same initial weather."""

    def __init__(self, config):
        rng = np.random.default_rng(config.d20)
        self.severity = (20 - config.d20) / 19.0
        self.initial_wind_kmh = 6.0 + 34.0 * self.severity
        self.centres = rng.uniform([-65, -35], [65, 65], size=(12, 2))
        self.widths = rng.uniform(7, 22, 12)
        self.amplitudes = rng.uniform(3, 11, 12) * rng.choice([-1, 1], 12)
        self.amplitudes *= 0.25 + 1.25 * self.severity
        self.pressure_bias = 5.0 - 10.0 * self.severity
        self.phase = rng.uniform(0, 2 * np.pi)

    def pressure(self, x, y):
        result = np.zeros_like(x, dtype=float)
        for (cx, cy), width, amp in zip(self.centres, self.widths, self.amplitudes):
            result += amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * width**2))
        return result + self.pressure_bias


class MaskedUpwindConvectionTerm(fp.UpwindConvectionTerm):
    """Upwind weights depend on flow sign only, including zero-flux disk faces.

    FiPy's shared convection implementation otherwise computes 0/0 Peclet
    numbers where both diffusion and velocity are zero. Skipping that unused
    diffusion ratio preserves exact zero transport without tiny leakage terms.
    """

    def _getWeight(self, var, transientGeomCoeff=None, diffusionGeomCoeff=None):
        return super()._getWeight(var, transientGeomCoeff, diffusionGeomCoeff=None)

    def _buildMatrix(self, *args, **kwargs):
        # FiPy 4.0 caches boundary alpha through numpy.where. That array does
        # not follow later flow reversals: an inlet can remain a prescribed
        # source after becoming an outlet, draining moisture below zero.
        # Rebuild these inexpensive boundary contributions each solve.
        for name in ("constraintL", "constraintB"):
            if hasattr(self, name):
                delattr(self, name)
        return super()._buildMatrix(*args, **kwargs)


class Domain:
    def __init__(
        self,
        spec,
        terrain,
        config,
        initial,
        radius,
        child=False,
        climate=None,
        forcing=None,
    ):
        self.spec, self.config = spec, config
        self.mesh = fp.Grid2D(nx=spec.nx, ny=spec.ny, dx=spec.dx, dy=spec.dx) + (
            (spec.x0,),
            (spec.y0,),
        )
        self.x, self.y = np.asarray(self.mesh.cellCenters)
        self.active = self.x**2 + self.y**2 <= radius**2
        self.surface = terrain["surface_water"].ravel()
        self.height = terrain["elevation"].ravel() * config.elevation_metres
        self.evaporation_factor = terrain["evaporation_factor"].ravel()
        self.base_rh = terrain["base_humidity"].ravel()
        # Replace the old normalized lapse by the explicit run altitude scale.
        self.base_temperature = (
            terrain["base_temperature"].ravel() - 0.006 * self.height
        )
        self.terrain = terrain
        self.regional_climate = (
            None
            if climate is None
            else climate.sample(self.x, self.y, self.surface, self.height)
        )
        self.forcing = forcing
        self.forcing_basis = None if forcing is None else forcing.basis(self.x, self.y)
        if self.regional_climate is not None:
            self.base_rh = self.regional_climate.at(0)[1]
        self.time = 0.0
        self.sun = SolarForcing(config)
        self.heating_strength = (
            1 - self.surface
        ) * config.solar_land_heating + self.surface * config.solar_water_heating
        self.thermal_hours = (
            1 - self.surface
        ) * config.land_thermal_hours + self.surface * config.water_thermal_hours
        self.annual_sunlight = (
            self.sun.annual_mean(self.x, self.y)
            if climate is None
            else self.sun.daily_mean(self.x, self.y, 0)
        )
        self.radiation_day = -1
        self.sunlight = fp.CellVariable(
            mesh=self.mesh, value=self.sun.illumination(self.x, self.y, 0) * self.active
        )
        self.solar_heating = fp.CellVariable(
            mesh=self.mesh,
            value=self.heating_strength
            * (self.sunlight.value - self.annual_sunlight)
            * self.active,
        )
        self.thermal_rate = fp.CellVariable(
            mesh=self.mesh, value=1 / self.thermal_hours
        )
        climate = self.climate(0)
        p = initial.pressure(self.x, self.y)
        # Start near the current season's daily-mean radiative equilibrium.
        # Daily air-temperature variations subsequently evolve dynamically.
        seasonal_temperature = (
            self.thermal_hours
            * self.heating_strength
            * (self.sun.daily_mean(self.x, self.y, 0) - self.annual_sunlight)
            if self.regional_climate is None
            else 0.0
        )
        temp = (
            climate
            + seasonal_temperature
            - 0.22 * p
            + 1.5 * np.sin(self.x / 12 + initial.phase)
        )
        # Low rolls start wetter and windier; high rolls favor fair weather.
        # This is an initial-condition bias, not a forced future forecast.
        rh = np.clip(
            self.base_rh - 0.15 + 0.45 * initial.severity - 0.012 * p, 0.15, 1.20
        )
        values = dict(
            pressure=p,
            u=np.full_like(
                p, initial.initial_wind_kmh / np.sqrt(1.0625) / config.km_per_unit
            ),
            v=np.full_like(
                p,
                0.25 * initial.initial_wind_kmh / np.sqrt(1.0625) / config.km_per_unit,
            ),
            temperature=temp,
            humidity=rh * saturation(temp),
            convective_energy=np.zeros_like(p),
        )
        self.fields = {
            name: fp.CellVariable(mesh=self.mesh, value=value, hasOld=True, name=name)
            for name, value in values.items()
        }
        rate, anomaly, _ = self.radiation(
            self.sunlight.value, darkness_weight(self.sunlight.value)
        )
        self.thermal_rate.setValue(rate)
        self.solar_heating.setValue(anomaly * self.active)
        self.boundary = {}
        self.applied_boundary = {}
        if child:
            for name, var in self.fields.items():
                bc = fp.FaceVariable(mesh=self.mesh, value=0.0)
                applied = fp.FaceVariable(mesh=self.mesh, value=0.0)
                var.constrain(applied[self.mesh.exteriorFaces], self.mesh.exteriorFaces)
                self.boundary[name] = bc
                self.applied_boundary[name] = applied
        active_var = fp.CellVariable(mesh=self.mesh, value=self.active.astype(float))
        self.face_active = np.asarray(active_var.arithmeticFaceValue) > 0.999
        if not child:
            self.face_active &= ~np.asarray(self.mesh.exteriorFaces)
        self.diffusivity = fp.FaceVariable(
            mesh=self.mesh, value=self.face_active.astype(float)
        )
        self.velocity = fp.FaceVariable(mesh=self.mesh, rank=1, value=0.0)
        self.divergence = fp.CellVariable(mesh=self.mesh, value=0.0)
        self.target = fp.CellVariable(mesh=self.mesh, value=climate)
        self.rain = np.zeros_like(p)
        self.accumulated = np.zeros_like(p)
        self.convective_accumulated = np.zeros_like(p)
        self.synoptic_source = fp.CellVariable(mesh=self.mesh, value=0.0)
        self.latent_pressure = fp.CellVariable(mesh=self.mesh, value=0.0)
        self.portal_rate = fp.CellVariable(mesh=self.mesh, value=0.0)
        self.accel = (
            0.108
            * (100 / config.km_per_unit) ** 2
            * config.d20_multipliers["pressure_acceleration"]
        )
        self.wave_coupling = 4.0
        self.wave_speed = math.sqrt(self.accel * self.wave_coupling)
        self.background = prevailing_flow(
            self.x, self.y, radius, config.prevailing_wind_kmh / config.km_per_unit
        )
        driving = (
            1 / config.circulation_hours
            if not child and config.prevailing_wind_kmh > 0
            else 0.0
        )
        u, v, pressure, temperature, humidity = (
            self.fields[k] for k in ("u", "v", "pressure", "temperature", "humidity")
        )
        D = self.diffusivity * 0.012 * (100 / config.km_per_unit) ** 2
        drag = fp.CellVariable(
            mesh=self.mesh,
            value=config.wind_drag_scale
            * (
                0.055
                + 0.035 * (1 - self.surface)
                + 0.08 * self.height / config.elevation_metres
            ),
        )
        self.equations = {
            "u": fp.TransientTerm(var=u)
            + MaskedUpwindConvectionTerm(coeff=self.velocity, var=u)
            == fp.DiffusionTerm(coeff=D, var=u)
            + fp.ImplicitSourceTerm(coeff=self.divergence, var=u)
            - fp.ImplicitSourceTerm(coeff=drag + driving, var=u)
            + fp.CellVariable(mesh=self.mesh, value=driving * self.background[0])
            - self.accel * pressure.grad[0],
            "v": fp.TransientTerm(var=v)
            + MaskedUpwindConvectionTerm(coeff=self.velocity, var=v)
            == fp.DiffusionTerm(coeff=D, var=v)
            + fp.ImplicitSourceTerm(coeff=self.divergence, var=v)
            - fp.ImplicitSourceTerm(coeff=drag + driving, var=v)
            + fp.CellVariable(mesh=self.mesh, value=driving * self.background[1])
            - self.accel * pressure.grad[1],
            "pressure": fp.TransientTerm(var=pressure)
            + MaskedUpwindConvectionTerm(coeff=self.velocity, var=pressure)
            == fp.DiffusionTerm(coeff=D, var=pressure)
            + fp.ImplicitSourceTerm(coeff=self.divergence, var=pressure)
            - self.wave_coupling * self.divergence
            - config.thermal_pressure_strength * (temperature - self.target)
            + self.synoptic_source
            + self.latent_pressure
            - fp.ImplicitSourceTerm(coeff=1 / 480.0, var=pressure),
        }
        # Material advection: implicit div correction preserves uniform tracers.
        for name, var in (
            ("temperature", temperature),
            ("humidity", humidity),
            ("convective_energy", self.fields["convective_energy"]),
        ):
            rhs = fp.DiffusionTerm(coeff=D, var=var) + fp.ImplicitSourceTerm(
                coeff=self.divergence, var=var
            )
            if name == "temperature":
                rhs = (
                    rhs
                    + self.target * self.thermal_rate
                    + self.solar_heating
                    + self.portal_rate * config.portal_temperature_c
                    - fp.ImplicitSourceTerm(
                        coeff=self.thermal_rate + self.portal_rate, var=var
                    )
                )
            self.equations[name] = (
                fp.TransientTerm(var=var)
                + MaskedUpwindConvectionTerm(coeff=self.velocity, var=var)
                == rhs
            )
        self.solver = LinearLUSolver(tolerance=1e-9)

    def climate(self, hour):
        """Seasonal regional target, or annual terrain baseline for isolated domains."""
        return (
            self.base_temperature
            if self.regional_climate is None
            else self.regional_climate.at(hour)[0]
        )

    def state(self):
        return {name: np.asarray(var.value).copy() for name, var in self.fields.items()}

    def set_boundary(self, state):
        for name, values in state.items():
            self.boundary[name].setValue(values)
        self.update_boundary()

    def update_boundary(self):
        """Prescribe incoming acoustic information, release the outgoing wave.

        Fixing both p and normal wind overspecifies this wave system. Its
        outgoing characteristic p + Z*u_normal must come from the child,
        while p - Z*u_normal comes from the parent (Z = sqrt(B/A)).
        Scalars and tangential wind use parent inflow and child outflow.
        """
        if not self.boundary:
            return
        cells = np.asarray(self.mesh.faceCellIDs[0])
        normal = np.asarray(self.mesh.faceNormals)
        interior = {key: var.value[cells] for key, var in self.fields.items()}
        parent = {key: var.value for key, var in self.boundary.items()}
        impedance = math.sqrt(self.wave_coupling / self.accel)
        un_child = interior["u"] * normal[0] + interior["v"] * normal[1]
        un_parent = parent["u"] * normal[0] + parent["v"] * normal[1]
        # With material advection, acoustic speeds are u_normal +/- c.
        # Supercritical flow takes both characteristics from the upstream side.
        transport = 0.5 * (un_child + un_parent)
        outgoing = np.where(
            transport + self.wave_speed >= 0,
            interior["pressure"] + impedance * un_child,
            parent["pressure"] + impedance * un_parent,
        )
        incoming = np.where(
            transport - self.wave_speed < 0,
            parent["pressure"] - impedance * un_parent,
            interior["pressure"] - impedance * un_child,
        )
        pressure = 0.5 * (outgoing + incoming)
        un = 0.5 * (outgoing - incoming) / impedance
        inflow = un < 0
        self.applied_boundary["pressure"].setValue(pressure)
        for key, component in (("u", 0), ("v", 1)):
            tangent = np.where(
                inflow,
                parent[key] - un_parent * normal[component],
                interior[key] - un_child * normal[component],
            )
            self.applied_boundary[key].setValue(tangent + un * normal[component])
        for key in ("temperature", "humidity", "convective_energy"):
            self.applied_boundary[key].setValue(
                np.where(inflow, parent[key], interior[key])
            )

    def stable_dt(self):
        speed = np.max(np.hypot(self.fields["u"].value, self.fields["v"].value))
        return min(1.0, 0.4 * self.spec.dx / (speed + self.wave_speed + 1e-12))

    def cloud_cover(self):
        return (
            cloud_fraction(
                self.fields["humidity"].value
                / saturation(self.fields["temperature"].value)
            )
            * self.active
        )

    def radiation(self, light, dark):
        cloud = self.cloud_cover()
        reference = self.annual_sunlight
        if self.regional_climate is not None:
            day = int(self.time // 24)
            if day != self.radiation_day:
                self.daily_light, self.daily_dark = self.sun.daily_conditions(
                    self.x, self.y, self.time
                )
                self.radiation_day = day
            # Balance the seasonal daily mean for a fixed cloud amount. This
            # avoids counting the prescribed annual cycle a second time.
            reference = (
                self.daily_light
                * (1 - self.config.cloud_shading * cloud)
                / np.maximum(
                    1 - self.config.cloud_night_insulation * cloud * self.daily_dark,
                    1e-6,
                )
            )
        return radiative_terms(
            self.config,
            light,
            dark,
            cloud,
            reference,
            self.heating_strength,
            self.thermal_hours,
            self.climate(self.time),
            self.fields["temperature"].value,
        )

    def step(self, dt):
        self.update_boundary()
        for var in self.fields.values():
            var.updateOld()
        self.target.setValue(self.climate(self.time + dt))
        light, dark = self.sun.mean_conditions(self.x, self.y, self.time, dt)
        rate, anomaly, _ = self.radiation(light, dark)
        self.thermal_rate.setValue(rate)
        self.solar_heating.setValue(anomaly * self.active)
        if self.forcing is not None:
            self.synoptic_source.setValue(
                self.forcing.tendency(self.forcing_basis, self.time + dt / 2)
                * self.active
            )
        if self.regional_climate is not None:
            self.portal_rate.setValue(
                self.regional_climate.portal_rate(self.fields["temperature"].value)
                * self.active
            )
        self.update_transport()
        for name in ("u", "v"):
            self.equations[name].solve(self.fields[name], dt=dt, solver=self.solver)
        u = self.fields["u"].value.copy()
        v = self.fields["v"].value.copy()
        angle = 0.18 * dt  # flat-world clockwise turning, same convention as prototype
        self.fields["u"].setValue((u * np.cos(angle) + v * np.sin(angle)) * self.active)
        self.fields["v"].setValue(
            (-u * np.sin(angle) + v * np.cos(angle)) * self.active
        )
        self.update_transport()
        for name in ("pressure", "temperature", "humidity", "convective_energy"):
            self.equations[name].solve(self.fields[name], dt=dt, solver=self.solver)
        t = self.fields["temperature"].value.copy()
        q = self.fields["humidity"].value.copy()
        if q.min() < -1e-6:
            raise FloatingPointError(
                f"Negative humidity in {self.spec.name}; reduce the time step"
            )
        q = np.maximum(q, 0)
        # A shallow column represents unresolved lifting by convergence and
        # terrain. Signed motion includes warming on descent/rain shadows.
        z = self.height.reshape(self.spec.ny, self.spec.nx)
        zy, zx = np.gradient(z, self.spec.dx)
        vertical_motion = (
            self.fields["u"].value * zx.ravel()
            + self.fields["v"].value * zy.ravel()
            - 2000 * self.divergence.value
        )
        evaporation = (
            self.evaporation_factor * self.config.d20_multipliers["evaporation"]
        )
        convective_lift = np.zeros_like(t)
        if self.regional_climate is not None:
            _, _, soil = self.regional_climate.at(self.time + dt)
            evaporation = evaporation * (self.surface + (1 - self.surface) * soil)
            energy, convective_lift, _ = convective_adjustment(
                self.fields["convective_energy"].value,
                t,
                q / saturation(t),
                self.heating_strength
                * light
                * (1 - self.config.cloud_shading * self.cloud_cover()),
                vertical_motion,
                dt,
                self.config.convection_strength,
            )
            self.fields["convective_energy"].setValue(energy * self.active)
        t, q, condensed = moist_adjustment(
            t, q, vertical_motion + convective_lift, evaporation, dt, self.active
        )
        convective_share = convective_lift / np.maximum(
            np.maximum(vertical_motion, 0) + convective_lift, 1e-12
        )
        convective_rain = (
            self.config.moisture_column_kg_m2 * condensed * convective_share
        )
        self.convective_accumulated += convective_rain
        # Approximate column pressure response to latent heat exported aloft.
        # Delayed one substep, limited by the actual condensed water supply.
        self.latent_pressure.setValue(-0.4 * convective_rain / dt)
        self.rain = self.config.moisture_column_kg_m2 * condensed / dt
        self.accumulated += self.config.moisture_column_kg_m2 * condensed
        self.fields["humidity"].setValue(q)
        self.fields["temperature"].setValue(t)
        self.time += dt
        self.sunlight.setValue(
            self.sun.illumination(self.x, self.y, self.time) * self.active
        )
        for name, var in self.fields.items():
            if not np.isfinite(var.value).all():
                raise FloatingPointError(
                    f"Non-finite {name} in {self.spec.name} at {self.time:g} h"
                )
        if (
            np.max(np.abs(self.fields["temperature"].value)) > 100
            or np.max(np.abs(self.fields["pressure"].value)) > 250
        ):
            raise FloatingPointError("Weather left the supported model range")

    def update_transport(self):
        self.velocity.setValue(
            np.asarray(
                [
                    self.fields["u"].arithmeticFaceValue,
                    self.fields["v"].arithmeticFaceValue,
                ]
            )
            * self.face_active
        )
        self.divergence.setValue(self.velocity.divergence)

    def snapshot(self, previous_rain=None, previous_convective_rain=None):
        data = self.state()
        data["relative_humidity"] = np.clip(
            data["humidity"] / saturation(data["temperature"]) * 100, 0, 100
        )
        data["wind_speed"] = np.hypot(data["u"], data["v"]) * self.config.km_per_unit
        # Rain output is the preceding full hour's mean, including all substeps.
        data["precipitation"] = (
            np.zeros_like(self.rain)
            if previous_rain is None
            else self.accumulated - previous_rain
        )
        data["accumulated_precipitation"] = self.accumulated.copy()
        data["sunlight"] = np.asarray(self.sunlight.value).copy()
        # Instantaneous radiative tendency; actual stepping uses time averages.
        rate, anomaly, surface_light = self.radiation(
            data["sunlight"], darkness_weight(data["sunlight"])
        )
        data["cloud_cover"] = self.cloud_cover()
        data["surface_sunlight"] = surface_light * self.active
        data["solar_heating"] = anomaly * self.active
        data["radiative_tendency"] = (
            anomaly + rate * (self.climate(self.time) - data["temperature"])
        ) * self.active
        data["climate_temperature"] = self.climate(self.time)
        data["synoptic_tendency"] = (
            np.zeros_like(self.x)
            if self.forcing is None
            else self.forcing.tendency(self.forcing_basis, self.time)
        ) * self.active
        data["portal_cooling"] = (
            -self.regional_climate.portal_rate(data["temperature"])
            * (data["temperature"] - self.config.portal_temperature_c)
            if self.regional_climate is not None
            else np.zeros_like(self.x)
        )
        data["convective_precipitation"] = (
            np.zeros_like(self.rain)
            if previous_convective_rain is None
            else self.convective_accumulated - previous_convective_rain
        )
        # Potential-temperature gradient removes the fixed altitude lapse.
        theta = (data["temperature"] + 0.006 * self.height).reshape(
            self.spec.ny, self.spec.nx
        )
        gy, gx = np.gradient(theta, self.spec.dx * self.config.km_per_unit)
        data["front_strength"] = 100 * np.hypot(gx, gy).ravel() * self.active
        data = {
            k: v.reshape(self.spec.ny, self.spec.nx).astype(np.float32)
            for k, v in data.items()
        }
        data.update(
            diagnose_grid(
                data,
                self.spec.dx,
                self.config.km_per_unit,
                self.active.reshape(self.spec.ny, self.spec.nx),
            )
        )
        return data


class Coupler:
    def __init__(self, parent, child):
        self.parent, self.child = parent, child
        self.x, self.y = np.asarray(child.mesh.faceCenters)

    def boundary_pair(self, old, new):
        return [
            {
                name: interpolate(self.parent.spec, values, self.x, self.y)
                for name, values in state.items()
            }
            for state in (old, new)
        ]

    def apply(self, pair, alpha):
        self.child.set_boundary(
            {k: (1 - alpha) * pair[0][k] + alpha * pair[1][k] for k in STATE}
        )


class Simulation:
    def __init__(self, config):
        self.config = config
        gc = GeographyConfig.from_file(config.geography_config)
        geo = MidgardGeography.from_output(config.geography, config=gc)
        region_file = (
            Path(config.geography) / "level2" / config.region / "geography.npz"
        )
        if config.region not in {r.name for r in gc.local_regions}:
            raise ValueError(f"Unknown region: {config.region}")
        with np.load(region_file, allow_pickle=False) as data:
            x, y = data["x"], data["y"]
        dx0 = gc.global_dx * config.resolution
        dx1, dx2 = dx0 / 4, dx0 / 16
        # Snap local bounds outwards to parent faces; guarantees proper nesting.
        lx0, lx1 = (
            np.floor((x[0] - gc.local_dx / 2) / dx1) * dx1,
            np.ceil((x[-1] + gc.local_dx / 2) / dx1) * dx1,
        )
        ly0, ly1 = (
            np.floor((y[0] - gc.local_dx / 2) / dx1) * dx1,
            np.ceil((y[-1] + gc.local_dx / 2) / dx1) * dx1,
        )
        px0, px1 = (
            np.floor((lx0 - 2 * dx0) / dx0) * dx0,
            np.ceil((lx1 + 2 * dx0) / dx0) * dx0,
        )
        py0, py1 = (
            np.floor((ly0 - 2 * dx0) / dx0) * dx0,
            np.ceil((ly1 + 2 * dx0) / dx0) * dx0,
        )
        if (
            max(a * a + b * b for a in (px0, px1) for b in (py0, py1))
            >= (gc.world_radius - dx0) ** 2
        ):
            raise ValueError(
                "The continental nest is too close to the disk rim; use a finer resolution"
            )

        def spec(name, x0, x1, y0, y1, dx):
            return GridSpec(
                name,
                float(x0),
                float(y0),
                round((x1 - x0) / dx),
                round((y1 - y0) / dx),
                dx,
            )

        self.specs = [
            spec(
                "global",
                -gc.world_radius,
                gc.world_radius,
                -gc.world_radius,
                gc.world_radius,
                dx0,
            ),
            spec("continental", px0, px1, py0, py1, dx1),
            spec("local", lx0, lx1, ly0, ly1, dx2),
        ]
        self.radius = gc.world_radius
        self.reference_size_km = [
            gc.continent_nx * gc.continent_dx * config.km_per_unit,
            gc.continent_ny * gc.continent_dy * config.km_per_unit,
        ]
        map_grid = geo.generate_grid(gc.continent_bounds, gc.canonical_dx)
        self.map_terrain = {
            f"map_{key}": map_grid[key]
            for key in ("x", "y", "surface_water", "elevation")
        }
        self.map_terrain["map_extent"] = np.array(
            [
                gc.continent_x0,
                gc.continent_x0 + gc.continent_nx * gc.continent_dx,
                gc.continent_y0,
                gc.continent_y0 + gc.continent_ny * gc.continent_dy,
            ]
        )
        metadata = json.loads((Path(config.geography) / "metadata.json").read_text())
        if gc.world_map and "world_reference_footprint" in metadata:
            from PIL import Image

            with Image.open(gc.world_map) as source:
                atlas = source.convert("RGB")
                atlas.thumbnail((1500, 1000))
                self.map_terrain["map_image"] = np.asarray(atlas)
            transform = SvgWorldTransform(
                gc.svg_world_center_x,
                gc.svg_world_center_y,
                gc.svg_world_radius,
                gc.world_radius,
            )
            points = np.asarray(metadata["world_reference_footprint"])
            ax, ay = transform.svg_to_world(points[:, 0], points[:, 1])
            self.map_terrain["map_image_extent"] = np.array(
                [ax.min(), ax.max(), ay.min(), ay.max()]
            )
        self.domains = []
        initial = InitialWeather(config)
        extent = self.map_terrain.get(
            "map_image_extent", self.map_terrain["map_extent"]
        )
        self.regional_climate = RegionalClimate(config, extent)
        self.synoptic_forcing = SynopticForcing(config, gc.world_radius)
        self.geography_hash = hashlib.sha256(
            (Path(config.geography) / "canonical/canonical_geography.npz").read_bytes()
        ).hexdigest()
        for i, s in enumerate(self.specs):
            grid = geo.generate_grid(
                GridBounds(s.x0, s.y0, s.nx * s.dx, s.ny * s.dx), s.dx
            )
            terrain = {
                key: grid[key]
                for key in (
                    "surface_water",
                    "elevation",
                    "base_temperature",
                    "base_humidity",
                    "evaporation_factor",
                    "valid_mask",
                )
            }
            terrain["base_temperature"] = (
                terrain["base_temperature"] + gc.elevation_lapse * terrain["elevation"]
            )
            self.domains.append(
                Domain(
                    s,
                    terrain,
                    config,
                    initial,
                    gc.world_radius,
                    child=i > 0,
                    climate=self.regional_climate,
                    forcing=self.synoptic_forcing,
                )
            )
        # Geography is sampled at each grid's own resolution. Continuous weather
        # perturbations are shared; finer terrain is retained in initial T/q.
        self.couplers = [
            Coupler(self.domains[i], self.domains[i + 1]) for i in range(2)
        ]
        for c in self.couplers:
            state = c.parent.state()
            c.apply(c.boundary_pair(state, state), 0)
        self.step_counts = [0, 0, 0]

    def advance(self, level, interval, boundary_pair=None, cancel=None):
        domain = self.domains[level]
        elapsed = 0.0
        while elapsed < interval - 1e-10:
            if cancel is not None and cancel():
                raise InterruptedError("Simulation cancelled")
            dt = min(interval - elapsed, 1 / (4**level), domain.stable_dt())
            if boundary_pair is not None:
                self.couplers[level - 1].apply(boundary_pair, (elapsed + dt) / interval)
            old = domain.state() if level < 2 else None
            domain.step(dt)
            self.step_counts[level] += 1
            if level < 2:
                pair = self.couplers[level].boundary_pair(old, domain.state())
                self.advance(level + 1, dt, pair, cancel)
            elapsed += dt

    def run(self, output, progress=None, cancel=None):
        from .results import RunWriter

        writer = RunWriter(output, self)
        writer.write(0, [d.snapshot() for d in self.domains])
        try:
            for hour in range(1, self.config.hours + 1):
                previous = [d.accumulated.copy() for d in self.domains]
                previous_convective = [
                    d.convective_accumulated.copy() for d in self.domains
                ]
                self.advance(0, 1.0, cancel=cancel)
                writer.write(
                    hour,
                    [
                        d.snapshot(p, c)
                        for d, p, c in zip(self.domains, previous, previous_convective)
                    ],
                )
                if progress:
                    progress(hour, self.config.hours)
        except BaseException:
            writer.finish("incomplete")
            raise
        writer.finish("complete")
        return Path(output)
