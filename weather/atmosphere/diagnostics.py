"""Snapshot budget estimates, distinct from discrete solver conservation errors."""

import numpy as np

from .archive import AtmosphereRun, atomic_json

SPECIES = ("qv", "qc", "qi", "qr", "qs", "qg")


def totals_and_fluxes(fields, spacing_m):
    rho = fields["density"].astype(float)
    volume = fields["cell_volume"].astype(float)
    qt = sum(fields[k].astype(float) for k in SPECIES)
    temp = fields["temperature"].astype(float)
    liquid = fields["qc"] + fields["qr"]
    ice = fields["qi"] + fields["qs"] + fields["qg"]
    velocity2 = sum(fields[k].astype(float) ** 2 for k in ("u", "v", "w"))
    specific = (
        717.5 * temp
        + fields["qv"] * (1410 * (temp - 273.15) + 2.5e6)
        + liquid * 4186 * (temp - 273.15)
        + ice * (2106 * (temp - 273.15) - 3.34e5)
        + (1 + qt) * (9.81 * fields["height_msl"] + 0.5 * velocity2)
    )
    densities = {"dry_mass": rho, "water": rho * qt, "energy": rho * specific}
    result = {
        key: float(np.sum(a * volume, dtype=np.float64)) for key, a in densities.items()
    }
    for key, a in densities.items():
        advected = a + fields["absolute_pressure"] if key == "energy" else a
        xflux = advected * fields["u"] * volume / spacing_m
        yflux = advected * fields["v"] * volume / spacing_m
        result[key + "_outflow_rate"] = float(
            xflux[:, :, -1].sum()
            - xflux[:, :, 0].sum()
            + yflux[:, -1, :].sum()
            - yflux[:, 0, :].sum()
        )
    result["thermal_power"] = float(
        np.sum(rho * 1004.5 * fields["thermal_tendency"] * volume)
    )
    return result


def integrate(times, values):
    return float(
        np.sum(
            0.5 * (np.asarray(values[:-1]) + np.asarray(values[1:])) * np.diff(times)
        )
    )


def report(directory):
    run = AtmosphereRun(directory)
    times = run.times()
    if not times:
        raise ValueError("No completed atmospheric volumes to assess")
    dx = run.metadata["config"]["spacing_km"] * 1000
    series = []
    maxima = {
        k: 0.0
        for k in (
            "updraft_m_s",
            "downdraft_m_s",
            "cloud_kg_kg",
            "rain_kg_kg",
            "snow_kg_kg",
            "graupel_kg_kg",
        )
    }
    minima = {k: float("inf") for k in SPECIES}
    for t in times:
        a = run.read(t)
        item = totals_and_fluxes(a, dx)
        item["seconds"] = t
        series.append(item)
        for key, field in (
            ("updraft_m_s", "w"),
            ("cloud_kg_kg", "qc"),
            ("rain_kg_kg", "qr"),
            ("snow_kg_kg", "qs"),
            ("graupel_kg_kg", "qg"),
        ):
            maxima[key] = max(maxima[key], float(a[field].max()))
        maxima["downdraft_m_s"] = max(maxima["downdraft_m_s"], float(-a["w"].min()))
        for key in minima:
            minima[key] = min(minima[key], float(a[key].min()))
    # Match the volume budget window, even when a failed run saved later surface frames.
    surface_times = [t for t in run.times("surface") if times[0] <= t <= times[-1]]
    if (
        not surface_times
        or surface_times[0] != times[0]
        or surface_times[-1] != times[-1]
    ):
        raise ValueError("Surface and volume budget endpoints must coincide")
    surfaces = [run.read(t, "surface") for t in surface_times]
    s0, s1 = surfaces[0], surfaces[-1]
    precipitation = float(
        np.sum(s1["precipitation_accumulated"] - s0["precipitation_accumulated"])
        * dx**2
    )
    surface_water_rates, surface_heat_rates = [], []
    for a in surfaces:
        sensible, moisture = a["sensible_flux"], a["moisture_flux"]
        if np.any(sensible == -999) or np.any(moisture == -999):
            raise ValueError("Native surface flux diagnostics are unavailable")
        # Native sensible flux is rho*w'theta'; convert with the surface Exner estimate.
        exner = (a["absolute_pressure"] / 100000) ** (287 / 1004.5)
        vapor_enthalpy = 1850 * (a["temperature"] - 273.15) + 2.5e6
        surface_water_rates.append(float(np.sum(moisture) * dx**2))
        surface_heat_rates.append(
            float(np.sum(1004.5 * exner * sensible + vapor_enthalpy * moisture) * dx**2)
        )
    water_input = integrate(surface_times, surface_water_rates)
    surface_heat = integrate(surface_times, surface_heat_rates)
    # Sedimentation carries the condensate's enthalpy and potential energy out.
    fallout_energy = 0.0
    for a, b in zip(surfaces[:-1], surfaces[1:]):
        temp = 0.5 * (a["temperature"] + b["temperature"])
        potential = 9.81 * run.terrain["elevation_m"]
        rain = b["rain_accumulated"] - a["rain_accumulated"]
        frozen = (
            b["snow_accumulated"]
            + b["graupel_accumulated"]
            - a["snow_accumulated"]
            - a["graupel_accumulated"]
        )
        fallout_energy += float(
            np.sum(
                rain * (4186 * (temp - 273.15) + potential)
                + frozen * (2106 * (temp - 273.15) - 3.34e5 + potential)
            )
            * dx**2
        )
    residuals = {}
    native_fluxes = run.directory / "native/boundary_fluxes.csv"
    flux_rows = None
    exact_mass_export = None
    mass_log = run.directory / "native/mass_fluxes.csv"
    if mass_log.exists():
        mass_rows = {}
        for line in mass_log.read_text().splitlines()[1:]:
            try:
                end, dt, amount = map(float, line.split(","))
                if (
                    np.isfinite([end, dt, amount]).all()
                    and times[0] < end <= times[-1]
                    and dt > 0
                ):
                    mass_rows[end] = (dt, amount)
            except ValueError:
                continue
        ordered = sorted(mass_rows)
        if (
            ordered
            and abs(sum(mass_rows[t][0] for t in ordered) - (times[-1] - times[0]))
            < 1e-5
        ):
            exact_mass_export = sum(mass_rows[t][1] for t in ordered)
    if native_fluxes.exists():
        rows = {}
        for line in native_fluxes.read_text().splitlines()[1:]:
            try:
                values = [float(x) for x in line.split(",")]
                if (
                    len(values) == 4
                    and np.isfinite(values).all()
                    and times[0] <= values[0] <= times[-1]
                ):
                    rows[values[0]] = values[1:]
            except ValueError:
                continue
        flux_times = sorted(rows)
        if flux_times and flux_times[0] == times[0] and flux_times[-1] == times[-1]:
            flux_rows = np.array([rows[t] for t in flux_times])
    for name in ("dry_mass", "water", "energy"):
        change = series[-1][name] - series[0][name]
        boundary = integrate(times, [s[name + "_outflow_rate"] for s in series])
        if flux_rows is not None:
            boundary = integrate(
                flux_times, flux_rows[:, ("dry_mass", "water", "energy").index(name)]
            )
        if name == "dry_mass" and exact_mass_export is not None:
            boundary = exact_mass_export
        heating = (
            integrate(times, [s["thermal_power"] for s in series])
            if name == "energy"
            else 0.0
        )
        source = (
            water_input
            if name == "water"
            else surface_heat if name == "energy" else 0.0
        )
        sink = (
            precipitation
            if name == "water"
            else fallout_energy if name == "energy" else 0.0
        )
        residual = change + boundary + sink - source - heating
        residuals[name] = {
            "units": {"dry_mass": "kg", "water": "kg", "energy": "J"}[name],
            "change": change,
            "estimated_lateral_export": boundary,
            "prescribed_heating_input": heating,
            "surface_exchange_input": source,
            "precipitation_export": sink,
            "sampled_residual": residual,
            "relative_to_initial": residual / max(abs(series[0][name]), 1),
        }
    result = {
        "status": run.metadata["status"],
        "duration_s": run.metadata["completed_seconds"],
        "budget_window_s": [times[0], times[-1]],
        "engine": run.metadata["engine"],
        "maxima": maxima,
        "minimum_mixing_ratios": minima,
        "max_surface_precipitation_mm": float(s1["precipitation_accumulated"].max()),
        "surface_precipitation_kg": precipitation,
        "budgets": residuals,
        "series": series,
        "budget_method": "Snapshot quadrature, cell-centred lateral fluxes, surface sensible/moisture fluxes and estimated fallout enthalpy. Upper and lower advective boundaries are impermeable. Energy omits sponge work, surface stress work and unresolved diffusion fluxes. Residuals include sampling error and are NOT discrete solver conservation errors or acceptance certificates.",
        "boundary_flux_method": (
            "Native face reconstruction every dynamical step"
            if flux_rows is not None
            else "Cell-centred volume snapshots (coarse estimate)"
        ),
        "dry_mass_flux_method": (
            "ERF acoustic-substep averaged continuity flux"
            if exact_mass_export is not None
            else "Reconstructed flux estimate"
        ),
        "wall_seconds": run.metadata.get("wall_seconds"),
        "peak_sampled_rss_bytes": run.metadata.get("peak_sampled_rss_bytes"),
        "disk_bytes": sum(
            p.stat().st_size for p in run.directory.rglob("*") if p.is_file()
        ),
    }
    if "lateral_sponge" in run.metadata.get("calibration", {}):
        result["sponge_budget_terms"] = (
            "Dry mass, water and energy budgets omit sources from the lateral sponge."
        )
    atomic_json(run.directory / "diagnostics.json", result)
    return result
