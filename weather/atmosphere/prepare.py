"""Geography, explicit soundings, and ERF input generation."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from geography import GeographyConfig, GridBounds, MidgardGeography
from ..climate import RegionalClimate
from ..solar import SolarForcing

RD, CP, G = 287.0, 1004.5, 9.81


def saturation_mixing_ratio(temperature_k, pressure_pa):
    t = np.asarray(temperature_k) - 273.15
    e = 611.2 * np.exp(17.67 * t / (t + 243.5))
    return 0.622 * e / np.maximum(np.asarray(pressure_pa) - e, 1.0)


def sounding(config, surface_k):
    """z MSL, theta K, vapor g/kg dry air, u/v m/s; ERF integrates HSE.

    Profiles are fantasy initial conditions, not observations. The storm profile
    has more low-level moisture and greater shear. Thermal structure is shared.
    """
    z = np.linspace(0, config.top_m + 2000, 261)
    severity = config.severity
    lapse = 0.0065
    tropopause = min(12000.0, (surface_k - 220) / lapse)
    temperature = np.maximum(surface_k - lapse * z, surface_k - lapse * tropopause)
    rh = (0.50 + 0.38 * severity) * np.exp(-z / 11000)
    p = np.empty_like(z)
    p[0] = 101325.0
    for k in range(1, len(z)):
        # Integrate virtual-temperature HSE; two fixed-point updates include vapor.
        tm = (temperature[k] + temperature[k - 1]) / 2
        pm = p[k - 1]
        for _ in range(3):
            q = float(saturation_mixing_ratio(tm, pm) * (rh[k] + rh[k - 1]) / 2)
            tv = tm * (1 + q / 0.622) / (1 + q)
            p[k] = p[k - 1] * np.exp(-G * (z[k] - z[k - 1]) / (RD * tv))
            pm = (p[k] + p[k - 1]) / 2
    q = rh * saturation_mixing_ratio(temperature, p)
    theta = temperature * (100000 / p) ** (RD / CP)
    u = 2 + severity * 5 + (3 + 17 * severity) * np.minimum(z / 6000, 1)
    v = np.full_like(z, 1 + 2 * severity)
    return np.column_stack((z, theta, q * 1000, u, v))


def sample_domain(config):
    world = config.world
    gc = GeographyConfig.from_file(world.geography_config)
    if world.region not in {r.name for r in gc.local_regions}:
        raise ValueError(f"Unknown region: {world.region}")
    if config.centre_x is None:
        with np.load(
            Path(world.geography) / "level2" / world.region / "geography.npz",
            allow_pickle=False,
        ) as a:
            cx, cy = (float((a[k][0] + a[k][-1]) / 2) for k in ("x", "y"))
    else:
        cx, cy = config.centre_x, config.centre_y
    width = config.width_km / world.km_per_unit
    corners = [
        (cx + x * width / 2, cy + y * width / 2) for x in (-1, 1) for y in (-1, 1)
    ]
    if max(x * x + y * y for x, y in corners) >= gc.world_radius**2:
        raise ValueError("Local 3D domain crosses the Midgard rim")
    geo = MidgardGeography.from_output(world.geography, config=gc)
    bounds = GridBounds(cx - width / 2, cy - width / 2, width, width)
    grid = geo.generate_grid(bounds, config.spacing_km / world.km_per_unit)
    x, y = np.meshgrid(grid["x"], grid["y"])
    height = (
        grid["elevation"] * world.elevation_metres
        if config.terrain
        else np.zeros_like(x)
    )
    extent = [
        gc.continent_x0,
        gc.continent_x0 + gc.continent_nx * gc.continent_dx,
        gc.continent_y0,
        gc.continent_y0 + gc.continent_ny * gc.continent_dy,
    ]
    climate = RegionalClimate(world, extent)
    columns = climate.sample(x, y, grid["surface_water"], height)
    initial_t, rh, soil = columns.at(0)
    if np.max(height) > config.top_m / 3:
        raise ValueError("Terrain must lie below one third of the model top")
    # Shared nodal terrain for both engine and archive, retaining source resolution.
    nodes = np.linspace(-width / 2, width / 2, config.cells + 1)
    xn, yn = np.meshgrid(cx + nodes, cy + nodes)
    hn = (
        geo.sample("elevation", xn, yn) * world.elevation_metres
        if config.terrain
        else np.zeros_like(xn)
    )
    return dict(
        x=grid["x"],
        y=grid["y"],
        elevation_m=height,
        terrain_nodes=hn,
        surface_water=grid["surface_water"],
        climate_temperature=initial_t,
        annual_temperature=columns.data["annual_temperature"],
        temperature_amplitude=columns.data["temperature_amplitude"],
        portal_weight=climate.portal_weight(x, y),
        soil=soil,
        extent=np.array([bounds.x0, bounds.x0 + width, bounds.y0, bounds.y0 + width]),
        world_radius=np.array(gc.world_radius),
        source_spacing_km=np.array(max(geo.dx, geo.dy) * world.km_per_unit),
    )


def thermal_tendency(config, terrain, temperature_k, height_agl, hour):
    """Reference implementation of adapter sources, in physical K/s.

    This intentionally remains prescribed fantasy heating; it is not a radiation
    transfer or soil-energy model. No D20-dependent parameters enter this function.
    """
    w = config.world
    water = terrain["surface_water"]
    x, y = np.meshgrid(terrain["x"], terrain["y"])
    sun = SolarForcing(w)
    light = sun.illumination(x, y, hour)
    target = terrain["annual_temperature"] + terrain["temperature_amplitude"] * np.sin(
        sun.seasonal_phase(hour)
    )
    target = (
        (1 - water) * target
        + water * np.maximum(target, -1.8)
        - 0.006 * terrain["elevation_m"]
    )
    h = (1 - water) * w.solar_land_heating + water * w.solar_water_heating
    tau = (1 - water) * w.land_thermal_hours + water * w.water_thermal_hours
    temperature_c = np.asarray(temperature_k) - 273.15
    heat = h * (light - sun.daily_mean(x, y, hour)) + (target - temperature_c) / tau
    portal = (
        -w.portal_strength
        * terrain["portal_weight"]
        * np.maximum(temperature_c - w.portal_temperature_c, 0)
        / w.portal_cooling_hours
    )
    taper = np.exp(-np.maximum(height_agl, 0) / 1000)
    return (
        (heat + portal) * taper / 3600
        if config.forcing
        else np.zeros_like(temperature_k)
    )


def prepare_files(config, directory, *, sounding_temperature_k=None):
    directory = Path(directory)
    terrain = sample_domain(config)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "terrain.npz", **terrain)
    if sounding_temperature_k is None:
        sounding_temperature_k = (
            float(
                np.mean(terrain["climate_temperature"] + 0.006 * terrain["elevation_m"])
            )
            + 273.15
        )
    profile = sounding(config, sounding_temperature_k)
    np.savetxt(
        directory / "sounding.txt",
        profile,
        header=f"1013.25 {profile[0,1]:.12g} {profile[0,2]:.12g}",
        comments="",
        fmt="%.12g",
    )
    # D20 changes the initial state, never the later external boundary supply.
    inflow_config = replace(config, world=replace(config.world, d20=10))
    inflow = sounding(inflow_config, sounding_temperature_k)
    np.savetxt(
        directory / "inflow.txt",
        inflow,
        header=f"1013.25 {inflow[0,1]:.12g} {inflow[0,2]:.12g}",
        comments="",
        fmt="%.12g",
    )
    n = config.cells
    nodes = np.linspace(0, config.width_km * 1000, n + 1)
    with (directory / "terrain.txt").open("w") as f:
        f.write(f"{n+1}\n{n+1}\n")
        np.savetxt(f, nodes)
        np.savetxt(f, nodes)
        np.savetxt(f, terrain["terrain_nodes"].T.ravel())
    # Adapter reads a small immutable map per MPI rank; x varies fastest.
    keys = (
        "elevation_m",
        "surface_water",
        "annual_temperature",
        "temperature_amplitude",
        "portal_weight",
    )
    np.savetxt(
        directory / "surface.txt",
        np.stack([terrain[k] for k in keys], axis=-1).reshape(-1, len(keys)),
        header=str(n),
        comments="",
        fmt="%.12g",
    )
    (directory / "config.json").write_text(
        json.dumps(config.to_dict(), indent=2) + "\n"
    )
    return terrain, profile


def erf_inputs(config, terrain, profile, *, bubble_offset_km=None):
    """Input names are tied to native/erf/lock.json, not an unversioned API."""
    from ..solar import SEASON_PHASE

    n, w = config.cells, config.world
    z = config.top_m * np.linspace(0, 1, config.levels + 1) ** 1.4
    if bubble_offset_km is None:
        rng = np.random.default_rng(config.seed)
        bubble_x, bubble_y = (
            config.width_km * 1000 * (0.5 + rng.uniform(-0.04, 0.04, size=2))
        )
    else:
        bubble_x, bubble_y = (config.width_km / 2 + np.asarray(bubble_offset_km)) * 1000
    values = {
        "erf.prob_name": "UserDefined",
        "erf.init_type": "input_sounding",
        "erf.input_sounding_file": "sounding.txt",
        "stop_time": round(config.hours * 3600),
        "max_step": 10000000,
        "geometry.prob_extent": [config.width_km * 1000] * 2 + [config.top_m],
        "geometry.is_periodic": [0, 0, 0],
        "amr.n_cell": [n, n, config.levels],
        "amr.max_level": 0,
        "amr.blocking_factor": 1,
        "amr.max_grid_size": 32,
        "amr.no_box_split_dir": 2,
        "xlo.type": "Outflow",
        "xhi.type": "Outflow",
        "ylo.type": "Outflow",
        "yhi.type": "Outflow",
        "zlo.type": "surface_layer",
        "zhi.type": "SlipWall",
        "erf.terrain_type": "StaticFittedMesh",
        "erf.terrain_file_name": "terrain.txt",
        "erf.terrain_z_levels": z.tolist(),
        "erf.use_gravity": True,
        "erf.use_coriolis": True,
        "erf.coriolis_3d": False,
        "erf.latitude": 90,
        "erf.rotational_time_period": 4 * np.pi / config.turning_rate_s,
        "erf.substepping_type": "Implicit",
        "erf.cfl": config.cfl,
        "erf.substepping_cfl": 0.7,
        "erf.dt_max": config.max_timestep_s,
        "erf.dt_max_initial": 0.25,
        "erf.change_max": 1.1,
        "erf.moisture_model": "WSM6",
        "erf.pbl_type": "YSUNew",
        "erf.pbl_ysu_coriolis_freq": config.turning_rate_s,
        "erf.les_type": "Smagorinsky2D",
        "erf.Cs": 0.18,
        "erf.molec_diff_type": "None",
        "erf.most.z0": 0.1,
        "erf.most.roughness_type_sea": "charnock",
        "erf.most.zref": 10,
        "erf.rayleigh_damp_W": True,
        "erf.rayleigh_zdamp": 6000,
        "erf.rayleigh_dampcoef": 0.003,
        "erf.dycore_horiz_adv_type": "Upwind_3rd",
        "erf.dycore_vert_adv_type": "Upwind_3rd",
        "erf.moistscal_horiz_adv_type": "WENO3",
        "erf.moistscal_vert_adv_type": "WENO3",
        "erf.plot_file_1": "volume",
        "erf.plot_per_1": config.volume_interval_s,
        "erf.plot_vars_1": "density x_velocity y_velocity z_velocity pressure temp theta qv qc qi qrain qsnow qgraup z_phys detJ",
        "erf.plot2d_file_1": "surface",
        "erf.plot2d_per_1": config.surface_interval_s,
        "erf.plot2d_vars_1": "z_surf precip_total_accum precip_rain_accum precip_snow_accum precip_graupel_accum integrated_qv integrated_qc integrated_qi integrated_qr integrated_qs integrated_qg sens_flux laten_flux",
        "erf.plot2d_level_sets_1": "lowest",
        "erf.plot2d.level_set.lowest.coordinate": "model_index",
        "erf.plot2d.level_set.lowest.values": 0,
        "erf.plot2d.level_set.lowest.fields": "temp pressure qv u_east v_north w height_msl",
        "erf.check_file": "checkpoint",
        "erf.check_per": config.checkpoint_interval_s,
        "erf.data_log": "mass.log",
        "erf.energy_data_log": "energy.log",
        "erf.sum_period": config.surface_interval_s,
        "erf.v": 0,
        "midgard.enabled": True,
        "midgard.output_interval": config.surface_interval_s,
        "midgard.max_timestep_s": config.max_timestep_s,
        "midgard.forcing": config.forcing,
        "midgard.surface_file": "surface.txt",
        "midgard.sounding_file": "inflow.txt",
        "midgard.map_x0": float(terrain["extent"][0]),
        "midgard.map_y0": float(terrain["extent"][2]),
        "midgard.map_dx": config.spacing_km / w.km_per_unit,
        "midgard.phase": SEASON_PHASE[w.season],
        "midgard.start": w.start_hour,
        "midgard.year": w.sun_year_days,
        "midgard.orbit": w.sun_orbit_radius,
        "midgard.patch": w.sun_patch_radius,
        "midgard.mean_y": w.sun_mean_y,
        "midgard.shift": w.sun_seasonal_shift,
        "midgard.tilt": w.sun_tilt_degrees,
        "midgard.edge": w.sun_edge_fraction,
        "midgard.land_heat": w.solar_land_heating,
        "midgard.water_heat": w.solar_water_heating,
        "midgard.land_tau": w.land_thermal_hours,
        "midgard.water_tau": w.water_thermal_hours,
        "midgard.portal_strength": w.portal_strength,
        "midgard.portal_temp": w.portal_temperature_c,
        "midgard.portal_tau": w.portal_cooling_hours,
        "midgard.bubble_k": 2.0,
        "midgard.bubble_x": float(bubble_x),
        "midgard.bubble_y": float(bubble_y),
    }

    def render(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (list, tuple)):
            return " ".join(map(str, v))
        return str(v)

    return "\n".join(f"{key} = {render(value)}" for key, value in values.items()) + "\n"
