"""Physical, archive and lifecycle checks for the local atmosphere."""

from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from weather.atmosphere import Atmosphere3DConfig
from weather.atmosphere.prepare import (
    sample_domain,
    sounding,
    thermal_tendency,
    prepare_files,
    erf_inputs,
)
from weather.atmosphere.backend import completed_native_outputs, ERFBackend
from weather.config import RunConfig, ROOT

HAS_NETCDF = importlib.util.find_spec("netCDF4") is not None


class AtmospherePhysicsTests(unittest.TestCase):
    def test_land_water_solar_response_uses_physical_heating_rates(self):
        c = Atmosphere3DConfig(width_km=16, centre_x=0, centre_y=0)
        terrain = sample_domain(c)
        terrain["annual_temperature"][:] = 290 - 273.15
        terrain["temperature_amplitude"][:] = 0
        terrain["elevation_m"][:] = 0
        terrain["portal_weight"][:] = 0
        temperature = np.full((8, 8), 290.0)
        terrain["surface_water"][:] = 0
        land = thermal_tendency(c, terrain, temperature, 0, 6)
        terrain["surface_water"][:] = 1
        water = thermal_tendency(c, terrain, temperature, 0, 6)
        self.assertTrue(np.all(land > 0))
        np.testing.assert_allclose(
            water / land, c.world.solar_water_heating / c.world.solar_land_heating
        )

    def test_invalid_grid_and_time(self):
        for updates in (
            {"spacing_km": 0},
            {"width_km": 241},
            {"levels": True},
            {"top_m": 4000},
            {"hours": float("nan")},
            {"centre_x": 2},
            {"ranks": 0},
            {"seed": -1},
            {"surface_interval_s": 77},
            {"volume_interval_s": 350},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                Atmosphere3DConfig(**updates)

    def test_original_erf_world_settings_are_readable(self):
        config = Atmosphere3DConfig(world=RunConfig(season="summer", d20=16))
        metadata = config.to_dict()
        metadata["world"].update(
            d20_influence=0, hours=24, resolution=2, weather_seed=1729
        )
        self.assertEqual(Atmosphere3DConfig.from_dict(metadata), config)
        metadata["world"]["d20_influence"] = 0.05
        with self.assertRaisesRegex(ValueError, "initial-condition-only"):
            Atmosphere3DConfig.from_dict(metadata)

    def test_sounding_has_physical_units_and_vertical_structure(self):
        c = Atmosphere3DConfig()
        fair = sounding(replace(c, sounding="fair"), 298)
        storm = sounding(replace(c, sounding="storm"), 298)
        self.assertTrue(np.all(np.diff(fair[:, 0]) > 0))
        self.assertTrue(np.all(np.diff(fair[:, 1]) > 0))
        self.assertGreater(storm[0, 2], fair[0, 2])
        self.assertGreater(storm[50, 3] - storm[0, 3], fair[50, 3] - fair[0, 3])
        self.assertTrue(np.all(storm[:, 2] >= 0))
        self.assertGreater(storm[-1, 0], c.top_m)

    def test_d20_changes_initial_state_only(self):
        c = Atmosphere3DConfig(width_km=16)
        harsh = replace(c, world=replace(c.world, d20=1))
        fair = replace(c, world=replace(c.world, d20=20))
        a, b = sounding(harsh, 298), sounding(fair, 298)
        self.assertGreater(a[0, 2], b[0, 2])
        terrain = sample_domain(c)
        temp = np.full((c.cells, c.cells), 290.0)
        np.testing.assert_array_equal(
            thermal_tendency(harsh, terrain, temp, 50, 12),
            thermal_tendency(fair, terrain, temp, 50, 12),
        )
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "harsh", Path(tmp) / "fair"
            ta, pa = prepare_files(harsh, a)
            tb, pb = prepare_files(fair, b)
            self.assertNotEqual(
                (a / "sounding.txt").read_bytes(), (b / "sounding.txt").read_bytes()
            )
            self.assertEqual(
                (a / "inflow.txt").read_bytes(), (b / "inflow.txt").read_bytes()
            )
            self.assertEqual(erf_inputs(harsh, ta, pa), erf_inputs(fair, tb, pb))

    def test_portal_only_cools_and_heating_decays_with_height(self):
        c = Atmosphere3DConfig(width_km=16)
        terrain = sample_domain(c)
        terrain["portal_weight"][:] = 1
        noportal = replace(c, world=replace(c.world, portal_strength=0))
        warm = np.full((c.cells, c.cells), 280.0)
        delta = thermal_tendency(c, terrain, warm, 0, 6) - thermal_tendency(
            noportal, terrain, warm, 0, 6
        )
        self.assertTrue(np.all(delta < 0))
        cold = np.full_like(warm, 230.0)
        np.testing.assert_array_equal(
            thermal_tendency(c, terrain, cold, 0, 6),
            thermal_tendency(noportal, terrain, cold, 0, 6),
        )
        np.testing.assert_allclose(
            thermal_tendency(c, terrain, warm, 1000, 6),
            thermal_tendency(c, terrain, warm, 0, 6) / np.e,
        )

    def test_geography_registration_and_rim_rejection(self):
        c = Atmosphere3DConfig(width_km=16, centre_x=1, centre_y=2)
        t = sample_domain(c)
        self.assertAlmostEqual(t["x"].mean(), 1)
        self.assertAlmostEqual(t["y"].mean(), 2)
        self.assertAlmostEqual(float(t["source_spacing_km"]), 27.5)
        self.assertEqual(t["terrain_nodes"].shape, (c.cells + 1, c.cells + 1))
        with self.assertRaisesRegex(ValueError, "rim"):
            sample_domain(replace(c, centre_x=128))

    def test_input_deck_is_reproducible_and_uses_si(self):
        c = Atmosphere3DConfig(width_km=16)
        with tempfile.TemporaryDirectory() as d:
            t, p = prepare_files(c, d)
            deck = erf_inputs(c, t, p)
            self.assertEqual(deck, erf_inputs(c, t, p))
            self.assertIn("erf.pbl_type = YSUNew", deck)
            self.assertIn("erf.moisture_model = WSM6", deck)
            self.assertIn("geometry.prob_extent = 16000", deck)
            self.assertNotIn("synoptic_strength", deck)
            self.assertNotIn("convective_energy", deck)

    def test_domain_trials_can_hold_sounding_and_bubble_location_fixed(self):
        base = Atmosphere3DConfig(width_km=16, centre_x=0, centre_y=0)
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "narrow", Path(d) / "wide"
            for config, path in ((base, a), (replace(base, width_km=32), b)):
                t, p = prepare_files(config, path, sounding_temperature_k=298)
                deck = erf_inputs(config, t, p, bubble_offset_km=(1.25, -2.0))
                settings = dict(line.split(" = ", 1) for line in deck.splitlines())
                half_width_m = config.width_km * 500
                self.assertEqual(
                    float(settings["midgard.bubble_x"]), half_width_m + 1250
                )
                self.assertEqual(
                    float(settings["midgard.bubble_y"]), half_width_m - 2000
                )
            for name in ("sounding.txt", "inflow.txt"):
                self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())

    def test_incomplete_native_writes_are_not_committed(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "log"
            log.write_text(
                "Writing native checkpoint checkpoint00000\nWriting native 3D plotfile volume00000\nWriting 2D native plotfile surface00000\nCoarse STEP 1 starts ...\nWriting native 3D plotfile volume00010\nSIGINT\n"
            )
            plots, checks = completed_native_outputs(log)
            self.assertEqual(plots, {"volume00000", "surface00000"})
            self.assertEqual(checks, {"checkpoint00000"})


@unittest.skipUnless(HAS_NETCDF, "optional netCDF4 not installed")
class AtmosphereArchiveTests(unittest.TestCase):
    def setUp(self):
        from weather.atmosphere.archive import ArchiveWriter

        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        self.config = Atmosphere3DConfig(width_km=16, levels=16)
        self.terrain = sample_domain(self.config)
        self.terrain["elevation_m"][:] = 100
        np.savez_compressed(self.path / "terrain.npz", **self.terrain)
        self.writer = ArchiveWriter(self.path, self.config, self.terrain)
        shape = (16, 8, 8)
        z = np.broadcast_to(np.linspace(200, 12000, 16)[:, None, None], shape).copy()
        self.volume = {
            "height_msl": z,
            "temperature": 290 - 0.006 * z,
            "absolute_pressure": 101325 * np.exp(-z / 8000),
            "relative_humidity": np.full(shape, 70.0),
            "wind_speed": np.full(shape, 5.0),
            "u": np.full(shape, 4.0),
            "v": np.full(shape, 3.0),
            "w": np.zeros(shape),
        }
        self.writer.write("volume", 0, self.volume)
        self.writer.write("surface", 0, {k: a[0] for k, a in self.volume.items()})

    def tearDown(self):
        from weather.atmosphere.archive import AtmosphereRun

        AtmosphereRun.read.cache_clear()
        AtmosphereRun.read_field.cache_clear()
        self.temp.cleanup()

    def test_netcdf_archive_roundtrip(self):
        from weather.atmosphere.archive import AtmosphereRun, dataset

        run = AtmosphereRun(self.path)
        np.testing.assert_allclose(
            run.read(0)["temperature"], self.volume["temperature"], rtol=1e-7
        )
        with dataset(next((self.path / "volume").glob("*.nc"))) as f:
            self.assertEqual(f["temperature"].dimensions, ("time", "z", "y", "x"))
            self.assertTrue(f["temperature"].filters()["zlib"])

    def test_altitude_interpolation_and_mask(self):
        from weather.atmosphere.archive import AtmosphereRun

        run = AtmosphereRun(self.path)
        np.testing.assert_allclose(run.slice(0, "temperature", 1500), 281, atol=2e-5)
        self.assertTrue(run.slice(0, "temperature", 50).mask.all())
        self.assertTrue(run.slice(0, "temperature", 15000).mask.all())
        x, y = self.terrain["x"].mean(), self.terrain["y"].mean()
        self.assertAlmostEqual(
            run.query(x, y, seconds=0, altitude_m=1500)["temperature"], 281, places=4
        )
        self.assertEqual(run.profile(x, y, 0)["height_msl"].shape, (16,))
        with self.assertRaises(ValueError):
            run.query(x, y, seconds=0, altitude_m=50)
        with self.assertRaises(ValueError):
            run.query(100, 100, seconds=0)
        with self.assertRaises(ValueError):
            run.read(1)

    def test_rejects_bad_frame_without_committing_time(self):
        bad = dict(self.volume, temperature=np.full((16, 8, 8), float("nan")))
        with self.assertRaises(FloatingPointError):
            self.writer.write("volume", 900, bad)
        self.assertEqual(self.writer.metadata["volume_times"], [0.0])
        self.assertFalse(list((self.path / "volume").glob("*.tmp.nc")))

    def test_headless_maps_have_correct_labels(self):
        from matplotlib.figure import Figure
        from weather.atmosphere.plotting import draw_map
        from weather.atmosphere.archive import AtmosphereRun

        figure = Figure()
        axis = draw_map(AtmosphereRun(self.path), figure, 0, "absolute_pressure")
        self.assertIn("lowest model layer", axis.get_title())
        self.assertEqual(figure.axes[1].get_ylabel(), "Pa")

    def test_viewer_sections_follow_terrain_and_render_cloud_cells(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from weather.atmosphere.archive import AtmosphereRun
        from weather.atmosphere.plotting import (
            draw_section,
            draw_volume,
            section_values,
        )

        volume = dict(self.volume, qc=np.zeros_like(self.volume["temperature"]))
        volume["qi"] = np.zeros_like(volume["qc"])
        volume["qc"][6, 2, 4] = 0.0004
        self.writer.write("volume", 60, volume)
        run = AtmosphereRun(self.path)
        self.assertIn("qc", run.fields(60, "volume"))
        with patch.object(run, "read", side_effect=AssertionError("Full frame read")):
            for east_west, cell in ((True, 4), (False, 2)):
                height, values, _, units = section_values(
                    run, 60, "cloud_condensate", 2, 4, east_west
                )
                self.assertAlmostEqual(
                    height[6, cell], volume["height_msl"][6, 2, 4] / 1000, places=6
                )
                self.assertAlmostEqual(values[6, cell], 0.4)
                self.assertEqual(units, "g/kg dry air")
            figure = Figure()
            canvas = FigureCanvasAgg(figure)
            axis = draw_section(run, figure, 60, "temperature", 3000, 2, 4, False)
            self.assertIn("North", axis.get_xlabel())
            canvas.draw()
            figure.clear()
            axis = draw_volume(run, figure, 60, "cloud_condensate", 3000, 2, 4, True)
            self.assertEqual(axis.name, "3d")
            self.assertEqual(axis.collections[-1].get_array().size, 1)
            canvas.draw()

    def test_precipitation_uses_accumulation_and_actual_intervals(self):
        from weather.atmosphere.archive import AtmosphereRun

        native = self.path / "native"
        native.mkdir()
        seconds = range(0, 3601, 300)
        log = []
        for t in seconds:
            name = f"surface{t:05d}"
            (native / name).mkdir()
            log += [f"Writing 2D native plotfile {name}", "Coarse STEP 1 starts ..."]
        (native / "engine.log").write_text("\n".join(log))

        def fake_extract(path, engine):
            t = int(path.name[7:])
            fill = lambda value: np.full((1, 8, 8), value)
            return t, {
                "temp_k_0": fill(280.0),
                "pressure_k_0": fill(95000.0),
                "qv_k_0": fill(0.005),
                "u_east_k_0": fill(2.0),
                "v_north_k_0": fill(0.0),
                "height_msl_k_0": fill(200.0),
                "precip_total_accum": fill(4 * (t / 3600) ** 2),
            }

        backend = ERFBackend(self.config)
        backend.converted = set()
        with patch("weather.atmosphere.backend.extract", side_effect=fake_extract):
            backend._ingest(self.writer)
        last = AtmosphereRun(self.path).read(3600, "surface")
        np.testing.assert_allclose(last["hourly_precipitation"], 4)
        np.testing.assert_allclose(
            last["precipitation"], (4 - 4 * (3300 / 3600) ** 2) * 12, rtol=1e-6
        )
        self.assertEqual(last["precipitation_accumulated"].dtype, np.float64)


@unittest.skipUnless(
    HAS_NETCDF and os.environ.get("MIDGARD_TEST_ERF") == "1",
    "set MIDGARD_TEST_ERF=1 for native integration tests",
)
class ERFIntegrationTests(unittest.TestCase):
    def test_native_restart_matches_uninterrupted_and_cancellation_preserves_data(self):
        from weather.atmosphere.archive import AtmosphereRun

        c = Atmosphere3DConfig(
            width_km=16,
            levels=16,
            hours=1 / 60,
            ranks=1,
            surface_interval_s=60,
            volume_interval_s=60,
            checkpoint_interval_s=60,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "restart"
            ERFBackend(c).run(first)
            ERFBackend(replace(c, hours=2 / 60)).run(first, resume=True)
            whole = root / "whole"
            ERFBackend(replace(c, hours=2 / 60)).run(whole)
            a, b = AtmosphereRun(first), AtmosphereRun(whole)
            self.assertEqual(a.metadata["status"], "complete")
            for name in ("temperature", "u", "v", "w", "qv", "absolute_pressure"):
                np.testing.assert_allclose(
                    a.read(120)[name],
                    b.read(120)[name],
                    rtol=2e-5,
                    atol=2e-5,
                    err_msg=name,
                )
            cancel_dir = root / "cancelled"
            reached = [False]
            ERFBackend(replace(c, hours=1)).run(
                cancel_dir,
                progress=lambda t, _: reached.__setitem__(0, t >= 61),
                cancel=lambda: reached[0],
            )
            stopped = AtmosphereRun(cancel_dir)
            self.assertEqual(stopped.metadata["status"], "cancelled")
            self.assertIn(60, stopped.times())
            self.assertLess(stopped.hours, 1)


if __name__ == "__main__":
    unittest.main()
