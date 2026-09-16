"""Behavioral checks for nesting, hourly output, queries, and reproducibility."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from weather.config import RunConfig
from weather.model import (
    Simulation,
    InitialWeather,
    GridSpec,
    interpolate,
    Domain,
    Coupler,
    STATE,
)
from weather.results import WeatherRun


class ConfigurationTests(unittest.TestCase):
    def test_reference_map_is_9900_km_wide_by_default(self):
        from geography import GeographyConfig
        from weather.config import ROOT

        geometry = GeographyConfig.from_file(ROOT / "geography_config.json")
        config = RunConfig()
        self.assertEqual(
            geometry.continent_nx * geometry.continent_dx * config.km_per_unit, 9900.0
        )
        self.assertEqual(geometry.local_dx * config.km_per_unit, 27.5)

    def test_invalid_inputs(self):
        for kw in (
            {"d20": 0},
            {"d20": 21},
            {"d20": 1.2},
            {"d20": True},
            {"hours": 0},
            {"hours": 1.5},
            {"km_per_unit": float("nan")},
            {"season": "monsoon"},
            {"resolution": 3},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                RunConfig(**kw)

    def test_seed_is_reproducible_and_changes_synoptic_fields(self):
        x, y = np.meshgrid(np.linspace(-50, 50, 20), np.linspace(-20, 50, 20))
        a = InitialWeather(RunConfig(d20=7)).pressure(x, y)
        b = InitialWeather(RunConfig(d20=7)).pressure(x, y)
        c = InitialWeather(RunConfig(d20=8)).pressure(x, y)
        np.testing.assert_array_equal(a, b)
        self.assertGreater(np.std(a - c), 1.0)

    def test_low_rolls_bias_toward_harsh_initial_weather(self):
        harsh = InitialWeather(RunConfig(d20=1))
        fair = InitialWeather(RunConfig(d20=20))
        self.assertGreater(harsh.initial_wind_kmh, fair.initial_wind_kmh)
        self.assertGreater(
            np.abs(harsh.amplitudes).mean(), np.abs(fair.amplitudes).mean()
        )
        self.assertLess(harsh.pressure_bias, fair.pressure_bias)

    def test_entry_point_has_no_import_side_effects(self):
        import midgard_nested_coriolis as entry

        self.assertEqual(entry.GLOBAL_DT, 1.0)
        self.assertFalse(hasattr(entry, "global_domain"))


class NestingTests(unittest.TestCase):
    def test_affine_spatial_interpolation(self):
        spec = GridSpec("test", 0, 0, 10, 8, 1.0)
        x, y = np.meshgrid(spec.x, spec.y)
        tx, ty = np.array([1.2, 3.7, 7.9]), np.array([2.4, 5.7, 6.0])
        np.testing.assert_allclose(
            interpolate(spec, 2 * x - 3 * y + 4, tx, ty),
            2 * tx - 3 * ty + 4,
            atol=1e-12,
        )

    @staticmethod
    def domain(name, origin, n, dx, child=False):
        spec = GridSpec(name, origin, origin, n, n, dx)
        terrain = {
            k: np.ones((n, n)) * value
            for k, value in {
                "surface_water": 1.0,
                "elevation": 0.0,
                "evaporation_factor": 0.0,
                "base_humidity": 0.6,
                "base_temperature": 12.0,
                "valid_mask": 1.0,
            }.items()
        }
        return Domain(
            spec,
            terrain,
            RunConfig(resolution=4),
            InitialWeather(RunConfig()),
            5.0,
            child,
        )

    def test_flow_reversal_changes_inlet_to_outlet_without_negative_tracer(self):
        import fipy as fp
        from weather.model import MaskedUpwindConvectionTerm
        from fipy.solvers.scipy import LinearLUSolver

        mesh = fp.Grid1D(nx=10, dx=1.0)
        q = fp.CellVariable(mesh=mesh, value=0.001, hasOld=True)
        q.constrain(0.02, mesh.exteriorFaces)
        velocity = fp.FaceVariable(mesh=mesh, rank=1, value=(1.0,))
        eq = (
            fp.TransientTerm(var=q) + MaskedUpwindConvectionTerm(coeff=velocity, var=q)
            == 0
        )
        for direction in (1.0, -1.0, 1.0, -1.0):
            velocity.setValue((direction,))
            for _ in range(3):
                q.updateOld()
                eq.solve(q, dt=0.2, solver=LinearLUSolver())
                self.assertGreaterEqual(q.value.min(), 0.001 - 1e-10)
                self.assertLessEqual(q.value.max(), 0.02 + 1e-10)

    def test_boundary_interpolates_space_and_time(self):
        parent = self.domain("parent", -4.0, 8, 1.0)
        child = self.domain("child", -2.0, 8, 0.5, True)
        coupler = Coupler(parent, child)
        a = {k: 2 * parent.x - parent.y for k in STATE}
        b = {k: v + 8 for k, v in a.items()}
        pair = coupler.boundary_pair(a, b)
        for alpha in (0, 0.25, 1):
            coupler.apply(pair, alpha)
            for var in child.boundary.values():
                np.testing.assert_allclose(
                    var.value, 2 * coupler.x - coupler.y + 8 * alpha
                )

    def test_closed_disk_faces_have_zero_transport(self):
        domain = self.domain("disk", -6.0, 12, 1.0)
        domain.step(0.1)
        self.assertTrue(np.all(domain.velocity.value[:, ~domain.face_active] == 0))
        self.assertTrue(np.all(domain.diffusivity.value[~domain.face_active] == 0))
        self.assertTrue(np.isfinite(domain.fields["humidity"].value).all())

    def test_uniform_moisture_survives_material_transport(self):
        domain = self.domain("disk", -4.0, 8, 1.0)
        domain.fields["humidity"].setValue(0.0001)
        domain.fields["pressure"].setValue(0.0)
        domain.step(0.05)
        np.testing.assert_allclose(domain.fields["humidity"].value, 0.0001, atol=1e-10)


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name) / "run"
        cls.simulation = Simulation(RunConfig(hours=2, resolution=4, d20=13))
        cls.simulation.run(cls.path)
        cls.saved = WeatherRun(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.saved.frame.cache_clear()
        cls.temp.cleanup()

    def test_hourly_output_and_nested_clocks(self):
        self.assertEqual(self.saved.hours, 2)
        self.assertEqual(self.saved.metadata["status"], "complete")
        np.testing.assert_allclose(
            [d.time for d in self.simulation.domains], 2.0, atol=1e-12
        )
        self.assertEqual(self.simulation.step_counts, [2, 8, 32])
        for hour in range(3):
            for values in self.saved.frame(hour).values():
                self.assertTrue(np.isfinite(values).all())

    def test_precipitation_totals_match_hourly_rates(self):
        for level in range(3):
            first, second = self.saved.frame(1), self.saved.frame(2)
            np.testing.assert_allclose(
                second[f"{level}_accumulated_precipitation"]
                - first[f"{level}_accumulated_precipitation"],
                second[f"{level}_precipitation"],
                atol=1e-6,
            )
            self.assertTrue(np.all(second[f"{level}_precipitation"] >= 0))

    def test_queries_choose_finest_grid_and_reject_invalid_coordinates_time(self):
        s = self.saved.specs[2]
        self.assertEqual(
            self.saved.query(float(s.x.mean()), float(s.y.mean()), 1)["grid"], "local"
        )
        self.assertEqual(self.saved.query(90.0, 0.0, 1)["grid"], "global")
        for args in (
            (200.0, 0.0, 1),
            (float("nan"), 0.0, 1),
            (0.0, 0.0, 3),
            (0.0, 0.0, 1.5),
        ):
            with self.assertRaises(ValueError):
                self.saved.query(*args)

    def test_saved_run_is_portable_and_output_not_overwritten(self):
        self.assertIn("summary", self.saved.query(-10.0, 24.0, 1))
        self.assertIn("geography_sha256", self.saved.metadata)
        with self.assertRaises(FileExistsError):
            self.simulation.run(self.path)

    def test_indicators_are_saved_and_do_not_modify_weather(self):
        from weather.phenomena import OUTPUT_FIELDS, CATEGORICAL_FIELDS, RULES

        self.assertEqual(self.saved.metadata["phenomena"]["rules"], RULES)
        for level, domain in enumerate(self.simulation.domains):
            before = domain.state()
            domain.snapshot()
            for key in before:
                np.testing.assert_array_equal(before[key], domain.state()[key])
            with np.load(self.path / "hour_00001.npz") as frame:
                for key in OUTPUT_FIELDS:
                    self.assertIn(f"{level}_{key}", frame.files)
                for key in CATEGORICAL_FIELDS:
                    self.assertEqual(frame[f"{level}_{key}"].dtype, np.uint8)

    def test_sunlight_is_synchronized_on_all_grids_and_queries(self):
        from weather.solar import SolarForcing

        sun = SolarForcing(self.simulation.config)
        for hour in range(3):
            for level, spec in enumerate(self.saved.specs):
                x, y = np.meshgrid(spec.x, spec.y)
                expected = sun.illumination(x, y, hour) * (
                    x * x + y * y <= self.simulation.radius**2
                )
                np.testing.assert_allclose(
                    self.saved.frame(hour)[f"{level}_sunlight"], expected, atol=1e-7
                )
            query = self.saved.query(-10.0, 24.0, hour)
            self.assertAlmostEqual(
                query["sunlight"], float(sun.illumination(-10.0, 24.0, hour))
            )
            self.assertEqual(query["daylight"], query["sunlight"] > 0)
            self.assertGreaterEqual(query["cloud_cover"], 0)
            self.assertLessEqual(query["cloud_cover"], 1)
            self.assertAlmostEqual(
                query["surface_sunlight"],
                query["sunlight"]
                * (1 - self.simulation.config.cloud_shading * query["cloud_cover"]),
            )

    def test_old_archive_without_solar_diagnostics_still_opens(self):
        from weather.plotting import WeatherMap, available_fields
        import shutil

        out = Path(self.temp.name) / "legacy"
        out.mkdir()
        metadata = dict(self.saved.metadata, completed_hours=0)
        metadata["config"] = {
            key: value
            for key, value in metadata["config"].items()
            if not key.startswith(("sun_", "solar_", "cloud_"))
            and "thermal_hours" not in key
        }
        (out / "metadata.json").write_text(json.dumps(metadata))
        shutil.copyfile(self.path / "terrain.npz", out / "terrain.npz")
        np.savez_compressed(
            out / "hour_00000.npz",
            **{
                key: value
                for key, value in self.saved.frame(0).items()
                if not key.endswith(
                    ("sunlight", "solar_heating", "cloud_cover", "radiative_tendency")
                )
            },
        )
        old = WeatherRun(out)
        self.assertNotIn("daylight", old.query(-10.0, 24.0, 0))
        self.assertNotIn("sunlight", available_fields(old))
        plot = WeatherMap(old)
        plot.draw(0, "temperature")
        with self.assertRaisesRegex(ValueError, "not stored"):
            plot.draw(0, "sunlight")

    def test_new_solar_layers_render(self):
        from weather.plotting import WeatherMap
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        plot = WeatherMap(self.saved)
        FigureCanvasAgg(plot.figure)
        for field in (
            "sunlight",
            "solar_heating",
            "surface_sunlight",
            "cloud_cover",
            "radiative_tendency",
        ):
            for view in ("global", "continental", "local"):
                plot.draw(1, field, view)
                plot.figure.canvas.draw()
                self.assertEqual(len(plot.figure.axes), 2)

    def test_extended_colorbar_keeps_its_size_across_redraws_and_layer_changes(self):
        from weather.plotting import WeatherMap
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        plot = WeatherMap(self.saved)
        FigureCanvasAgg(plot.figure)
        positions = {}
        for field in ("precipitation",) * 5 + (
            "atlas",
            "temperature",
            "snowfall_water_equivalent",
            "convective_precipitation",
            "precipitation",
        ):
            plot.draw(1, field, "local")
            plot.figure.canvas.draw()
            self.assertEqual(len(plot.figure.axes), 2)
            if field == "atlas":
                self.assertFalse(plot.color_axis.get_visible())
                continue
            position = plot.color_axis.get_position().bounds
            extended = field != "temperature"
            expected_height = plot.axis.get_position().height / (
                1.05 if extended else 1.0
            )
            self.assertAlmostEqual(position[3], expected_height, places=10)
            if extended:
                if "extended" in positions:
                    np.testing.assert_allclose(
                        position, positions["extended"], atol=1e-10
                    )
                positions["extended"] = position

    def test_cancel_retains_complete_frames(self):
        out = Path(self.temp.name) / "cancelled"
        sim = Simulation(RunConfig(hours=2, resolution=4))
        with self.assertRaises(InterruptedError):
            sim.run(out, cancel=lambda: True)
        run = WeatherRun(out)
        self.assertEqual(run.metadata["status"], "incomplete")
        self.assertEqual(run.hours, 0)
        self.assertTrue((out / "hour_00000.npz").exists())

    def test_animation_contains_multiple_frames(self):
        from weather.plotting import export_animation
        from PIL import Image

        out = Path(self.temp.name) / "weather.gif"
        export_animation(self.saved, out)
        with Image.open(out) as image:
            self.assertEqual(image.n_frames, 3)


if __name__ == "__main__":
    unittest.main()
