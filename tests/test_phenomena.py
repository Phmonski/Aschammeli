"""Weather signals: required ingredients, thresholds, and archive integration."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from weather.phenomena import (
    diagnose,
    diagnose_grid,
    indicators,
    RISK_FIELDS,
    OUTPUT_FIELDS,
    CATEGORICAL_FIELDS,
)


class IndicatorTests(unittest.TestCase):
    def test_cold_or_cloudy_weather_alone_is_not_a_hazard(self):
        data = diagnose([-20.0, 0.0, 25.0], [100.0, 100.0, 100.0], 0.0, 0.0, 0.2)
        for key in RISK_FIELDS:
            np.testing.assert_array_equal(data[key], 0)

    def test_dry_windstorm_thresholds(self):
        data = diagnose(20.0, 30.0, [49.9, 50.0, 64.9, 65.0, 89.9, 90.0], 0.0, 0.0)
        np.testing.assert_array_equal(data["storm_risk"], [0, 1, 1, 2, 2, 3])
        np.testing.assert_array_equal(data["thunderstorm_risk"], 0)
        np.testing.assert_array_equal(data["hail_risk"], 0)

    def test_snow_phase_partition_and_intensity(self):
        data = diagnose([-5.0, 0.0, 1.0, 2.0, 10.0], 90.0, 0.0, 4.0, 0.0)
        np.testing.assert_allclose(data["snowfall_water_equivalent"], [4, 4, 2, 0, 0])
        np.testing.assert_array_equal(data["snow_intensity"], [3, 3, 2, 0, 0])
        data = diagnose(-3.0, 95.0, 0.0, [0.09, 0.1, 0.99, 1.0, 3.99, 4.0], 0.0)
        np.testing.assert_array_equal(data["snow_intensity"], [0, 1, 1, 2, 2, 3])

    def test_blizzard_requires_both_snow_and_wind(self):
        data = diagnose(
            [-5.0, -5.0, -5.0, 10.0, -5.0],
            95.0,
            [34.0, 56.0, 72.0, 100.0, 100.0],
            [4.0, 0.5, 2.0, 10.0, 0.0],
            0.0,
        )
        np.testing.assert_array_equal(data["blizzard_risk"], [0, 2, 3, 0, 0])
        self.assertEqual(int(data["snow_intensity"][0]), 3)

    def test_thunderstorm_requires_moist_precipitating_air(self):
        data = diagnose(
            [25.0, 25.0, 25.0, 5.0, 25.0],
            [90.0, 90.0, 50.0, 90.0, 90.0],
            10.0,
            [0.0, 2.0, 8.0, 8.0, 8.0],
            [0.2, 0.0, 0.2, 0.2, 0.08],
        )
        np.testing.assert_array_equal(data["thunderstorm_risk"], [0, 2, 0, 0, 3])
        # No daylight input: organized precipitation can signal thunder at night.
        self.assertEqual(
            int(diagnose(10.0, 90.0, 5.0, 3.0, 0.03)["thunderstorm_risk"]), 2
        )

    def test_hail_needs_stronger_convection_proxy_than_thunder(self):
        data = diagnose(
            22.0, 90.0, 10.0, [3.0, 4.0, 8.0, 15.0, 20.0], [0.2, 0.04, 0.08, 0.15, 0.0]
        )
        np.testing.assert_array_equal(data["hail_risk"], [0, 1, 2, 3, 0])
        self.assertEqual(int(diagnose(-5.0, 100.0, 90.0, 20.0, 0.2)["hail_risk"]), 0)

    def test_simultaneous_signals_and_dominant_event(self):
        data = diagnose(22.0, 95.0, 100.0, 16.0, 0.2)
        self.assertEqual(
            {i["kind"] for i in indicators(data)},
            {"storm_risk", "thunderstorm_risk", "hail_risk"},
        )
        self.assertEqual(int(data["weather_events"]), 4)
        cold = diagnose(-5.0, 95.0, 100.0, 5.0, 0.2)
        self.assertEqual(int(cold["weather_events"]), 5)
        # A low thunder signal must not hide a severe windstorm on the overview.
        self.assertEqual(
            int(diagnose(10.0, 80.0, 100.0, 0.6, 0.0)["weather_events"]), 2
        )

    def test_invalid_disk_cells_have_no_signals(self):
        data = diagnose([22.0, -5.0], 100.0, 100.0, 20.0, 0.2, valid=[False, False])
        for value in data.values():
            np.testing.assert_array_equal(value, 0)

    def test_convergence_uses_world_units_and_does_not_invent_rim_lift(self):
        x, y = np.meshgrid(np.arange(5.0), np.arange(4.0))
        base = dict(
            u=-0.1 * x,
            v=-0.1 * y,
            temperature=np.full(x.shape, 22.0),
            relative_humidity=np.full(x.shape, 90.0),
            precipitation=np.full(x.shape, 16.0),
        )
        data = diagnose_grid(base, 1.0, 110.0, np.ones(x.shape, bool))
        np.testing.assert_allclose(data["wind_convergence"], 0.2)
        scaled = dict(base, u=2 * base["u"], v=2 * base["v"])
        np.testing.assert_allclose(
            diagnose_grid(scaled, 2.0, 55.0, True)["wind_convergence"], 0.2
        )
        mask = np.ones(x.shape, bool)
        mask[:, 0] = False
        uniform = dict(base, u=np.where(mask, 0.5, 0.0), v=np.zeros(x.shape))
        np.testing.assert_array_equal(
            diagnose_grid(uniform, 1.0, 110.0, mask)["wind_convergence"], 0
        )


class ArchiveIndicatorTests(unittest.TestCase):
    def setUp(self):
        # A tiny controlled archive exercises actual saved-run readers/renderers
        # without forcing artificial extremes into the PDE model.
        from weather.model import GridSpec, STATE

        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        specs = [
            GridSpec("global", 0, 0, 4, 4, 1.0),
            GridSpec("continental", 0, 0, 4, 4, 1.0),
            GridSpec("local", 0, 0, 4, 4, 1.0),
        ]
        from dataclasses import asdict

        metadata = dict(
            format_version=1,
            completed_hours=1,
            status="complete",
            world_radius=128.0,
            config=dict(
                region="alba_chryseia",
                season="summer",
                start_hour=6,
                d20=10,
                elevation_metres=4500.0,
                km_per_unit=110.0,
            ),
            grids=[asdict(s) for s in specs],
        )
        (self.path / "metadata.json").write_text(json.dumps(metadata))
        terrain = {
            f"{i}_{k}": np.full((4, 4), v)
            for i in range(3)
            for k, v in dict(valid_mask=1, surface_water=0.0, elevation=0.0).items()
        }
        np.savez_compressed(self.path / "terrain.npz", **terrain)
        x, y = np.meshgrid(np.arange(4.0) + 0.5, np.arange(4.0) + 0.5)
        self.raw = {}
        for hour in (0, 1):
            # Left half cold snow; right half warm heavy rain with convergence.
            fields = {key: np.zeros((4, 4)) for key in STATE}
            fields.update(
                u=1.0 - 0.1 * x,
                v=-0.1 * y,
                temperature=np.where(x < 2, -5.0, 22.0),
                relative_humidity=np.full((4, 4), 95.0),
                precipitation=np.full((4, 4), 16.0) if hour else np.zeros((4, 4)),
                accumulated_precipitation=np.full((4, 4), 16.0 * hour),
            )
            frame = {
                f"{i}_{key}": value.astype(np.float32)
                for i in range(3)
                for key, value in fields.items()
            }
            np.savez_compressed(self.path / f"hour_{hour:05d}.npz", **frame)
            self.raw[hour] = frame
        from weather.results import WeatherRun

        self.run = WeatherRun(self.path)

    def tearDown(self):
        self.run.frame.cache_clear()
        self.temp.cleanup()

    def test_legacy_derived_signals_do_not_rewrite_archives(self):
        before = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in self.path.iterdir()
        }
        cold = self.run.query(0.5, 1.5, 1)
        warm = self.run.query(2.5, 1.5, 1)
        self.assertEqual(cold["blizzard_risk"], 3)
        self.assertEqual(warm["hail_risk"], 3)
        self.assertEqual(cold["phenomena_source"], "derived from archived weather")
        self.assertIn("Blizzard-like", cold["phenomena_summary"])
        self.assertIn("Hail potential", warm["phenomena_summary"])
        self.assertEqual(
            before,
            {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.path.iterdir()
            },
        )
        for key, value in self.raw[1].items():
            np.testing.assert_array_equal(self.run.frame(1)[key], value)

    def test_point_signals_match_interpolated_weather_without_fractional_codes(self):
        q = self.run.query(1.99, 1.5, 1)
        # Bilinear temperature is warm here, so it must not report snow/blizzard
        # simply because the containing cell's centre is cold.
        self.assertGreater(q["temperature"], 0)
        self.assertEqual(q["blizzard_risk"], 0)
        self.assertEqual(q["snowfall_water_equivalent"], 0)
        self.assertEqual(q["hail_risk"], 3)
        for key in CATEGORICAL_FIELDS:
            self.assertIsInstance(q[key], int)
        self.assertEqual(self.run.query(2.01, 1.5, 1)["hail_risk"], 3)

    def test_point_classification_respects_archived_thresholds(self):
        from copy import deepcopy
        from weather.phenomena import RULES

        rules = deepcopy(RULES)
        rules["storm_wind_kmh"] = [150.0, 180.0, 200.0]
        self.assertGreater(self.run.query(0.5, 1.5, 0)["storm_risk"], 0)
        self.run.metadata["phenomena"] = {"rules": rules, "version": 1}
        self.assertEqual(self.run.query(0.5, 1.5, 0)["storm_risk"], 0)

    def test_maps_and_animation_show_discrete_indicators(self):
        from weather.plotting import WeatherMap, available_fields, export_animation
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from PIL import Image

        plot = WeatherMap(self.run)
        FigureCanvasAgg(plot.figure)
        for field in (*CATEGORICAL_FIELDS, "precipitation_type"):
            self.assertIn(field, available_fields(self.run))
            for view in ("global", "continental", "local"):
                plot.draw(1, field, view)
                plot.figure.canvas.draw()
                self.assertEqual(len(plot.figure.axes), 2)
                self.assertEqual(
                    len(plot.colorbar.get_ticks()),
                    (
                        7
                        if field == "precipitation_type"
                        else 6 if field == "weather_events" else 4
                    ),
                )
        out = self.path / "signals.gif"
        export_animation(self.run, out, field="weather_events")
        with Image.open(out) as image:
            self.assertEqual(image.n_frames, 2)

    def test_cloud_opacity_increases_with_coverage_without_stacking_nests(self):
        from weather.plotting import WeatherMap
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        # These fixture nests have identical extents: only the finest should
        # contribute opacity. Clear sky must reveal the background completely.
        for level in range(3):
            for hour in (0, 1):
                self.run.frame(hour)[f"{level}_cloud_cover"] = np.full((4, 4), 0.5)
        plot = WeatherMap(self.run)
        FigureCanvasAgg(plot.figure)
        plot.draw(1, "cloud_cover", "local")
        plot.figure.canvas.draw()
        images = plot.axis.images
        self.assertEqual(len(images), 3)
        self.assertTrue(np.ma.getmaskarray(images[0].get_array()).all())
        self.assertTrue(np.ma.getmaskarray(images[1].get_array()).all())
        self.assertFalse(np.ma.getmaskarray(images[2].get_array()).any())
        cmap = images[2].get_cmap()
        self.assertEqual(cmap(0.0)[3], 0.0)
        self.assertGreater(cmap(1.0)[3], 0.9)


if __name__ == "__main__":
    unittest.main()
