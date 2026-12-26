"""Solar geometry, daily illumination, and seasonal forcing."""

from dataclasses import replace
import unittest

import numpy as np

from weather.config import RunConfig
from weather.solar import SolarForcing


class SolarGeometryTests(unittest.TestCase):
    def test_tilt_lengthens_summer_days_and_shortens_winter_days(self):
        durations = {}
        for season in ("spring", "summer", "winter"):
            sun = SolarForcing(RunConfig(season=season, start_hour=0))
            phase = sun.seasonal_phase(0)
            # North point for summer, central point for winter (outside polar night).
            y = 42 if season == "summer" else 0
            durations[season] = (
                sum(
                    float(sun.illumination(0, y, h, seasonal_phase=phase)) > 0
                    for h in np.arange(0.025, 24, 0.05)
                )
                * 0.05
            )
            self.assertLess(sun.position(0, seasonal_phase=phase).z, 0)
        self.assertAlmostEqual(durations["spring"], 12.0)
        self.assertGreater(durations["summer"], 14.0)
        self.assertLess(durations["summer"], 16.0)
        self.assertGreater(durations["winter"], 0.0)
        self.assertLess(durations["winter"], 10.0)

    def test_tilted_path_is_a_circle_with_a_seasonally_lifted_centre(self):
        for season in ("summer", "winter"):
            config = RunConfig(season=season, start_hour=0)
            sun = SolarForcing(config)
            phase = sun.seasonal_phase(0)
            positions = np.array(
                [
                    [p.x, p.y, p.z]
                    for h in np.arange(0, 24, 0.5)
                    for p in [sun.position(h, seasonal_phase=phase)]
                ]
            )
            centre = positions.mean(axis=0)
            np.testing.assert_allclose(
                np.linalg.norm(positions - centre, axis=1), config.sun_orbit_radius
            )
            self.assertEqual(np.sign(centre[2]), 1 if season == "summer" else -1)
            self.assertGreater(np.ptp(positions[:, 1]), 30.0)

    def test_vertical_orbit_and_below_disk_night(self):
        sun = SolarForcing(RunConfig(start_hour=0, sun_tilt_degrees=0))
        self.assertGreater(sun.position(6).x, 0)
        self.assertLess(sun.position(18).x, 0)
        self.assertGreater(sun.position(12).z, 0)
        self.assertLess(sun.position(0).z, 0)
        for hour in (0, 5, 6, 18, 19, 23):
            np.testing.assert_array_equal(
                sun.illumination([0, 20, -40], [0, 10, 42], hour), 0
            )
        self.assertGreater(float(sun.illumination(0, 5, 12)), 0.99)

    def test_seasonal_shift_and_year_period(self):
        config = RunConfig(start_hour=0, sun_tilt_degrees=0)
        sun = SolarForcing(config)
        self.assertAlmostEqual(sun.position(0).y, config.sun_mean_y)
        self.assertAlmostEqual(
            sun.position(config.sun_year_days * 6).y,
            config.sun_mean_y + config.sun_seasonal_shift,
        )
        self.assertAlmostEqual(
            sun.position(config.sun_year_days * 18).y,
            config.sun_mean_y - config.sun_seasonal_shift,
        )
        np.testing.assert_allclose(
            sun.illumination(0, 25, 12),
            sun.illumination(0, 25, 12 + 365 * 24),
            atol=1e-12,
        )

    def test_finite_smooth_edge(self):
        sun = SolarForcing(RunConfig(start_hour=0, sun_tilt_degrees=0))
        position = sun.position(12)
        radius = sun.config.sun_patch_radius
        edge = radius * sun.config.sun_edge_fraction
        offsets = np.array([0, radius - edge, radius - edge / 2, radius, radius + 1])
        np.testing.assert_allclose(
            sun.illumination(position.x + offsets, position.y, 12),
            [1, 1, 0.5, 0, 0],
            atol=1e-12,
        )

    def test_northern_polar_night_lasts_many_days(self):
        winter = SolarForcing(RunConfig(season="winter", start_hour=0))
        for day in range(-30, 31):
            self.assertEqual(float(winter.daily_mean(0, 42, day * 24)), 0)
        summer = SolarForcing(RunConfig(season="summer", start_hour=0))
        self.assertGreater(float(summer.daily_mean(0, 42, 0)), 0.2)
        self.assertGreater(float(winter.daily_mean(0, 0, 0)), 0)

    def test_light_reaches_east_before_west(self):
        sun = SolarForcing(RunConfig(start_hour=0, sun_seasonal_shift=0))
        self.assertGreater(
            float(sun.illumination(44, 5, 7)), float(sun.illumination(-44, 5, 7))
        )
        self.assertLess(
            float(sun.illumination(44, 5, 17)), float(sun.illumination(-44, 5, 17))
        )

    def test_daily_mean_is_independent_of_start_clock(self):
        config = RunConfig()
        sun = SolarForcing(config)
        other = SolarForcing(replace(config, start_hour=17))
        x, y = np.array([-40, 0, 40]), np.array([-10, 10, 42])
        reference = sun.daily_mean(x, y, 0)
        self.assertTrue(np.all((reference > 0) & (reference < 1)))
        np.testing.assert_allclose(reference, other.daily_mean(x, y, 0), atol=1e-12)
        np.testing.assert_allclose(
            sun.illumination(x, y, 0),
            SolarForcing(replace(config, start_hour=0)).illumination(
                x, y, 6, seasonal_phase=sun.seasonal_phase(0)
            ),
        )

    def test_bad_parameters_rejected(self):
        for kw in (
            {"sun_orbit_radius": 0},
            {"sun_patch_radius": -1},
            {"sun_year_days": 0},
            {"sun_seasonal_shift": -1},
            {"solar_land_heating": -1},
            {"solar_water_heating": float("nan")},
            {"land_thermal_hours": 0},
            {"water_thermal_hours": float("inf")},
            {"sun_mean_y": float("nan")},
            {"sun_edge_fraction": 0},
            {"sun_edge_fraction": 1.01},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                RunConfig(**kw)

    def test_invalid_orbit_tilt(self):
        for tilt in (-1, float("nan"), float("inf"), 45):
            with self.subTest(tilt=tilt), self.assertRaises(ValueError):
                RunConfig(sun_tilt_degrees=tilt)


if __name__ == "__main__":
    unittest.main()
