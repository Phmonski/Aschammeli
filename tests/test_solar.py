"""Solar geometry, polar darkness and its actual FiPy temperature response."""

from dataclasses import replace
import unittest

import numpy as np

from weather.config import RunConfig
from weather.solar import SolarForcing
from weather.model import Domain, GridSpec, InitialWeather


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

    def test_parent_and_child_integrate_same_light(self):
        sun = SolarForcing(RunConfig())
        x, y = np.array([-44, 0, 44]), np.array([10, 42, -10])
        whole = sun.mean_over_step(x, y, 2, 1)
        nested = (
            sum(sun.mean_over_step(x, y, 2 + i / 16, 1 / 16) for i in range(16)) / 16
        )
        # Different midpoint quadrature resolutions converge to the same source.
        np.testing.assert_allclose(whole, nested, atol=0.001)
        self.assertEqual(float(sun.mean_over_step(0, 0, 14, 1)), 0)

    def test_annual_reference_and_start_clock(self):
        config = RunConfig()
        sun = SolarForcing(config)
        other = SolarForcing(replace(config, start_hour=17, season="winter"))
        x, y = np.array([-40, 0, 40]), np.array([-10, 10, 42])
        reference = sun.annual_mean(x, y)
        self.assertTrue(np.all((reference > 0) & (reference < 1)))
        np.testing.assert_allclose(reference, other.annual_mean(x, y), atol=1e-12)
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

    def test_invalid_tilt_and_cloud_parameters(self):
        for name in ("sun_tilt_degrees", "cloud_shading", "cloud_night_insulation"):
            for value in (
                -1,
                float("nan"),
                float("inf"),
                45 if name == "sun_tilt_degrees" else 1.01,
            ):
                with (
                    self.subTest(name=name, value=value),
                    self.assertRaises(ValueError),
                ):
                    RunConfig(**{name: value})

    def test_archived_settings_do_not_enable_new_forcing(self):
        config = RunConfig.from_dict({"season": "summer", "sun_seasonal_shift": 60.0})
        self.assertEqual(config.sun_tilt_degrees, 0)
        self.assertEqual(config.cloud_shading, 0)
        self.assertEqual(config.cloud_night_insulation, 0)
        self.assertEqual(float(SolarForcing(config).illumination(0, 42, 13)), 0)
        self.assertEqual(RunConfig.from_dict(RunConfig().to_dict()), RunConfig())


class SolarTemperatureTests(unittest.TestCase):
    @staticmethod
    def domain(water, start_hour):
        # A uniform, dry closed domain isolates the temperature source from
        # transport, pressure gradients, evaporation, and condensation.
        config = RunConfig(
            start_hour=start_hour,
            sun_patch_radius=10000,
            sun_seasonal_shift=0,
            sun_tilt_degrees=0,
            prevailing_wind_kmh=0,
        )
        terrain = {
            key: np.full((3, 3), value)
            for key, value in {
                "surface_water": water,
                "elevation": 0.0,
                "evaporation_factor": 0.0,
                "base_humidity": 0.0,
                "base_temperature": 12.0,
                "valid_mask": 1.0,
            }.items()
        }
        domain = Domain(
            GridSpec("test", -1.5, -1.5, 3, 3, 1.0),
            terrain,
            config,
            InitialWeather(config),
            128.0,
        )
        for key in ("pressure", "u", "v", "humidity"):
            domain.fields[key].setValue(0.0)
        domain.fields["temperature"].setValue(12.0)
        return domain

    def test_day_warms_night_cools_and_land_responds_faster(self):
        changes = {}
        for water in (0.0, 1.0):
            for hour in (0.0, 12.0):
                domain = self.domain(water, hour)
                dt = 0.25
                light = domain.sun.mean_over_step(domain.x, domain.y, 0, dt)
                expected = (
                    dt
                    * domain.heating_strength
                    * (light - domain.annual_sunlight)
                    / (1 + dt / domain.thermal_hours)
                )
                domain.step(dt)
                actual = domain.fields["temperature"].value - 12
                np.testing.assert_allclose(actual, expected, atol=1e-10)
                changes[water, hour] = actual.mean()
        self.assertGreater(changes[0.0, 12.0], changes[1.0, 12.0])
        self.assertGreater(changes[1.0, 12.0], 0)
        self.assertLess(changes[0.0, 0.0], changes[1.0, 0.0])
        self.assertLess(changes[1.0, 0.0], 0)

    def test_saved_light_is_instantaneous_and_temperature_has_memory(self):
        domain = self.domain(0.0, 17.75)
        domain.fields["temperature"].setValue(18.0)
        domain.step(0.25)
        snapshot = domain.snapshot()
        np.testing.assert_array_equal(snapshot["sunlight"], 0)
        self.assertTrue(np.all(snapshot["temperature"] > 17))
        self.assertTrue(np.all(snapshot["solar_heating"] < 0))

    def test_clouds_reduce_daytime_heating_and_nighttime_cooling_in_fipy(self):
        from weather.model import saturation

        for hour in (0.0, 12.0):
            clear = self.domain(0.0, hour)
            cloudy = self.domain(0.0, hour)
            # Sub-saturation prevents condensation/latent heating confounding
            # this check of the actual radiation term in the temperature solve.
            cloudy.fields["humidity"].setValue(0.96 * saturation(12.0))
            clear.step(0.01)
            cloudy.step(0.01)
            t_clear = clear.fields["temperature"].value
            t_cloudy = cloudy.fields["temperature"].value
            if hour == 12:
                self.assertTrue(np.all(t_cloudy < t_clear))
                self.assertTrue(np.all(t_cloudy > 12))
            else:
                self.assertTrue(np.all(t_clear < t_cloudy))
                self.assertTrue(np.all(t_cloudy < 12))
            self.assertTrue(np.all(cloudy.accumulated == 0))


class CloudRadiationTests(unittest.TestCase):
    def test_humidity_cloud_proxy_and_bounded_shading(self):
        from weather.radiation import cloud_fraction, radiative_terms

        np.testing.assert_allclose(
            cloud_fraction([0, 0.65, 0.8, 0.95, 1.2]), [0, 0, 0.5, 1, 1]
        )
        config = RunConfig()
        _, _, surface = radiative_terms(
            config, 1.0, 0.0, np.array([0, 0.5, 1]), 0.2, 2.0, 24.0, 12.0, 12.0
        )
        np.testing.assert_allclose(surface, [1, 0.675, 0.35])

    def test_insulation_reduces_cooling_without_creating_night_heat(self):
        from weather.radiation import radiative_terms

        config = RunConfig()
        for temperature in (-50.0, 2.4, 12.0, 50.0):
            rate, anomaly, light = radiative_terms(
                config,
                0.0,
                1.0,
                np.array([0.0, 1.0]),
                0.2,
                2.0,
                24.0,
                12.0,
                temperature,
            )
            tendency = anomaly + rate * (12 - temperature)
            np.testing.assert_array_equal(light, 0.0)
            if temperature > 2.4:  # dark equilibrium = 12 - 24*2*.2
                self.assertLess(tendency[0], tendency[1])
                self.assertLess(tendency[1], 0)
            else:
                np.testing.assert_allclose(tendency[0], tendency[1], atol=1e-14)

    def test_disabled_cloud_feedback_recovers_clear_sky_equation(self):
        from weather.radiation import radiative_terms

        config = RunConfig(cloud_shading=0, cloud_night_insulation=0)
        for light, dark in ((0.0, 1.0), (0.5, 0.0)):
            rate, anomaly, surface = radiative_terms(
                config, light, dark, 1.0, 0.2, 2.0, 24.0, 12.0, 20.0
            )
            self.assertAlmostEqual(rate, 1 / 24)
            self.assertAlmostEqual(anomaly, 2 * (light - 0.2))
            self.assertAlmostEqual(surface, light)

    def test_darkness_quadrature_resolves_sunrise(self):
        sun = SolarForcing(RunConfig(start_hour=5.5, sun_tilt_degrees=0))
        light, dark = sun.mean_conditions(0, 5, 0, 1)
        self.assertGreater(light, 0)
        self.assertLess(light, 0.1)
        self.assertGreater(dark, 0.5)
        self.assertLess(dark, 1)
        reference = np.mean(
            [sun.illumination(0, 5, h) for h in np.arange(0.0005, 1, 0.001)]
        )
        self.assertAlmostEqual(float(light), reference, delta=0.001)


if __name__ == "__main__":
    unittest.main()
