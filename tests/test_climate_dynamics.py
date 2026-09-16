"""Geographic climate, ongoing forcing and rechargeable convection contracts."""

from dataclasses import replace
import unittest
import numpy as np

from weather.config import RunConfig
from weather.climate import RegionalClimate
from weather.forcing import SynopticForcing
from weather.convection import convective_adjustment


class ClimateTests(unittest.TestCase):
    def test_isolated_domain_retains_solar_seasonal_initialization(self):
        from weather.model import Domain, GridSpec, InitialWeather

        config = RunConfig(season="summer")
        terrain = {
            key: np.full((2, 2), value)
            for key, value in dict(
                surface_water=0.0,
                elevation=0.0,
                evaporation_factor=0.0,
                base_humidity=0.6,
                base_temperature=12.0,
                valid_mask=1.0,
            ).items()
        }
        initial = InitialWeather(config)
        domain = Domain(
            GridSpec("isolated", 0, 0, 2, 2, 1.0), terrain, config, initial, 128.0
        )
        seasonal = (
            domain.thermal_hours
            * domain.heating_strength
            * (domain.sun.daily_mean(domain.x, domain.y, 0) - domain.annual_sunlight)
        )
        self.assertGreater(float(np.max(np.abs(seasonal))), 1.0)
        expected = (
            12.0
            + seasonal
            - 0.22 * initial.pressure(domain.x, domain.y)
            + 1.5 * np.sin(domain.x / 12 + initial.phase)
        )
        np.testing.assert_allclose(domain.fields["temperature"].value, expected)

    def test_each_requested_lowland_profile_matches_its_seasonal_targets(self):
        for season in ("winter", "summer"):
            climate = RegionalClimate(RunConfig(season=season), (0, 100, 0, 100))
            for p in climate.profiles:
                x, y = 100 * p["centre"][0], 100 * (1 - p["centre"][1])
                t, rh, soil = climate.sample(x, y, 0.0, 0.0).at(0)
                with self.subTest(season=season, profile=p["name"]):
                    self.assertAlmostEqual(float(t), p[season + "_c"], delta=0.08)
                    self.assertAlmostEqual(float(rh), p[season + "_rh"], delta=0.005)
                    self.assertAlmostEqual(
                        float(soil), p[season + "_soil"], delta=0.005
                    )

    def test_altitude_applied_once_and_ocean_seasonal_range_is_smaller(self):
        c = RegionalClimate(RunConfig(season="winter"), (0, 100, 0, 100))
        low = c.sample(41.6, 59.0, 0.0, 0.0)
        high = c.sample(41.6, 59.0, 0.0, 1000.0)
        ocean = c.sample(41.6, 59.0, 1.0, 0.0)
        summer = 24 * c.config.sun_year_days / 2
        np.testing.assert_allclose(low.at(0)[0] - high.at(0)[0], 6)
        self.assertLess(
            float(ocean.at(summer)[0] - ocean.at(0)[0]),
            float(low.at(summer)[0] - low.at(0)[0]),
        )

    def test_profile_does_not_depend_on_selected_nest_and_calendar_is_continuous(self):
        a = RegionalClimate(RunConfig(region="alba_chryseia"), (0, 100, 0, 100))
        b = RegionalClimate(RunConfig(region="kanthaipan"), (0, 100, 0, 100))
        x = np.linspace(0, 100, 41)
        y = np.full(41, 60.0)
        for aa, bb in zip(
            a.sample(x, y, 0.0, 0.0).at(72), b.sample(x, y, 0.0, 0.0).at(72)
        ):
            np.testing.assert_array_equal(aa, bb)
        c = a.sample(x, y, 0.0, 0.0)
        np.testing.assert_allclose(c.at(0)[0], c.at(24 * 365)[0], atol=1e-12)
        self.assertLess(np.max(np.abs(c.at(24 * 365 - 0.001)[0] - c.at(0)[0])), 0.001)

    def test_portal_is_permanent_localized_and_never_warms_colder_air(self):
        for season in ("summer", "winter"):
            c = RegionalClimate(RunConfig(season=season), (0, 100, 0, 100))
            core = c.sample(67.2, 97.5, 0.0, 0.0)
            far = c.sample(20.0, 20.0, 0.0, 0.0)
            self.assertGreater(float(core.portal_rate(-10.0)), 0.07)
            self.assertEqual(float(core.portal_rate(-50.0)), 0.0)
            self.assertEqual(float(far.portal_rate(20.0)), 0.0)
            rate = core.portal_rate(-10.0)
            after = (-10 + rate * 6 * c.config.portal_temperature_c) / (1 + rate * 6)
            self.assertGreater(float(after), c.config.portal_temperature_c)
            self.assertLess(float(after), -10.0)


class ContinuingForcingTests(unittest.TestCase):
    def test_future_forcing_is_independent_of_d20_and_requested_duration(self):
        config = RunConfig(d20=20, hours=24)
        a = SynopticForcing(config, 128)
        b = SynopticForcing(replace(config, d20=1, hours=240), 128)
        basis = a.basis(np.array([-10.0, 0.0, 10.0]), np.array([10.0, 20.0, 30.0]))
        for hour in (0.0, 12.0, 36.5, 120.0):
            np.testing.assert_array_equal(
                a.tendency(basis, hour), b.tendency(basis, hour)
            )
        np.testing.assert_array_equal(a.tendency(basis, 0), 0.0)
        self.assertGreater(float(np.std(a.tendency(basis, 120))), 0.01)

    def test_seed_disable_and_knot_continuity(self):
        a = SynopticForcing(RunConfig(), 128)
        b = SynopticForcing(RunConfig(weather_seed=10), 128)
        off = SynopticForcing(RunConfig(synoptic_strength=0), 128)
        x = np.arange(6.0)
        y = x + 20
        self.assertFalse(
            np.allclose(a.tendency(a.basis(x, y), 72), b.tendency(b.basis(x, y), 72))
        )
        np.testing.assert_array_equal(off.tendency(off.basis(x, y), 72), 0.0)
        np.testing.assert_allclose(
            a.tendency(a.basis(x, y), 24 - 1e-5),
            a.tendency(a.basis(x, y), 24 + 1e-5),
            atol=1e-6,
        )


class ConvectiveEnergyTests(unittest.TestCase):
    def test_new_thunder_diagnosis_requires_actual_convective_rain(self):
        from weather.phenomena import diagnose, RULES

        a = diagnose(25.0, 95.0, 80.0, 10.0, 0.1, convective_precipitation=0.0)
        b = diagnose(25.0, 95.0, 80.0, 10.0, 0.1, convective_precipitation=1.0)
        self.assertEqual(int(a["thunderstorm_risk"]), 0)
        self.assertGreater(int(b["thunderstorm_risk"]), 0)
        # An older run's stored rules retain their original interpretation.
        legacy = {
            k: v
            for k, v in RULES.items()
            if k != "thunder_convective_precipitation_mm_h"
        }
        self.assertGreater(
            int(
                diagnose(
                    25.0,
                    95.0,
                    80.0,
                    10.0,
                    0.1,
                    rules=legacy,
                    convective_precipitation=0.0,
                )["thunderstorm_risk"]
            ),
            0,
        )

    def test_clear_warm_start_recharges_and_can_release_without_initial_energy(self):
        energy = np.zeros(1)
        lift = []
        for step in range(96 * 4):
            hour = step * 0.25
            heat = (
                max(np.sin(np.pi * ((hour % 24) - 6) / 12), 0.0) * 2
                if 6 < hour % 24 < 18
                else 0.0
            )
            energy, updraft, _ = convective_adjustment(
                energy, 25.0, 0.85, heat, 0.0, 0.25, 1.0
            )
            lift.append(float(updraft[0]))
            self.assertGreaterEqual(float(energy[0]), 0.0)
        self.assertEqual(lift[0], 0.0)
        self.assertGreater(max(lift[96:]), 100.0)

    def test_dry_or_cold_air_and_disabled_convection_do_not_release(self):
        for temperature, rh, heat, strength in (
            (25.0, 0.3, 2.0, 1.0),
            (25.0, 0.9, 2.0, 0.0),
        ):
            energy, lift, _ = convective_adjustment(
                np.array([2000.0]), temperature, rh, heat, 100.0, 1.0, strength
            )
            np.testing.assert_array_equal(lift, 0.0)
        energy, lift, charge = convective_adjustment(
            np.array([0.0]), -10.0, 0.95, 2.0, 100.0, 1.0, 1.0
        )
        np.testing.assert_array_equal(charge, 0.0)
        np.testing.assert_array_equal(lift, 0.0)

    def test_release_cannot_spend_more_energy_than_is_stored(self):
        initial = np.array([500.0, 1500.0, 3000.0])
        dt = 0.25
        remaining, lift, charge = convective_adjustment(
            initial, 25.0, 0.95, 2.0, 100.0, dt, 10.0
        )
        stored = (initial + dt * charge) / (1 + dt / 96)
        np.testing.assert_allclose(remaining + lift * dt / 0.8, stored)
        self.assertTrue(np.all(remaining >= 0))


if __name__ == "__main__":
    unittest.main()
