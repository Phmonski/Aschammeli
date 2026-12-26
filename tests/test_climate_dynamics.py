"""Regional climate profiles and seasonal forcing."""

import unittest
import numpy as np

from weather.config import RunConfig
from weather.climate import RegionalClimate


class ClimateTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
