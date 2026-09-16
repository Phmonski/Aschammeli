"""Precipitation colors are derived from weather, not from wind alone."""

from copy import deepcopy
import unittest
import numpy as np

from weather.display import precipitation_type
from weather.phenomena import diagnose, RULES


class PrecipitationDisplayTests(unittest.TestCase):
    def test_phases_and_hazards_have_distinct_colors_and_dry_wind_stays_dry(self):
        temperature = np.array([15.0, 15.0, 1.0, -2.0, 22.0, 22.0, -5.0])
        rain = np.array([0.0, 0.2, 0.2, 0.2, 2.0, 8.0, 2.0])
        hazards = diagnose(
            temperature,
            95.0,
            [100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 80.0],
            rain,
            [0.0, 0.0, 0.0, 0.0, 0.03, 0.1, 0.0],
        )
        fields = dict(hazards, temperature=temperature, precipitation=rain)
        np.testing.assert_array_equal(precipitation_type(fields), np.arange(7))

    def test_snow_colors_respect_archived_phase_thresholds(self):
        rules = deepcopy(RULES)
        rules["snow_temperature_c"] = {
            "all_snow_at_or_below": -2.0,
            "no_snow_at_or_above": 0.0,
        }
        fields = dict(temperature=np.array([-2.0, -1.0, 0.0]), precipitation=np.ones(3))
        np.testing.assert_array_equal(precipitation_type(fields, rules), [3, 2, 1])


if __name__ == "__main__":
    unittest.main()
