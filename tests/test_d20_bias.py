"""D20 modifiers remain small and agree with the actual wave equations."""

import unittest

import numpy as np

from weather.config import RunConfig
from weather.model import Domain, GridSpec, InitialWeather


class D20BiasTests(unittest.TestCase):
    def test_bias_is_small_symmetric_and_monotonic(self):
        wet = [
            RunConfig(d20=roll).d20_multipliers["evaporation"] for roll in range(1, 21)
        ]
        pressure = [
            RunConfig(d20=roll).d20_multipliers["pressure_acceleration"]
            for roll in range(1, 21)
        ]
        np.testing.assert_allclose(
            [wet[0], wet[-1], pressure[0], pressure[-1]], [1.05, 0.95, 1.025, 0.975]
        )
        self.assertTrue(np.all(np.diff(wet) < 0))
        self.assertTrue(np.all(np.diff(pressure) < 0))
        for roll in range(1, 21):
            self.assertEqual(
                RunConfig(d20=roll, d20_influence=0).d20_multipliers,
                {"evaporation": 1.0, "pressure_acceleration": 1.0},
            )

    def test_legacy_archive_does_not_silently_gain_a_bias(self):
        old = RunConfig().to_dict()
        del old["d20_influence"]
        self.assertEqual(RunConfig.from_dict(old).d20_influence, 0.0)
        self.assertEqual(RunConfig.from_dict(RunConfig().to_dict()), RunConfig())

    def test_bias_changes_evaporation_and_updates_wave_speed(self):
        terrain = {
            key: np.full((4, 4), value)
            for key, value in dict(
                surface_water=1.0,
                elevation=0.0,
                evaporation_factor=1.0,
                base_humidity=0.3,
                base_temperature=15.0,
                valid_mask=1.0,
            ).items()
        }
        humidity = []
        for roll in (1, 20):
            config = RunConfig(d20=roll, solar_land_heating=0, solar_water_heating=0)
            initial = InitialWeather(config)
            d = Domain(
                GridSpec("uniform", 0, 0, 4, 4, 1.0), terrain, config, initial, 128.0
            )
            for key, value in dict(
                pressure=0.0, u=0.0, v=0.0, temperature=15.0, humidity=0.002
            ).items():
                d.fields[key].setValue(value)
            expected = (
                0.108
                * (100 / config.km_per_unit) ** 2
                * config.d20_multipliers["pressure_acceleration"]
            )
            self.assertAlmostEqual(d.accel, expected)
            self.assertAlmostEqual(d.wave_speed**2, d.accel * d.wave_coupling)
            d.step(0.1)
            humidity.append(d.fields["humidity"].value.copy())
        self.assertTrue(np.all(humidity[0] > humidity[1]))

    def test_invalid_or_excessive_bias_is_rejected(self):
        for value in (-0.01, 0.16, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                RunConfig(d20_influence=value)


if __name__ == "__main__":
    unittest.main()
