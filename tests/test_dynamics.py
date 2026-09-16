"""Transport, incoming characteristics and the reduced moist-column budgets."""

from dataclasses import replace
import unittest
import numpy as np

from weather.config import RunConfig
from weather.model import Domain, InitialWeather, prevailing_flow
from weather.moisture import moist_adjustment, saturation, LATENT_K, LAPSE_K_PER_M
from test_open_boundaries import dry_domain


class DynamicsTests(unittest.TestCase):
    def test_pressure_and_momentum_pulses_travel_with_uniform_flow(self):
        original = dry_domain()
        config = replace(original.config, wind_drag_scale=0)
        for field in ("pressure", "v"):
            d = Domain(
                original.spec, original.terrain, config, InitialWeather(config), 128
            )
            for key, value in dict(
                pressure=0.0, u=0.4, v=0.0, temperature=12.0, humidity=0.0
            ).items():
                d.fields[key].setValue(value)
            pulse = 0.01 * np.exp(-(((d.x - 6) / 1.3) ** 2))
            d.fields[field].setValue(pulse)
            # Hold the carrier uniform to isolate each transport operator from
            # acoustic propagation and Coriolis turning. Test displacement.
            d.velocity.setValue(((0.4,), (0.0,)))
            d.divergence.setValue(0.0)
            centroid0 = np.sum(d.x * pulse) / pulse.sum()
            for _ in range(8):
                d.fields[field].updateOld()
                d.equations[field].solve(d.fields[field], dt=0.25, solver=d.solver)
            values = d.fields[field].value
            shift = np.sum(d.x * values) / values.sum() - centroid0
            self.assertAlmostEqual(shift, 0.8, delta=0.03)

    def test_supercritical_edges_use_only_upstream_acoustic_data(self):
        d = dry_domain()
        right = np.asarray(d.mesh.facesRight)
        for direction in (-1.0, 1.0):
            speed = direction * 3 * d.wave_speed
            for name, value in dict(pressure=2.0, u=speed, v=0.2).items():
                d.fields[name].setValue(value)
            d.set_boundary(
                {
                    key: np.full(d.mesh.numberOfFaces, value)
                    for key, value in dict(
                        pressure=-1.0, u=speed, v=0.7, temperature=15.0, humidity=0.002
                    ).items()
                }
            )
            np.testing.assert_allclose(
                d.applied_boundary["pressure"].value[right],
                2.0 if direction > 0 else -1.0,
            )
            np.testing.assert_allclose(d.applied_boundary["u"].value[right], speed)

    def test_background_has_return_flow_and_no_continuous_divergence(self):
        x, y = np.meshgrid(np.linspace(-100, 100, 31), np.linspace(-100, 100, 31))
        eps = 0.001
        dudx = (
            prevailing_flow(x + eps, y, 128, 0.2)[0]
            - prevailing_flow(x - eps, y, 128, 0.2)[0]
        ) / (2 * eps)
        dvdy = (
            prevailing_flow(x, y + eps, 128, 0.2)[1]
            - prevailing_flow(x, y - eps, 128, 0.2)[1]
        ) / (2 * eps)
        np.testing.assert_allclose((dudx + dvdy)[x * x + y * y < 127**2], 0, atol=1e-10)
        theta = np.linspace(0, 2 * np.pi, 40)
        np.testing.assert_allclose(
            prevailing_flow(128 * np.cos(theta), 128 * np.sin(theta), 128, 0.2),
            0,
            atol=1e-14,
        )
        self.assertGreater(prevailing_flow(0.0, 0.0, 128, 0.2)[0], 0.0)
        self.assertLess(prevailing_flow(0.0, 100.0, 128, 0.2)[0], 0.0)

    def test_tuning_rejects_invalid_settings(self):
        for settings in (
            {"prevailing_wind_kmh": -1},
            {"wind_drag_scale": float("nan")},
            {"moisture_column_kg_m2": 0},
        ):
            with self.assertRaises(ValueError):
                RunConfig(**settings)


class MoistureTests(unittest.TestCase):
    def adjust(self, rh, ascent, evaporation=0.0, active=True, dt=1.0):
        t = np.array([15.0])
        q = rh * saturation(t)
        return (
            t,
            q,
            moist_adjustment(
                t,
                q,
                np.array([ascent]),
                np.array([evaporation]),
                dt,
                np.array([active]),
            ),
        )

    def test_lifting_wet_air_produces_rain_and_preserves_water_and_latent_budget(self):
        t, q, (end_t, end_q, rain) = self.adjust(0.95, 300.0)
        self.assertGreater(float(3000 * rain[0]), 0.5)
        np.testing.assert_allclose(end_q + rain, q, atol=1e-15)
        np.testing.assert_allclose(
            end_t + LATENT_K * end_q, t + LATENT_K * q - LAPSE_K_PER_M * 300, atol=1e-12
        )
        self.assertGreaterEqual(float(end_q[0]), 0.0)

    def test_no_rain_without_saturation_even_with_lift(self):
        for rh, ascent in ((0.3, 300.0), (0.95, 0.0), (0.95, -300.0)):
            _, _, (_, _, rain) = self.adjust(rh, ascent)
            np.testing.assert_array_equal(rain, 0.0)

    def test_evaporation_adds_vapour_and_cools_without_spurious_rain(self):
        t, q, (end_t, end_q, rain) = self.adjust(0.3, 0.0, evaporation=1.0)
        self.assertGreater(float(end_q[0]), float(q[0]))
        self.assertLess(float(end_t[0]), float(t[0]))
        np.testing.assert_allclose(
            end_t + LATENT_K * end_q, t + LATENT_K * q, atol=1e-12
        )
        np.testing.assert_array_equal(rain, 0.0)

    def test_supersaturation_adjustment_does_not_overshoot_after_latent_heating(self):
        _, q, (end_t, end_q, rain) = self.adjust(1.2, 0.0, dt=30.0)
        np.testing.assert_allclose(end_q, saturation(end_t), rtol=1e-7)
        np.testing.assert_allclose(end_q + rain, q)

    def test_masked_cells_have_no_moisture_physics(self):
        t, q, (end_t, end_q, rain) = self.adjust(
            1.2, 300.0, evaporation=1.0, active=False
        )
        np.testing.assert_array_equal(end_t, t)
        np.testing.assert_array_equal(end_q, q)
        np.testing.assert_array_equal(rain, 0.0)


if __name__ == "__main__":
    unittest.main()
