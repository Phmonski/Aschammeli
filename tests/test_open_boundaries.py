"""Incoming/outgoing pressure waves must not create nest-edge energy growth."""

import unittest

import numpy as np

from weather.config import RunConfig
from weather.model import Domain, GridSpec, InitialWeather


def dry_domain():
    # Retain the original damping for the historical 12-hour energy threshold;
    # prescribed circulation would inject energy into this isolated pulse test.
    config = RunConfig(
        solar_land_heating=0,
        solar_water_heating=0,
        prevailing_wind_kmh=0,
        wind_drag_scale=1,
        thermal_pressure_strength=0.005,
    )
    terrain = {
        key: np.full((6, 16), value)
        for key, value in dict(
            surface_water=1.0,
            elevation=0.0,
            evaporation_factor=0.0,
            base_humidity=0.0,
            base_temperature=12.0,
            valid_mask=1.0,
        ).items()
    }
    domain = Domain(
        GridSpec("open", 0, 0, 16, 6, 1.0),
        terrain,
        config,
        InitialWeather(config),
        128.0,
        True,
    )
    for key, value in dict(
        pressure=0.0, u=0.0, v=0.0, temperature=12.0, humidity=0.0
    ).items():
        domain.fields[key].setValue(value)
    return domain


class OpenBoundaryTests(unittest.TestCase):
    def test_pressure_and_normal_wind_take_only_incoming_parent_characteristic(self):
        domain = dry_domain()
        domain.fields["pressure"].setValue(2.0)
        domain.fields["u"].setValue(0.3)
        domain.fields["v"].setValue(-0.2)
        parent = {
            key: np.full(domain.mesh.numberOfFaces, value)
            for key, value in dict(
                pressure=-1.0, u=-0.1, v=0.4, temperature=15.0, humidity=0.002
            ).items()
        }
        domain.set_boundary(parent)
        normals = np.asarray(domain.mesh.faceNormals)
        boundary = np.asarray(domain.mesh.exteriorFaces)
        p = domain.applied_boundary["pressure"].value
        un = (
            domain.applied_boundary["u"].value * normals[0]
            + domain.applied_boundary["v"].value * normals[1]
        )
        z = np.sqrt(domain.wave_coupling / domain.accel)
        np.testing.assert_allclose(
            (p + z * un)[boundary],
            (2 + z * (0.3 * normals[0] - 0.2 * normals[1]))[boundary],
        )
        np.testing.assert_allclose(
            (p - z * un)[boundary],
            (-1 - z * (-0.1 * normals[0] + 0.4 * normals[1]))[boundary],
        )
        # Verify the values are actually used by FiPy, not only stored in a BC dict.
        np.testing.assert_allclose(
            domain.fields["pressure"].arithmeticFaceValue.value[boundary], p[boundary]
        )

    def test_outflow_releases_tracers_and_tangential_wind_after_flow_reversal(self):
        domain = dry_domain()
        domain.fields["temperature"].setValue(12.0)
        domain.fields["humidity"].setValue(0.001)
        right = np.asarray(domain.mesh.facesRight)
        for velocity in (1.0, -1.0, 1.0):
            domain.fields["u"].setValue(velocity)
            domain.fields["v"].setValue(0.2)
            domain.set_boundary(
                {
                    key: np.full(domain.mesh.numberOfFaces, value)
                    for key, value in dict(
                        pressure=0.0, u=velocity, v=0.7, temperature=25.0, humidity=0.02
                    ).items()
                }
            )
            for key, expected in (
                ("temperature", 12.0 if velocity > 0 else 25.0),
                ("humidity", 0.001 if velocity > 0 else 0.02),
                ("v", 0.2 if velocity > 0 else 0.7),
            ):
                np.testing.assert_allclose(
                    domain.applied_boundary[key].value[right], expected
                )

    def test_outgoing_pulse_decays_instead_of_amplifying_at_open_edges(self):
        domain = dry_domain()
        pulse = 0.01 * np.exp(-(((domain.x - 10.0) / 2) ** 2))
        domain.fields["pressure"].setValue(pulse)
        domain.fields["u"].setValue(
            pulse / np.sqrt(domain.wave_coupling / domain.accel)
        )
        domain.set_boundary(
            {
                key: np.full(
                    domain.mesh.numberOfFaces, 12.0 if key == "temperature" else 0.0
                )
                for key in domain.fields
            }
        )

        def energy():
            return np.sum(
                domain.fields["pressure"].value ** 2 / domain.wave_coupling
                + (domain.fields["u"].value ** 2 + domain.fields["v"].value ** 2)
                / domain.accel
            )

        initial = energy()
        peak = initial
        for _ in range(48):
            domain.step(0.25)
            peak = max(peak, energy())
        # With the former simultaneous p/u/v Dirichlet conditions this grows
        # to ~9 times its initial energy after 12 h, despite physical damping.
        self.assertLessEqual(peak / initial, 1.05)
        self.assertLess(energy() / initial, 0.10)
        self.assertEqual(float(domain.accumulated.max()), 0.0)


if __name__ == "__main__":
    unittest.main()
