"""A fictional sun orbit through the sky, projected onto the Midgard plane.

x is east, y is north; z is height above the disk. The sun passes below the
plane at night. This is a configurable illumination rule, not orbital mechanics.
"""

from dataclasses import dataclass
import numpy as np

SEASON_PHASE = {
    "spring": 0.0,
    "summer": np.pi / 2,
    "autumn": np.pi,
    "winter": 3 * np.pi / 2,
}


@dataclass(frozen=True)
class SunPosition:
    x: float
    y: float
    z: float


class SolarForcing:
    def __init__(self, config):
        self.config = config

    def seasonal_phase(self, hour):
        return SEASON_PHASE[self.config.season] + 2 * np.pi * hour / (
            24 * self.config.sun_year_days
        )

    def position(self, hour, *, seasonal_phase=None):
        phase = self.seasonal_phase(hour) if seasonal_phase is None else seasonal_phase
        angle = 2 * np.pi * ((hour + self.config.start_hour) / 24 - 0.25)
        radius = self.config.sun_orbit_radius
        tilt = np.deg2rad(self.config.sun_tilt_degrees) * np.sin(phase)
        # Rotate the circle's vertical axis toward south and raise its centre
        # in summer (reverse in winter). Tilt alone cannot change day length.
        return SunPosition(
            float(radius * np.cos(angle)),
            float(
                self.config.sun_mean_y
                + self.config.sun_seasonal_shift * np.sin(phase)
                - radius * np.sin(tilt) * np.sin(angle)
            ),
            float(radius * (np.sin(tilt) + np.cos(tilt) * np.sin(angle))),
        )

    def illumination(self, x, y, hour, *, seasonal_phase=None):
        """Clear-sky sunlight fraction, 0..1, with a finite circular footprint.

        The footprint has a flat centre and a smooth twilight edge. A cosine
        height factor makes sunrise/sunset gentle. Below-plane light is exactly
        zero, including floating-point values at the horizon.
        """
        x, y = np.broadcast_arrays(
            np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        )
        sun = self.position(hour, seasonal_phase=seasonal_phase)
        phase = self.seasonal_phase(hour) if seasonal_phase is None else seasonal_phase
        tilt = np.deg2rad(self.config.sun_tilt_degrees) * np.sin(phase)
        # Common normalization for mirrored summer/winter tilts: summer noon
        # reaches one, while winter's lower arc supplies weaker sunlight.
        altitude = sun.z / (
            self.config.sun_orbit_radius * (np.cos(tilt) + abs(np.sin(tilt)))
        )
        if altitude <= 1e-12:
            return np.zeros_like(x)
        distance = np.hypot(x - sun.x, y - sun.y)
        edge = self.config.sun_patch_radius * self.config.sun_edge_fraction
        fraction = np.clip((self.config.sun_patch_radius - distance) / edge, 0, 1)
        footprint = fraction * fraction * (3 - 2 * fraction)
        return footprint * altitude

    def daily_mean(self, x, y, hour):
        """Daily mean at fixed seasonal position, using half-hour quadrature."""
        phase = self.seasonal_phase(hour)
        result = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)))
        for clock in np.arange(0.25, 24, 0.5):
            result += self.illumination(
                x, y, clock - self.config.start_hour, seasonal_phase=phase
            )
        return result / 48
