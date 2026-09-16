"""Unresolved upper-air forcing, separate from wind friction and initial D20.

Spatially smooth, temporally correlated pressure tendencies approximate missing
upper-level disturbances. They do not prescribe pressure, storm tracks, rain,
or event times. The same continuous field is evaluated on every nested grid.
"""

import numpy as np
from scipy.special import j1
from .solar import SEASON_PHASE


class SynopticForcing:
    KNOT_HOURS = 12.0

    def __init__(self, config, radius):
        self.config = config
        rng = np.random.default_rng(config.weather_seed)
        angles = rng.uniform(0, 2 * np.pi, 12)
        wavelengths = rng.uniform(48, 110, 12)  # broad enough for preview L0
        self.k = (
            2
            * np.pi
            / wavelengths[:, None]
            * np.column_stack((np.cos(angles), np.sin(angles)))
        )
        self.phase = rng.uniform(0, 2 * np.pi, 12)
        kr = np.linalg.norm(self.k, axis=1) * radius
        self.disk_mean = 2 * j1(kr) / kr * np.cos(self.phase)
        # Always generate the same full calendar: requested duration must not
        # affect any already forecast hour or the sequence of disturbances.
        count = int(np.ceil(8760 / self.KNOT_HOURS)) + 2
        self.coefficients = np.zeros((count, 12))
        memory = np.exp(-self.KNOT_HOURS / 48.0)
        for i in range(1, count):
            self.coefficients[i] = memory * self.coefficients[i - 1] + np.sqrt(
                1 - memory**2
            ) * rng.normal(size=12)

    def basis(self, x, y):
        return (
            np.cos(
                np.asarray(x)[..., None] * self.k[:, 0]
                + np.asarray(y)[..., None] * self.k[:, 1]
                + self.phase
            )
            - self.disk_mean
        ) / np.sqrt(6.0)

    def tendency(self, basis, hour):
        position = max(hour, 0) / self.KNOT_HOURS
        index = min(int(position), len(self.coefficients) - 2)
        fraction = np.clip(position - index, 0, 1)
        fraction = fraction * fraction * (3 - 2 * fraction)
        coefficients = (1 - fraction) * self.coefficients[
            index
        ] + fraction * self.coefficients[index + 1]
        phase = SEASON_PHASE[self.config.season] + 2 * np.pi * hour / (
            24 * self.config.sun_year_days
        )
        # Cold-season frontal forcing is stronger; warm-season convection has
        # its own energy supply. No amplitude dependence on the starting D20.
        seasonal = 1 - 0.25 * np.sin(phase)
        return self.config.synoptic_strength * seasonal * (basis @ coefficients)
