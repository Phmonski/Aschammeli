import unittest

import numpy as np

from geography import MidgardGeography
from geography.config import GridBounds


class ResamplingTests(unittest.TestCase):
    def test_area_resampling_preserves_half_water_coastal_cell(self) -> None:
        x = np.arange(-3.5, 4.0, 1.0)
        y = np.arange(-3.5, 4.0, 1.0)
        xx, yy = np.meshgrid(x, y)
        valid = xx * xx + yy * yy <= 16.0
        water = (xx >= 0.0).astype(np.float32)
        zeros = np.zeros_like(water)
        ones = np.ones_like(water)
        terrain = np.where(water >= 0.5, 1, 3).astype(np.int16)
        climate = np.full_like(terrain, 5)
        data = {
            "x": x,
            "y": y,
            "valid_mask": valid,
            "source_coverage": valid,
            "surface_water": water,
            "surface_water_confidence": ones,
            "land_fraction": 1.0 - water,
            "elevation": zeros,
            "elevation_confidence": ones,
            "terrain_class": terrain,
            "terrain_class_name": np.where(water >= 0.5, "ocean", "lowland"),
            "distance_to_coast": xx.astype(np.float32),
            "climate_zone_id": climate,
            "climate_zone_name": np.full(water.shape, "temperate_oceanic"),
            "climate_confidence": ones,
            "base_temperature": ones * 10,
            "base_humidity": ones * 0.5,
            "evaporation_factor": ones * 0.5,
        }
        geography = MidgardGeography(data, world_radius=4.0)
        coarse = geography.generate_grid(GridBounds(-2, -1, 4, 2), dx=2.0)
        np.testing.assert_allclose(coarse["surface_water"][:, 0], 0.0)
        np.testing.assert_allclose(coarse["surface_water"][:, 1], 1.0)
        np.testing.assert_allclose(
            coarse["land_fraction"] + coarse["surface_water"], 1.0
        )


if __name__ == "__main__":
    unittest.main()
