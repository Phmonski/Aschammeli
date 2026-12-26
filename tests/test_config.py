import unittest
from pathlib import Path

from geography.config import GeographyConfig, read_numeric_constants

ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def test_world_atlas_geometry_constants_are_reused(self) -> None:
        geometry = read_numeric_constants(ROOT / "geography/world_geometry.py")
        config = GeographyConfig.from_file(ROOT / "geography_config.json")
        self.assertEqual(config.world_radius, geometry["WORLD_RADIUS"])
        self.assertEqual(config.global_dx, geometry["GLOBAL_CELL_SIZE"])
        self.assertEqual(config.continent_x0, geometry["CONTINENT_X0"])
        self.assertEqual(config.continent_y0, geometry["CONTINENT_Y0"])
        self.assertEqual(config.continent_nx, geometry["CONTINENT_NX"])
        self.assertEqual(config.continent_ny, geometry["CONTINENT_NY"])


if __name__ == "__main__":
    unittest.main()
