import unittest
from pathlib import Path

from geography.config import GeographyConfig, read_numeric_constants

ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def test_latest_solver_constants_are_reused(self) -> None:
        solver = read_numeric_constants(ROOT / "midgard_nested_coriolis.py")
        config = GeographyConfig.from_file(ROOT / "geography_config.json")
        self.assertEqual(config.world_radius, solver["WORLD_RADIUS"])
        self.assertEqual(config.global_dx, solver["GLOBAL_CELL_SIZE"])
        self.assertEqual(config.continent_x0, solver["CONTINENT_X0"])
        self.assertEqual(config.continent_y0, solver["CONTINENT_Y0"])
        self.assertEqual(config.continent_nx, solver["CONTINENT_NX"])
        self.assertEqual(config.continent_ny, solver["CONTINENT_NY"])


if __name__ == "__main__":
    unittest.main()
