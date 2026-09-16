import unittest

import numpy as np

from geography.coordinates import SvgWorldTransform


class CoordinateTransformTests(unittest.TestCase):
    def setUp(self) -> None:
        self.transform = SvgWorldTransform(421.0, 283.0, 421.0, 128.0)

    def test_svg_center_is_world_origin(self) -> None:
        x, y = self.transform.svg_to_world(421.0, 283.0)
        self.assertAlmostEqual(float(x), 0.0)
        self.assertAlmostEqual(float(y), 0.0)

    def test_north_remains_north_after_y_inversion(self) -> None:
        _, northern_y = self.transform.svg_to_world(421.0, 100.0)
        _, southern_y = self.transform.svg_to_world(421.0, 400.0)
        self.assertGreater(float(northern_y), float(southern_y))
        self.assertGreater(float(northern_y), 0.0)

    def test_round_trip(self) -> None:
        original_x = np.array([-128.0, -5.0, 0.0, 73.0, 128.0])
        original_y = np.array([0.0, 10.0, -12.0, 3.5, 0.0])
        svg_x, svg_y = self.transform.world_to_svg(original_x, original_y)
        world_x, world_y = self.transform.svg_to_world(svg_x, svg_y)
        np.testing.assert_allclose(world_x, original_x)
        np.testing.assert_allclose(world_y, original_y)


if __name__ == "__main__":
    unittest.main()
