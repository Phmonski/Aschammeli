import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage

from geography import GeographyConfig, MidgardGeography
from geography.climate import CLIMATE_CLASSES
from geography.extraction import TERRAIN_CLASSES

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "generated_geography"


class GeographyProductTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = GeographyConfig.from_file(ROOT / "geography_config.json")
        cls.geography = MidgardGeography.from_output(OUTPUT, config=cls.config)
        cls.canonical = cls.geography.data

    def test_fraction_ranges_and_complement(self) -> None:
        valid = self.canonical["valid_mask"]
        water = self.canonical["surface_water"][valid]
        land = self.canonical["land_fraction"][valid]
        self.assertTrue(np.all((water >= 0) & (water <= 1)))
        self.assertTrue(np.all((land >= 0) & (land <= 1)))
        np.testing.assert_allclose(water + land, 1.0, atol=2e-6)

    def test_elevation_is_finite_and_water_is_zero(self) -> None:
        valid = self.canonical["valid_mask"]
        elevation = self.canonical["elevation"]
        self.assertTrue(np.isfinite(elevation[valid]).all())
        water = valid & (self.canonical["surface_water"] >= 0.5)
        self.assertTrue(np.all(elevation[water] == 0.0))

    def test_climate_ids_and_names_are_valid(self) -> None:
        valid = self.canonical["valid_mask"]
        ids = set(np.unique(self.canonical["climate_zone_id"][valid]).tolist())
        self.assertTrue(ids <= set(CLIMATE_CLASSES))
        expected_names = {CLIMATE_CLASSES[value] for value in ids}
        actual_names = set(
            np.unique(self.canonical["climate_zone_name"][valid]).tolist()
        )
        self.assertEqual(actual_names, expected_names)

    def test_no_nan_inside_valid_region(self) -> None:
        valid = self.canonical["valid_mask"]
        fields = (
            "surface_water",
            "land_fraction",
            "elevation",
            "elevation_confidence",
            "terrain_confidence",
            "detailed_map_confidence",
            "distance_to_coast",
            "climate_confidence",
            "base_temperature",
            "base_humidity",
            "evaporation_factor",
        )
        for field in fields:
            with self.subTest(field=field):
                self.assertTrue(np.isfinite(self.canonical[field][valid]).all())

    def test_alba_explicit_ranges_and_central_biomes(self) -> None:
        with np.load(
            OUTPUT / "level2" / "alba_chryseia" / "geography.npz",
            allow_pickle=False,
        ) as grid:
            self.assertTrue({1, 2, 3} <= set(np.unique(grid["mountain_range_id"])))
            names = set(np.unique(grid["mountain_range_name"]).tolist())
            self.assertTrue({"Penganion", "Atross-Massiv", "Offa-Massiv"} <= names)
            terrain = set(np.unique(grid["terrain_class"]).tolist())
            self.assertIn(7, terrain)  # forest
            self.assertIn(11, terrain)  # swamp

    def test_detailed_evidence_propagates_to_coarser_levels(self) -> None:
        for level in ("level1", "level0"):
            with (
                self.subTest(level=level),
                np.load(OUTPUT / level / "geography.npz", allow_pickle=False) as grid,
            ):
                self.assertGreater(float(grid["detailed_map_confidence"].max()), 0.0)
                self.assertGreater(int((grid["detailed_map_id"] > 0).sum()), 0)
                self.assertIn(11, set(np.unique(grid["terrain_class"]).tolist()))

    def test_new_terrain_class_is_registered(self) -> None:
        self.assertEqual(TERRAIN_CLASSES[11], "swamp")

    def test_kanthaipan_has_high_connected_mountain_chains(self) -> None:
        with np.load(
            OUTPUT / "level2" / "kanthaipan" / "geography.npz", allow_pickle=False
        ) as grid:
            expected = {
                "KanThaiPan western chain (Ho-Schan–Kirin)",
                "KanThaiPan eastern chain (Yet-Kuo–Pan-Ku-Tan)",
            }
            names = set(np.unique(grid["mountain_range_name"]).tolist())
            self.assertTrue(expected <= names)
            kanthaipan = grid["detailed_map_name"] == "kanthaipan"
            self.assertGreater(float(grid["elevation"][kanthaipan].max()), 0.95)
            # Natural summit clusters can be separated by saddles. Check that
            # the mountain BELTS stay connected, rather than requiring every
            # summit to merge into the old smooth plateau.
            high = kanthaipan & (grid["elevation"] >= 0.48)
            labels, count = ndimage.label(high)
            component_sizes = np.bincount(labels.ravel())[1:]
            self.assertLessEqual(count, 8)
            self.assertGreater(np.sort(component_sizes)[-2:].sum() / high.sum(), 0.90)

    def test_arbitrary_point_sampling_and_disk_mask(self) -> None:
        values = self.geography.sample(
            "elevation", np.array([0.0, 200.0]), np.array([0.0, 0.0])
        )
        self.assertTrue(np.isfinite(values[0]))
        self.assertTrue(np.isnan(values[1]))
        self.assertTrue(np.isnan(self.geography.sample("elevation", 200.0, 0.0)))

    def test_level1_location_inside_level0(self) -> None:
        grid = self.geography.generate_continental_grid()
        self.assertEqual(
            grid.shape, (self.config.continent_ny, self.config.continent_nx)
        )
        self.assertAlmostEqual(grid["x"][0], self.config.continent_x0 + 0.5)
        self.assertAlmostEqual(grid["x"][-1], self.config.continent_x0 + 89.5)
        self.assertAlmostEqual(grid["y"][0], self.config.continent_y0 + 0.5)
        self.assertTrue(np.all(grid["x"] ** 2 < self.config.world_radius**2))

    def test_level2_uses_requested_world_location(self) -> None:
        grid = self.geography.generate_local_grid(12.0, -7.0, 2.0, 1.0, dx=0.25)
        self.assertEqual(grid.shape, (4, 8))
        self.assertAlmostEqual(float(grid["x"].mean()), 12.0)
        self.assertAlmostEqual(float(grid["y"].mean()), -7.0)

    def test_all_named_level2_products_exist_inside_level1(self) -> None:
        continent = self.config.continent_bounds
        expected = {region.name for region in self.config.local_regions}
        self.assertEqual(
            expected,
            {
                "alba_chryseia",
                "eschar",
                "moravod_waeland",
                "tegarische_steppe_aran",
                "kanthaipan",
                "nahuatlan",
            },
        )
        for name in expected:
            with self.subTest(region=name):
                filename = OUTPUT / "level2" / name / "geography.npz"
                self.assertTrue(filename.exists())
                with np.load(filename, allow_pickle=False) as grid:
                    self.assertAlmostEqual(float(np.diff(grid["x"]).mean()), 0.25)
                    self.assertAlmostEqual(float(np.diff(grid["y"]).mean()), 0.25)
                    self.assertGreaterEqual(float(grid["x"].min()), continent.x0)
                    self.assertLessEqual(
                        float(grid["x"].max()), continent.x0 + continent.width
                    )
                    self.assertGreaterEqual(float(grid["y"].min()), continent.y0)
                    self.assertLessEqual(
                        float(grid["y"].max()), continent.y0 + continent.height
                    )

    def test_continental_grid_has_ocean_margin(self) -> None:
        with np.load(OUTPUT / "level1" / "geography.npz", allow_pickle=False) as grid:
            self.assertTrue(np.all(grid["surface_water"][0, :] == 1.0))
            self.assertTrue(np.all(grid["surface_water"][-1, :] == 1.0))
            self.assertTrue(np.all(grid["surface_water"][:, 0] == 1.0))
            self.assertTrue(np.all(grid["surface_water"][:, -1] == 1.0))

    def test_global_disk_is_mostly_ocean(self) -> None:
        grid = self.geography.generate_global_grid()
        valid = grid["valid_mask"]
        self.assertGreater(float(grid["surface_water"][valid].mean()), 0.90)

    def test_nested_coastline_consistency_away_from_partial_cells(self) -> None:
        grid = self.geography.generate_continental_grid()
        xx, yy = np.meshgrid(grid["x"], grid["y"])
        canonical_distance = self.geography.sample("distance_to_coast", xx, yy)
        canonical_water = self.geography.sample("surface_water", xx, yy)
        stable = np.abs(canonical_distance) > 2.0
        self.assertGreater(int(stable.sum()), 100)
        np.testing.assert_array_equal(
            grid["surface_water"][stable] >= 0.5,
            canonical_water[stable] >= 0.5,
        )
        self.assertLess(
            float(
                np.abs(grid["surface_water"][stable] - canonical_water[stable]).mean()
            ),
            0.01,
        )

    def test_global_corner_centers_are_invalid(self) -> None:
        grid = self.geography.generate_global_grid()
        self.assertFalse(bool(grid["valid_mask"][0, 0]))
        self.assertFalse(bool(grid["valid_mask"][-1, -1]))
        self.assertTrue(
            bool(grid["valid_mask"][grid.shape[0] // 2, grid.shape[1] // 2])
        )


if __name__ == "__main__":
    unittest.main()
