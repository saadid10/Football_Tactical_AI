import unittest

import numpy as np

from src.spatial import bounded_voronoi


class VoronoiTests(unittest.TestCase):
    def test_symmetric_split_and_duplicates_partition_pitch(self):
        cells = bounded_voronoi([[30, 40], [90, 40]])
        np.testing.assert_allclose([cell["area"] for cell in cells], [4800, 4800])
        duplicates = bounded_voronoi([[30, 40], [30, 40], [90, 40]])
        np.testing.assert_allclose([cell["area"] for cell in duplicates], [4800, 0, 4800])

    def test_random_cells_stay_in_bounds_and_belong_to_their_sites(self):
        points = np.random.default_rng(42).uniform([0, 0], [120, 80], size=(22, 2))
        cells = bounded_voronoi(points)
        self.assertAlmostEqual(sum(cell["area"] for cell in cells), 9600, places=5)
        for i, cell in enumerate(cells):
            polygon = np.asarray(cell["polygon"])
            self.assertTrue(((polygon >= -1e-7) & (polygon <= [120 + 1e-7, 80 + 1e-7])).all())
            center = polygon.mean(axis=0)
            self.assertEqual(np.argmin(np.linalg.norm(points - center, axis=1)), i)

    def test_invalid_inputs_are_rejected(self):
        for positions in [[], [[np.nan, 3]], [[2, 3, 4]]]:
            with self.assertRaises(ValueError):
                bounded_voronoi(positions)
