import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from examples.tet4_four_junction_mechanoelectric import _network


class TestFourJunctionMechanoelectric(unittest.TestCase):
    def test_four_welds_and_registered_pads(self):
        points, cells, lower, upper, weld_count = _network()
        self.assertEqual(weld_count, 4)
        self.assertTrue(lower.any() and upper.any())
        self.assertFalse(np.any(lower & upper))
        np.testing.assert_allclose(np.abs(points[lower, 0]), 14, atol=1e-10, rtol=0)
        np.testing.assert_allclose(np.abs(points[upper, 1]), 14, atol=1e-10, rtol=0)
        self.assertTrue(np.all(np.linalg.det(np.diff(points[cells], axis=1)) > 0))

    @unittest.skipUnless(importlib.util.find_spec("pyamg"), "requires the solid-iterative extra")
    def test_source_entry_point(self):
        output = subprocess.check_output(
            [sys.executable, "-m", "examples.tet4_four_junction_mechanoelectric"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            timeout=150,
        )
        report = json.loads(output)
        self.assertEqual(report["weld_count"], 4)
        self.assertAlmostEqual(report["axial_strain"], 0.01, delta=1e-12)
        # Fixed-pad reference: independent scalar assembly on this deformed mesh.
        self.assertAlmostEqual(report["conductance_before_S"], 8.65849e-6, delta=0.07e-6)
        self.assertAlmostEqual(report["relative_conductance_change"], -0.0068283, delta=2e-4)
