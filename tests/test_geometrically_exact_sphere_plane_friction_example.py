"""Small synthetic check for the source-only, fixed boundary example."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np


def _load_example():
    path = (Path(__file__).resolve().parents[1] / "examples"
            / "geometrically_exact_sphere_plane_friction.py")
    spec = importlib.util.spec_from_file_location("ge_sphere_plane_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSpherePlaneFrictionExample(unittest.TestCase):
    def test_parallel_root_is_rejected(self):
        example = _load_example()
        traction = np.array([3e-7, 2e-7])
        with self.assertRaisesRegex(RuntimeError, "dissipative"):
            example._verify_slide(np.zeros(2), traction, traction * 10)
        example._verify_slide(np.zeros(2), traction, -traction * 10)

    @unittest.skipUnless(importlib.util.find_spec("exudyn"), "optional Exudyn backend")
    def test_two_dimensional_contact_and_frictionless_control(self):
        example = _load_example()
        stats, states = example.run(substeps=1)
        self.assertGreater(stats["D"], 0.0)
        self.assertLess(abs(stats["closure"]), 1e-15)
        self.assertGreater(stats["minclear"], 0.0)
        self.assertGreater(stats["counts"]["stick"], 0)
        self.assertGreater(stats["counts"]["slide"], 0)
        self.assertEqual(states[-1]["kind"], "open")
        self.assertTrue(any(q["kind"] != "open" for q in states[1:-1]))
        self.assertEqual(states[-1]["N"], 0.0)
        for q in states[1:]:
            t = q["t"]
            cap = 0.38 * q["N"]
            self.assertGreaterEqual(q["gap"], -3e-12)
            self.assertGreaterEqual(q["N"], 0.0)
            if q["N"] > 0:
                self.assertLess(abs(q["gap"]), 3e-12)
            self.assertLessEqual(np.linalg.norm(t), cap + 1e-12)
            if q["kind"] == "slide":
                self.assertLess(t @ q["ds"], 0.0)
                self.assertAlmostEqual(np.linalg.norm(t), cap, delta=1e-15)
        # A native stick trial obeys both component-wise limits but violates
        # the actual Coulomb disk; at precisely that state the circle slips.
        diagonal = next(q for q in states if q.get("rectangle_false_stick") is not None)
        tx, ty, cap = diagonal["rectangle_false_stick"]
        self.assertLessEqual(max(abs(tx), abs(ty)), cap)
        self.assertGreater(np.hypot(tx, ty), cap)
        self.assertEqual(diagonal["kind"], "slide")
        self.assertGreater(np.linalg.norm(np.cross(example.ARM, np.r_[diagonal["t"], 0])),
                           1e-11)
        zero, states = example.run(substeps=1, friction=0.0)
        self.assertEqual(zero["D"], 0.0)
        self.assertLess(abs(zero["W"]), 1e-15)
        self.assertTrue(all(not np.any(q["t"]) for q in states))
