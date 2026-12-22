# SPDX-License-Identifier: MIT
"""Finite welded-frame recruitment on the optional native provider."""
import unittest

import numpy as np

from examples.geometrically_exact_welded_recruitment import evaluate, fixture


class WeldedRecruitmentExample(unittest.TestCase):
    def test_braced_geometry_has_same_rod_inventory(self):
        _, plain, scale = fixture()
        _, ring, scaled = fixture(braced=True)
        _, divided, _ = fixture(braced=True,bisect_reference=True)
        self.assertEqual(scale,1.)
        self.assertLess(scaled,1.)
        np.testing.assert_allclose([ring,divided],plain,rtol=2e-15)
        with self.assertRaisesRegex(ValueError, "1 mN control"):
            evaluate(.2,braced=True)

    def test_tensile_recruitment_and_matched_low_load_control(self):
        try:
            import exudyn
        except (ImportError,OSError):
            self.skipTest("optional Exudyn backend is unavailable")
        if exudyn.__version__ != "1.14.6":
            self.skipTest("example requires Exudyn 1.14.6")
        low, high = (evaluate(f) for f in (.001,.5))
        matched = evaluate(.001,braced=True)
        self.assertGreater(low["bending_fraction"],.95)
        self.assertGreater(high["axial_fraction"],.75)
        self.assertGreater(high["tip_extension_m"],low["tip_extension_m"])
        self.assertGreater(matched["axial_fraction"],.95)
        self.assertLess(matched["tip_extension_m"],.1*low["tip_extension_m"])
        for r in (low,high,matched):
            self.assertLess(r["force_balance_N"]/r["force_N"],1e-7)
            self.assertLess(r["weld_gap_m"],1e-10)
