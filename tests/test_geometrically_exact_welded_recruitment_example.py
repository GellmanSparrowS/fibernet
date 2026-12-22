# SPDX-License-Identifier: MIT
"""Finite welded-frame recruitment on the optional native provider."""
import unittest

import numpy as np

from examples.geometrically_exact_welded_recruitment import diagnose_braced_equilibrium, evaluate, fixture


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

    def require_native_provider(self):
        try:
            import exudyn
        except (ImportError,OSError):
            self.skipTest("optional Exudyn backend is unavailable")
        if exudyn.__version__ != "1.14.6":
            self.skipTest("example requires Exudyn 1.14.6")

    def test_tensile_recruitment_and_matched_low_load_control(self):
        self.require_native_provider()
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


    def test_opt_in_braced_equilibrium_has_downhill_direction(self):
        self.require_native_provider()
        out = diagnose_braced_equilibrium()
        self.assertEqual(out["diagnosis"],"two_sided_downhill_perturbation")
        self.assertEqual(out["force_N"],.2)
        self.assertLess(out["force_balance_N"]/out["force_N"],1e-7)
        rows = out["perturbations"]
        self.assertEqual([r["amplitude_m"] for r in rows],[1e-6,.5e-6,.25e-6])
        for key in ("delta_potential_plus_J","delta_potential_minus_J"):
            self.assertTrue(all(r[key] < 0. for r in rows))
            scaled = [r[key]/r["amplitude_m"]**2 for r in rows]
            np.testing.assert_allclose(scaled,scaled[-1],rtol=1e-3)
        self.assertLess(rows[-1]["negative_directional_second_difference_N_per_m"],-10.)
