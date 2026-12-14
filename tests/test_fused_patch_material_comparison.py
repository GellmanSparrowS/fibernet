import unittest

import numpy as np

from examples.tet4_fused_patch_load_sharing import _compare_center_material, _make_coupon


class FusedPatchMaterialComparison(unittest.TestCase):
    def test_center_patch_participation_increases_under_fixed_load(self):
        result = _compare_center_material(_make_coupon())
        cases = [result["cases"][key] for key in ("0.5", "1.0", "2.0")]
        fractions = np.array([case["axial_force_fraction"] for case in cases])
        work = np.array([case["applied_work_J"] for case in cases])
        np.testing.assert_allclose(fractions.sum(axis=1), 1., rtol=0., atol=1e-6)
        np.testing.assert_allclose(fractions[:, 0], fractions[:, 2], rtol=0., atol=5e-5)
        self.assertTrue(np.all(np.diff(fractions[:, 1]) > 0.))
        self.assertTrue(np.all(np.diff(work) < 0.) and np.all(work > 0.))
        self.assertGreater(fractions[-1, 1] - fractions[0, 1], 0.06)
        self.assertLess(1. - work[-1] / work[0], 0.04)
