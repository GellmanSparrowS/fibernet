import unittest
from unittest.mock import patch

import numpy as np

from examples import tet4_fused_patch_load_sharing as example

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


    def test_fixed_material_cases_share_one_batch_and_keep_order(self):
        mesh = _make_coupon()
        levers = (2.4, 0., -2.4)
        with patch.object(example, "solve_static_tet4_load_cases",
                          wraps=example.solve_static_tet4_load_cases) as batched:
            output = example._solve_cases(mesh, levers)
        self.assertEqual(batched.call_count, 1)
        self.assertEqual(len(batched.call_args.kwargs["force_cases"]), 3)
        for result, lever in zip(output, levers):
            np.testing.assert_allclose(result["applied_moment_about_cut_origin_Nm"],
                                       [0., lever*example._LOAD_N*1e-6, 0.],
                                       rtol=0., atol=1e-25)
