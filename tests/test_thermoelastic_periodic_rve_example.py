# SPDX-License-Identifier: MIT
"""Small numerical checks of the source-only RVE example."""
import importlib.util
from itertools import combinations
from pathlib import Path
import unittest

import numpy as np

PATH = Path(__file__).resolve().parents[1] / "examples" / "thermoelastic_periodic_rve.py"
SPEC = importlib.util.spec_from_file_location("thermoelastic_periodic_rve", PATH)
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)


class ThermoelasticRVEExample(unittest.TestCase):
    def test_neighbor_agreement_fixed_count_null(self):
        # All k=3 placements in m=8 tiles, with a second all-one family.
        agreement = []
        for indices in combinations(range(8), 3):
            field = np.ones((8, 2), dtype=int)
            field[:, 0] = 0
            field[list(indices), 0] = 1
            agreement.append(example.excess_neighbor_agreement(field.reshape(2, 2, 2, 2)))
        self.assertAlmostEqual(np.mean(agreement), 0., places=15)
        self.assertLess(min(agreement), 0.)
        self.assertGreater(max(agreement), 0.)

    def test_copy_carries_same_work_per_si_volume(self):
        labels = example.fixture()[-1]
        a = example.solve(1, labels[None, :])
        b = example.solve(2, np.tile(labels, (8, 1)))
        self.assertAlmostEqual(b.mechanical.cell_measure_SI / a.mechanical.cell_measure_SI, 8.)
        self.assertLess(example.relative_energy(example.thermal_hessian(b), example.thermal_hessian(a)), 2e-8)
        np.testing.assert_allclose(b.stress_free_expansion_per_K, a.stress_free_expansion_per_K,
                                   rtol=2e-8, atol=1e-13)
        np.testing.assert_allclose(b.stress_free_internal_energy_density_J_per_m3_per_K2,
                                   a.stress_free_internal_energy_density_J_per_m3_per_K2, rtol=2e-8)

    def test_generalized_energy_congruence_and_singular_reference(self):
        C = np.diag([4000., 2100., 5300., 1200., 750., 900.])
        alpha = np.array([23e-6, 23e-6, 23e-6, 0., 0., 0.])
        s = -C @ alpha
        null = np.block([[C, s[:, None]], [s[None, :], np.array([[alpha @ C @ alpha]])]])
        with self.assertRaisesRegex(ValueError, "rank-deficient"):
            example.relative_energy(null, null)
        H = null.copy()
        H[-1, -1] += 4e-6
        d = np.array([1.02, .98, .99, 1.005, 1.01, .99, 1.025])
        A = H * d[:, None] * d[None, :]
        expected = example.relative_energy(A, H)
        self.assertGreater(expected, 0.)
        # Microstrain and millikelvin conventions give the same energy ratio.
        units = np.diag([1e-6] * 6 + [1e-3])
        self.assertAlmostEqual(example.relative_energy(units @ A @ units, units @ H @ units), expected, places=13)
        # Independent verification against the known isotropic scaling case.
        self.assertAlmostEqual(example.relative_energy(1.017 * H, H), .017, places=13)


if __name__ == "__main__":
    unittest.main()
