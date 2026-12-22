"""Executable source-example regression without a JAX dependency."""
import importlib.util
from pathlib import Path
import runpy
import unittest
from dataclasses import replace

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("exudyn"), "optional native backend")
class StraightEquilibriumStability(unittest.TestCase):
    def test_admissible_energy_decline_on_two_discretizations(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "periodic_straight_stability.py"
        api = runpy.run_path(str(example))
        evaluate = api["evaluate"]
        curvature = api["straight_direction_curvature"]
        h = api["AMPLITUDES_M"]
        for n in (4, 8):
            for strain, sign in ((-.0001, 1.), (-.02, -1.)):
                with self.subTest(subdivisions=n, strain=strain):
                    q, energy, delta = evaluate(strain, n)
                    self.assertIsNone(q.tangent_Pa)
                    self.assertGreater(q.strain_energy_J, 0.)
                    self.assertLess(abs(energy/q.strain_energy_J-1), 2e-9)
                    self.assertLess(q.periodic_translation_error_m, 1e-13)
                    self.assertTrue(np.all(sign*delta > 1e-14))
                    station = q.edge_geometry[min(q.edge_geometry)]
                    analytical = curvature(station)
                    self.assertGreater(sign*analytical, 1.)
                    centered = delta[-1].sum()/h[-1]**2
                    self.assertLess(abs(centered/analytical-1.), 2e-4)

                    if n == 4 and sign == 1.:
                        x = station.centerline_nodes_relative_m.copy()
                        x[1, 2] += 1e-6
                        with self.assertRaisesRegex(ValueError, "straight"):
                            curvature(replace(station, centerline_nodes_relative_m=x))
                        directors = station.station_director_matrices.copy()
                        directors[:] = directors[:, :, [2, 1, 0]]
                        with self.assertRaisesRegex(ValueError, "straight"):
                            curvature(replace(station, station_director_matrices=directors))
                    np.testing.assert_allclose(delta[:, 0], delta[:, 1], rtol=1e-6, atol=0.)
                    # Squared-amplitude scaling confirms a resolved second
                    # variation, not just one finite-deflection energy change.
                    np.testing.assert_allclose(delta[:-1], 4*delta[1:], rtol=2e-4, atol=0.)
