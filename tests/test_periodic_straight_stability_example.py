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


    def test_imperfect_reference_candidate_and_stability_gate(self):
        example=Path(__file__).resolve().parents[1]/"examples"/"periodic_straight_stability.py"
        run=runpy.run_path(str(example))["bowed_equilibrium"]
        straight=run(0.)
        pos=run(2e-6,check_tangent=True)
        neg=run(-2e-6)
        for r in (straight,pos,neg):
            self.assertLess(r["periodic_translation_error_m"],1e-13)
            self.assertLess(r["relative_macro_work_error"],2e-3)
            np.testing.assert_allclose(r["energy_J"],r["independent_energy_J"],rtol=2e-9)
        np.testing.assert_allclose(pos["energy_J"],neg["energy_J"],rtol=1e-9)
        np.testing.assert_allclose(pos["first_piola_xx_Pa"],neg["first_piola_xx_Pa"],rtol=1e-9)
        np.testing.assert_allclose(pos["half_midpoint_bow_yz_um"],-np.asarray(neg["half_midpoint_bow_yz_um"]),rtol=1e-8,atol=1e-7)
        self.assertGreater(np.linalg.norm(pos["half_midpoint_bow_yz_um"]),100.)
        self.assertLess(abs(pos["equivalent_axial_force_N"]),.1*abs(straight["equivalent_axial_force_N"]))
        if all(importlib.util.find_spec(name) for name in ("jax","jaxlib")):
            self.assertEqual(pos["microscopic_tangent"],"negative_or_unresolved")
        else:
            self.assertEqual(pos["microscopic_tangent"],"optional_provider_unavailable")


    def test_equal_support_inventory_and_refined_geometry_screen(self):
        example=Path(__file__).resolve().parents[1]/"examples"/"periodic_straight_stability.py"
        api=runpy.run_path(str(example))
        run=api["supported_equilibrium"]
        coarse=[run(layout,4) for layout in ("center","spread")]
        fine=[run(layout,8) for layout in ("center","spread")]
        for result in coarse+fine:
            np.testing.assert_allclose(result["added_nominal_volume_m3"],
                        np.pi*api["RADIUS_M"]**2*api["CELL_LENGTH_M"],rtol=2e-15)
            self.assertGreater(result["reference_support_gap_m"],0.)
            self.assertLess(result["periodic_translation_error_m"],1e-13)
            np.testing.assert_allclose(result["energy_J"],result["independent_energy_J"],rtol=2e-9)
        self.assertTrue(all(r["support_screen"]=="polygon_station_positive_gap" for r in coarse))
        self.assertEqual(fine[0]["support_screen"],"rejected")
        self.assertLess(fine[0]["endpoint_support_gap_m"],0.)
        self.assertIsNone(fine[0]["microscopic_tangent"])
        self.assertEqual(fine[1]["support_screen"],"polygon_station_positive_gap")
        self.assertGreater(fine[1]["endpoint_support_gap_m"],0.)
        self.assertLess(fine[1]["enumerated_nonexempt_arc_gap_lower_estimate_m"],0.)
        if all(importlib.util.find_spec(name) for name in ("jax","jaxlib")):
            self.assertLess(coarse[0]["axial_incremental_Pa"],0.)
            self.assertGreater(coarse[1]["axial_incremental_Pa"],0.)
            self.assertGreater(fine[1]["axial_incremental_Pa"],0.)
            self.assertEqual(fine[1]["microscopic_tangent"],"returned")
        else:
            self.assertEqual(fine[1]["microscopic_tangent"],"optional_provider_unavailable")
