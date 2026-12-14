import unittest

import numpy as np

from examples import charged_fiber_junction_release as example
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim._electrostatic_loads import electrostatic_loads


class ChargedFiberJunctionRelease(unittest.TestCase):
    def test_crossed_lines_agree_with_native_loads(self):
        for segments in (3, 5):
            for displacement in ([.12, .13], [.4, .48], [.67, .63], [.51, .60]):
                with self.subTest(segments=segments, displacement=displacement):
                    graph = StructureGraph(dimension=3, tolerance=1e-13)
                    position = example._HEIGHTS - displacement
                    grid = np.linspace(-example._LENGTH/2, example._LENGTH/2, segments + 1)
                    charges, owners = {}, {}
                    for fiber in range(2):
                        xyz = np.zeros((segments + 1, 3))
                        xyz[:, fiber] = grid
                        xyz[:, 2] = position[fiber]
                        ids = [graph.add_node(v*example._HEIGHT_M, merge=False) for v in xyz]
                        for u, v in zip(ids[:-1], ids[1:]):
                            edge = graph.add_edge(u, v, radius=example._RADIUS*example._HEIGHT_M)
                            charges[edge] = ((-1)**fiber * example._LINE_CHARGE_C_M
                                             * example._LENGTH * example._HEIGHT_M / segments)
                            owners[edge] = fiber
                    native = electrostatic_loads(graph, charges, owners, length_unit="m",
                                                 grounded_slab=(0., 1.))
                    force, potential = example._field(np.array(displacement))
                    np.testing.assert_allclose(force, -native.forces_N[:, 2].reshape(2, -1).sum(1)
                                               / example._FORCE_N, atol=1e-10, rtol=1e-9)
                    self.assertAlmostEqual(potential, native.potential_J / example._ENERGY_J, places=10)
                    np.testing.assert_allclose(native.forces_N.sum(axis=0)
                                               + native.collector_reaction_N, 0., atol=2e-22)

    def test_discrete_event_order_and_carried_junction_state(self):
        events = {
            "unbonded": ["plate", "recontact"],
            "weak_junction": ["rupture", "plate", "recontact"],
            "strong_junction": ["plate", "recontact"],
        }
        result = example.run_example()
        for (name, (stiffness, fraction)) in zip(events, ((12., 0.), (12., .1134), (80., .1134))):
            with self.subTest(name=name):
                first = result[name]
                second = example._run(stiffness, fraction, method="RK45", max_step=.023)
                a, b = first["events"], second["events"]
                self.assertEqual([e[0] for e in a], events[name])
                self.assertEqual([e[0] for e in a], [e[0] for e in b])
                np.testing.assert_allclose([e[1:] for e in a], [e[1:] for e in b], atol=2e-7, rtol=0.)
                self.assertAlmostEqual(a[-1][2], 0., places=8)
                self.assertTrue(all(a[i][1] < a[i+1][1] for i in range(len(a)-1)))
                self.assertEqual(first["old_junction_retained"], name == "strong_junction")
                self.assertEqual(second["old_junction_retained"], first["old_junction_retained"])
                if name == "strong_junction":
                    self.assertGreater(first["old_junction_secant_N_per_m"], 0.)
                    self.assertLess(first["maximum_opening_over_height"], example._OPENING_AT_FAILURE)
                else:
                    self.assertEqual(first["old_junction_secant_N_per_m"], 0.)
                self.assertLess(max(first["energy_defect"], second["energy_defect"]), 3e-8)
