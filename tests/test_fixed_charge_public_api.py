# SPDX-License-Identifier: MIT
import unittest

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.electrostatics import (
    GroundedPlanarCollector,
    PrescribedChargeSheet,
    evaluate_electrostatic_loads,
)


class FixedChargePublicAPI(unittest.TestCase):
    def fixture(self):
        n = 2**53 + 19
        graph = StructureGraph.from_dict({
            "dimension": 3,
            "nodes": [{"id": n+1, "position": [-10, 0, 9]},
                      {"id": n, "position": [10, 0, 9]}],
            "edges": [{"id": n+7, "node_i": n+1, "node_j": n, "radius": .7}],
        })
        return graph, n

    def test_grounded_and_prescribed_charge_have_different_sign_controls(self):
        g, n = self.fixture()
        before = g.to_dict()
        sheet = PrescribedChargeSheet(30e-6, 20e-6, 4e-6)
        versions = {}
        for key, collector in [
            ("bare", GroundedPlanarCollector()),
            ("glass", GroundedPlanarCollector(2e-6, 4.)),
            ("sheet", sheet),
        ]:
            results = [
                evaluate_electrostatic_loads(g, {n+7:sign*2e-13}, {n+7:n+11},
                    length_unit="um", collector=collector)
                for sign in (1, -1)
            ]
            versions[key] = results
            for out in results:
                self.assertEqual(out.node_ids, (n, n+1))
                self.assertFalse(out.forces_N.flags.writeable)
                np.testing.assert_allclose(out.forces_N.sum(axis=0)+out.collector_reaction_N,
                                           0., rtol=0., atol=1e-20)
            force_sign = -1 if key == "sheet" else 1
            np.testing.assert_allclose(results[0].forces_N, force_sign*results[1].forces_N,
                                       rtol=2e-11, atol=1e-20)
        self.assertLess(versions["bare"][0].forces_N[:,2].sum(), 0)
        self.assertLess(versions["glass"][0].forces_N[:,2].sum(), 0)
        self.assertGreater(versions["sheet"][0].forces_N[:,2].sum(), 0)
        self.assertEqual(g.to_dict(), before)

    def test_requires_declared_boundary_and_same_edge_ids(self):
        g, n = self.fixture()
        with self.assertRaisesRegex(TypeError, "collector must be"):
            evaluate_electrostatic_loads(g, {n+7:2e-13}, {n+7:0}, length_unit="um",
                                        collector=(0.,1.))
        with self.assertRaisesRegex(ValueError, "maps must cover"):
            evaluate_electrostatic_loads(g, {n+7:2e-13}, {n+8:0}, length_unit="um")


class ElectrostaticsToBeam(unittest.TestCase):
    def test_connected_three_fiber_example_and_graph_insertion_order(self):
        from fibernet.examples.fixed_charge_beam import _fixture, _solve, run_example
        samples = run_example()
        np.testing.assert_equal(samples["neutral"]["tip_displacement_nm"], np.zeros((3,3)))
        self.assertGreater(samples["charged_sheet"]["tip_displacement_nm"][0][2], 0.)
        self.assertLess(samples["grounded_metal"]["tip_displacement_nm"][0][2], 0.)
        for sample in samples.values():
            self.assertLess(sample["force_balance_error_N"], 1e-19)
            self.assertLess(sample["moment_balance_error_N_m"], 1e-24)
        for reverse in (False, True):
            graph, ids, q, owner = _fixture(reverse)
            field = evaluate_electrostatic_loads(graph,q,owner,length_unit="m",
                                                 collector=GroundedPlanarCollector())
            u,_,_ = _solve(graph, field, (ids[0],ids[3],ids[6]))
            np.testing.assert_allclose([u[i]*1e9 for i in (ids[2],ids[5],ids[8])],
                                     samples["grounded_metal"]["tip_displacement_nm"],
                                     rtol=2e-8, atol=2e-10)

    def test_single_cantilever_matches_virtual_work_for_actual_nodal_loads(self):
        from fibernet.examples.fixed_charge_beam import _solve
        x=np.linspace(0.,25e-6,6)
        g=StructureGraph(dimension=3,tolerance=1e-12)
        ids=[g.add_node((v,0.,8e-6)) for v in x]
        edges=[g.add_edge(i,j,radius=1.1e-6) for i,j in zip(ids,ids[1:])]
        out=evaluate_electrostatic_loads(g,{k:1.5e-15 for k in edges},
                                           {k:8 for k in edges},length_unit="m",
                                           collector=GroundedPlanarCollector())
        young=680e6
        u, R, M=_solve(g,out,(ids[0],),young=young)
        forces=dict(zip(out.node_ids,out.forces_N))
        inertia=np.pi*(1.1e-6)**4/4
        v=x**2*(3*x[-1]-x)/(6*young*inertia)
        expected=v@np.array([forces[i][2] for i in ids])
        self.assertLess(expected,0.)
        np.testing.assert_allclose(u[ids[-1]][2],expected,rtol=1e-9,atol=1e-18)
        self.assertLess(R,1e-20)
        self.assertLess(M,1e-24)


if __name__ == "__main__":
    unittest.main()
