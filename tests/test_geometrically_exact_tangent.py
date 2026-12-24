"""Computed compatible-tangent signs, not physical stability certificates."""
import importlib.util
import unittest
import numpy as np
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.geometrically_exact import solve_geometrically_exact_frame_3d

@unittest.skipUnless(importlib.util.find_spec("exudyn"),"optional Exudyn backend")
class TestComputedTangent(unittest.TestCase):
    def test_clamped_pinned_compression_signs(self):
        ids=[2**54+1,2**54+3,2**54+5]
        graph=StructureGraph.from_dict(dict(dimension=3,
            nodes=[dict(id=k,position=[j*.004,0.,0.]) for j,k in enumerate(ids)],
            edges=[dict(id=2**55+j,node_i=ids[j],node_j=ids[j+1],radius=.0002) for j in range(2)]))
        kw=dict(length_unit="m",fixed_node_ids=ids[:1],material_override=Material(youngs_modulus=1e8),
                subdivisions=8,load_steps=60)
        for eps,sign in [(0.,"positive"),(.00315,"positive"),(.00316,"negative"),(.01,"negative")]:
            with self.subTest(eps=eps):
                drive={ids[-1]:[-.008*eps,0.,0.]}
                r=solve_geometrically_exact_frame_3d(graph,**kw,prescribed_displacements_m_by_id=drive,tangent_diagnostic=True)
                d=r.tangent_diagnostic
                self.assertEqual((d.status,d.coarse_sign,d.fine_sign),(sign,sign,sign))
                self.assertEqual(d.free_dofs,93)
                self.assertLess(d.relative_step_difference,1e-8)
                self.assertFalse(r.stability_checked)
                if eps==.00315:
                    base=solve_geometrically_exact_frame_3d(graph,**kw,prescribed_displacements_m_by_id=drive)
                    self.assertIsNone(base.tangent_diagnostic)
                    np.testing.assert_array_equal(base.displacements_m,r.displacements_m)
                    np.testing.assert_array_equal(base.reaction_forces_N,r.reaction_forces_N)
                    self.assertEqual(base.strain_energy_J,r.strain_energy_J)
        with self.assertRaisesRegex(ValueError,"tangent_diagnostic must be bool"):
            solve_geometrically_exact_frame_3d(graph,**kw,tangent_diagnostic=1)

    def test_unresolved_preserves_valid_native_solution(self):
        graph=StructureGraph(dimension=3,tolerance=1e-12)
        a=graph.add_node((0,0,0));b=graph.add_node((.01,0,0))
        graph.add_edge(a,b,radius=.0002)
        kw=dict(length_unit="m",material_override=Material(youngs_modulus=1e8),subdivisions=1,load_steps=20,tangent_diagnostic=True)
        r=solve_geometrically_exact_frame_3d(graph,fixed_node_ids=[a,b],**kw)
        self.assertEqual(r.tangent_diagnostic.status,"unresolved")
        self.assertEqual(r.tangent_diagnostic.free_dofs,0)
        self.assertFalse(r.stability_checked)
        m=solve_geometrically_exact_frame_3d(graph,fixed_node_ids=[a],moments_by_id={b:[0,0,1e-7]},**kw)
        self.assertEqual(m.tangent_diagnostic.status,"unresolved")
        self.assertIn("moment",m.tangent_diagnostic.reason)
        self.assertGreater(m.strain_energy_J,0)
        self.assertFalse(m.stability_checked)

    def test_curved_mixed_control(self):
        ids=[2**54+1,2**54+3,2**54+5]
        x=np.array([[0.,0.,0.],[.003,.002,.0025],[.008,-.001,.0015]])
        edges=[dict(id=2**55+j,node_i=ids[j],node_j=ids[j+1],radius=.0002,
                    internal_points=[((x[j]+x[j+1])/2+np.array([0,.0001,0])).tolist()]) for j in range(2)]
        graph=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=i,position=p.tolist()) for i,p in zip(ids,x)],edges=edges))
        for hold,n in [(False,69),(True,66)]:
            r=solve_geometrically_exact_frame_3d(graph,length_unit="m",fixed_node_ids=ids[:1],
                material_override=Material(youngs_modulus=1e8,poissons_ratio=.3),
                subdivisions=3,load_steps=60,reference_tolerance_m=5e-6,
                prescribed_displacements_m_by_id={ids[-1]:[-.00035,.00035,.0005]},
                fixed_rotation_node_ids=ids[-1:] if hold else None,
                forces_by_id={ids[1]:[0.,0.,1e-5]},tangent_diagnostic=True)
            self.assertEqual(r.tangent_diagnostic.status,"positive")
            self.assertEqual(r.tangent_diagnostic.free_dofs,n)
            self.assertFalse(r.stability_checked)
