"""Checks for the optional source example, not a public API contract."""
from pathlib import Path
import runpy
import unittest

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.core.viscoelastic import LinearViscoelasticMaterial as Law
from fibernet.sim.fem import BeamFrameFEM

example = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                             "examples" / "viscoelastic_welded_frame_frequency.py"))
solve = example["solve"]


def build(unit):
    a,b,c,d=(2**54+k for k in (3,7,13,19))
    i,j,k,l,m=(2**54+k for k in (29,37,43,71,101))
    xyz=unit*np.array([[0,0,0],[.01,.002,.003],[.018,.002,.004],[.01,.008,.006]])
    edges=[(a,b),(b,c),(a,d),(b,d),(c,d)]
    g=StructureGraph.from_dict(dict(dimension=3,
        nodes=[dict(id=x,position=p.tolist()) for x,p in zip((a,b,c,d),xyz)],
        edges=[dict(id=x,node_i=y,node_j=z,radius=unit*.00015)
               for x,(y,z) in zip((i,j,k,l,m),edges)]))
    return g


class FrequencyExampleTests(unittest.TestCase):
    def test_units_passivity_reciprocity_and_elastic_owner(self):
        g=build(1)
        a,_,c,_=tuple(g.nodes)
        p={a:np.zeros(6),c:[2e-6,1e-6,-.5e-6,2e-4,0.,1e-4]}
        E=Law(2e8,((1e8,.3),));G=Law(8e7,((4e7,.3),))
        mats={k:(E,G) for k in g.edges}
        def call(graph=g, unit="m", w=3., motion=p, laws=mats):
            return solve(graph,length_unit=unit,angular_frequency_rad_s=w,
                         prescribed_by_id=motion,materials_by_id=laws)
        for w in (0.,.02,3.,150.):
            r=call(w=w); s=call(graph=build(1e3),unit="mm",w=w)
            np.testing.assert_allclose(r.reaction_N_and_Nm,s.reaction_N_and_Nm,atol=1e-14,rtol=1e-9)
            np.testing.assert_allclose(r.displacement_m_and_rad,s.displacement_m_and_rad,atol=1e-14,rtol=1e-9)
            self.assertTrue(np.all(r.edge_loss_per_cycle_J>=0))
            self.assertEqual(r.loss_per_cycle_J>0,w>0)
            if w>0:
                r2=call(w=w,motion={a:np.zeros(6),c:[0.,1e-6,0.,0.,1e-4,0.]})
                i=r.node_ids.index(c)
                f1=r.reaction_N_and_Nm[i]; f2=r2.reaction_N_and_Nm[i]
                x1=r.displacement_m_and_rad[i]; x2=r2.displacement_m_and_rad[i]
                np.testing.assert_allclose(x1@f2,x2@f1,atol=1e-17,rtol=1e-9)
            else:
                from fibernet.core.material import Material
                indices={k:i for i,k in enumerate(r.node_ids)}
                X=np.asarray([g.nodes[k].position for k in r.node_ids])
                edges=np.asarray([(indices[g.edges[k].node_i],indices[g.edges[k].node_j])
                                  for k in r.edge_ids]).T
                public=BeamFrameFEM(2e8,.25).solve_3d(edges,X,np.array([.00015]*len(mats)),
                    fixed_nodes=[indices[a]],prescribed_disp={indices[c]:p[c]},damping=0,
                    edge_materials=[Material(youngs_modulus=2e8,poissons_ratio=.25)]*len(mats))
                np.testing.assert_allclose(r.reaction_N_and_Nm,public["reactions"],atol=1e-14,rtol=1e-9)

    def test_zero_frequency_mechanism_invalid_id_and_nonfinite(self):
        g=build(1); a,_,c,_=tuple(g.nodes)
        w=Law.maxwell(2e8,1e8)
        k={x:(w,w) for x in g.edges}
        p={a:np.zeros(6),c:[1e-6,0,0,0,0,0]}
        for freq,motion,pattern in ((0.,p,"zero stiffness"),(np.nan,p,"frequency"),
                                    (1.,{99:np.zeros(6)},"stable node IDs"),
                                    (1.,{a:[0,0,0,0,0,np.inf]},"finite amplitudes")):
            with self.assertRaisesRegex(ValueError,pattern):
                solve(g,length_unit="m",angular_frequency_rad_s=freq,materials_by_id=k,
                      prescribed_by_id=motion)
        valid=solve(g,length_unit="m",angular_frequency_rad_s=1.,materials_by_id=k,
                    prescribed_by_id=p)
        self.assertGreater(valid.loss_per_cycle_J,0)

    def test_independent_E_and_G_spectra_and_curved_input(self):
        g=StructureGraph(dimension=3)
        a=g.add_node([0.,0.,0.])
        b=g.add_node([.01,0.,0.])
        radius=.00015
        edge=g.add_edge(a,b,radius=radius)
        E=Law(2e8,((1e8,.3),));G=Law(5e7,((8e7,.025),))
        w=3.
        p={a:np.zeros(6),b:[2e-6,0.,0.,-2e-4j,0.,0.]}
        result=solve(g,length_unit="m",angular_frequency_rad_s=w,
                     prescribed_by_id=p,materials_by_id={edge:(E,G)})
        i=result.node_ids.index(b)
        np.testing.assert_allclose(result.reaction_N_and_Nm[i,[0,3]],
            [2e-6*E.complex_modulus(w)*np.pi*radius**2/.01,
             -2e-4j*G.complex_modulus(w)*np.pi*radius**4/(2*.01)],rtol=1e-12,atol=1e-20)
        curved=StructureGraph(dimension=3)
        a=curved.add_node([0.,0.,0.]);b=curved.add_node([.01,0.,0.])
        edge=curved.add_edge(a,b,radius=radius,internal_points=np.array([[.005,.001,0]]))
        with self.assertRaisesRegex(ValueError,"straight two-node"):
            solve(curved,length_unit="m",angular_frequency_rad_s=w,
                  prescribed_by_id={a:np.zeros(6)},materials_by_id={edge:(E,G)})


if __name__ == "__main__":
    unittest.main()
