import importlib.util
import json
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from fibernet.sim.fem import BeamFrameFEM
from fibernet.sim.nodal_controls import prepare_nodal_controls
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.geometrically_exact import solve_geometrically_exact_frame_3d


class TestOptionalBackend(unittest.TestCase):
    def test_import_and_missing_dependency(self):
        if importlib.util.find_spec("exudyn") is None:
            with self.assertRaisesRegex(ImportError,"Exudyn|exudyn"):
                solve_geometrically_exact_frame_3d(None,length_unit="m",fixed_node_ids=[])


@unittest.skipUnless(importlib.util.find_spec("exudyn"),"optional Exudyn backend")
class TestGeometricallyExact(unittest.TestCase):
    @staticmethod
    def fixture():
        g=StructureGraph(dimension=3,tolerance=1e-13)
        i=g.add_node((0.,0.,0.));j=g.add_node((.01,0.,0.));e=g.add_edge(i,j,radius=3e-5)
        return g,i,j,e

    def test_pure_bending(self):
        L=.01;r=3e-5;E=1e9;EI=E*np.pi*r**4/4
        for theta in (.35,1.35,-1.35):
            g,i,j,_=self.fixture()
            before=json.dumps(g.to_dict(),sort_keys=True)
            M=EI*theta/L
            a=solve_geometrically_exact_frame_3d(g,length_unit="m",fixed_node_ids=[i],
                 moments_by_id={j:[0,0,M]},subdivisions=4,load_steps=16,
                 material_override=Material(youngs_modulus=E))
            tip=np.array(g.nodes[j].position)+a.displacements_m[a.node_ids.index(j)]
            exact=np.array([L*np.sin(theta)/theta,L*(1-np.cos(theta))/theta,0.])
            np.testing.assert_allclose(tip,exact,rtol=0,atol=2e-8*L)
            np.testing.assert_allclose(a.strain_energy_J,EI*theta**2/(2*L),rtol=1e-6)
            np.testing.assert_allclose(a.reaction_moments_Nm[a.node_ids.index(i)],[0,0,-M],atol=1e-13)
            self.assertFalse(a.stability_checked)
            self.assertFalse(a.displacements_m.flags.writeable)
            self.assertEqual(before,json.dumps(g.to_dict(),sort_keys=True))

    def test_stability_not_implied_by_equilibrium(self):
        g,i,j,_=self.fixture()
        P=np.pi**2*1e9*np.pi*(3e-5)**4/4/(4*.01**2)
        a=solve_geometrically_exact_frame_3d(g,length_unit="m",fixed_node_ids=[i],
                         forces_by_id={j:[-2*P,0,0]},subdivisions=8,load_steps=20)
        self.assertFalse(a.stability_checked)
        self.assertLess(a.displacements_m[a.node_ids.index(j),0],0)
        np.testing.assert_allclose(a.displacements_m[a.node_ids.index(j),1:],0,atol=1e-10)

    def test_invalid_controls_and_material(self):
        g,i,j,e=self.fixture()
        for kw in (dict(fixed_node_ids=[]),dict(fixed_node_ids=[i],material_override={e:Material(youngs_modulus=1.)}),
                   dict(fixed_node_ids=[i],material_override={e+99:Material()})):
            with self.assertRaises(ValueError):
                solve_geometrically_exact_frame_3d(g,length_unit="m",**kw)
    def test_welded_3d_materials_and_rotation(self):
        p=np.array([(0.,0.,0.),(1.,0.,0.),(1.8,.45,.2),(1.7,-.5,.3),(2.5,.30,.5),(2.35,-.4,.75)])*.01
        es=[(0,1),(1,2),(1,3),(2,4),(3,5),(2,3),(4,5),(2,5)]
        base=2**53+200
        ids=[base+i for i in range(len(p))]
        g=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=i,position=v.tolist()) for i,v in zip(ids,p)],
            edges=[dict(id=base+100+k,node_i=ids[i],node_j=ids[j],radius=3e-5) for k,(i,j) in enumerate(es)]))
        before=json.dumps(g.to_dict(),sort_keys=True)
        loads={ids[4]:np.array([0,.15,1.])*1e-9,ids[5]:np.array([0,-.1,.8])*1e-9}
        moments={ids[4]:np.array([2e-13,-1e-13,1e-13])}
        fixed=[ids[0],ids[3]]
        kw=dict(length_unit="m",fixed_node_ids=fixed,forces_by_id=loads,moments_by_id=moments,subdivisions=8,load_steps=16)
        a=solve_geometrically_exact_frame_3d(g,**kw)
        b=solve_geometrically_exact_frame_3d(g,material_override=Material(youngs_modulus=2e9),**kw)
        np.testing.assert_allclose(np.linalg.norm(b.displacements_m)/np.linalg.norm(a.displacements_m),.5,rtol=3e-5)
        overrides={k:Material(youngs_modulus=2e9*(1+.1*(i%3))) for i,k in enumerate(g.edges) if i%2}
        c=solve_geometrically_exact_frame_3d(g,material_override=overrides,**kw)
        ctrl=prepare_nodal_controls(g,fixed_node_ids=fixed,forces_by_id=loads,moments_by_id=moments)
        raw=BeamFrameFEM.graph_to_fem_input(g,dim=3)
        reference=BeamFrameFEM(1e9,.3).solve_3d(raw['edge_index'],raw['node_pos'],raw['radii'],damping=0.,
                    edge_materials=[overrides.get(k,e.material) for k,e in g.edges.items()],**ctrl.fem_kwargs(g))
        self.assertLess(np.linalg.norm(c.displacements_m-reference['u'][:,:3])/np.linalg.norm(reference['u'][:,:3]),.01)
        self.assertEqual(before,json.dumps(g.to_dict(),sort_keys=True))
        # Change coordinate frame, length unit and edge orientation together.
        Q=Rotation.from_rotvec([.3,.8,-.6]).as_matrix()
        data=g.to_dict()
        for n in data["nodes"]:n["position"]=(1e3*(Q@np.asarray(n["position"]))).tolist()
        for e in data["edges"]:
            e["radius"]*=1e3; e["node_i"],e["node_j"]=e["node_j"],e["node_i"]
        data["nodes"].reverse();data["edges"].reverse()
        gr=StructureGraph.from_dict(data)
        transformed=solve_geometrically_exact_frame_3d(gr,length_unit="mm",fixed_node_ids=fixed,
            forces_by_id={k:Q@v for k,v in loads.items()},moments_by_id={k:Q@v for k,v in moments.items()},
            material_override=overrides,subdivisions=8,load_steps=16)
        rows=[transformed.node_ids.index(k) for k in c.node_ids]
        np.testing.assert_allclose(transformed.displacements_m[rows],c.displacements_m@Q.T,atol=1e-11,rtol=3e-5)
        np.testing.assert_allclose(transformed.reaction_forces_N[rows],c.reaction_forces_N@Q.T,atol=2e-12)
        np.testing.assert_allclose(transformed.reaction_moments_Nm[rows],c.reaction_moments_Nm@Q.T,atol=2e-13)
        np.testing.assert_allclose(transformed.strain_energy_J,c.strain_energy_J,rtol=3e-5)
if __name__=="__main__":unittest.main()
