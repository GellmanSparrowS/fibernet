"""Native finite-F arc geometry to a periodic resistor graph (synthetic)."""
import importlib.util
import unittest
import numpy as np
from scipy.linalg import null_space

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import solve_periodic_frame_response
from fibernet.sim.linear_transport import solve_periodic_linear_transport


@unittest.skipUnless(importlib.util.find_spec("exudyn"), "optional native frame")
class NativePeriodicElectric(unittest.TestCase):
    def test_multiple_paths_material_layouts_and_current_power(self):
        rng = np.random.default_rng(2401)
        box = np.array([1.0, 1.2, .85])
        points = rng.uniform(.12, .88, (12, 3))*box
        connections = [(i, (i+1)%12) for i in range(12)]
        connections += [(0,5), (2,7), (5,10), (9,1), (10,3)]
        base = 2**54
        shifts = {base+100+i: tuple(rng.integers(-1,2,3))
                  for i in range(len(connections))}
        edges=[]
        for k,(i,j) in enumerate(connections):
            eid=base+100+k
            chord=points[j]-points[i]+np.array(shifts[eid])*box
            radius=min(float(rng.uniform(.035,.075)),.09*np.linalg.norm(chord))
            edges.append(dict(id=eid,node_i=base+i,node_j=base+j,radius=radius))
        graph=StructureGraph.from_dict(dict(dimension=3,edges=edges,
            nodes=[dict(id=base+i,position=x.tolist()) for i,x in enumerate(points)]))
        E=np.array([2e7]*8+[4e8]*9)
        np.random.default_rng(17).shuffle(E)
        B=np.zeros((len(edges),len(points)))
        for k,(i,j) in enumerate(connections):
            B[k,i]=-1;B[k,j]=1
        N=null_space(B.T)
        S=np.array(list(shifts.values()),float)
        resistivity=1e-4*np.where(np.arange(len(edges))%3==0,100.,1.)
        area=np.pi*(1e-3*np.array([e["radius"] for e in edges]))**2
        responses=[]
        cases=[(np.diag([1.,.975,1.]), E),
               (np.diag([1.,.975,1.]), E[::-1]),
               (np.array([[1.,.07,0],[0,1,0],[0,0,1.]]), E)]
        for F,allocation in cases:
            out=solve_periodic_frame_response(graph,np.diag(box),shifts,F,length_unit="mm",
                material_override={k:Material(youngs_modulus=float(v),poissons_ratio=.3)
                    for k,v in zip(shifts,allocation)},subdivisions=8,load_steps=32)
            # Caller owns the section and resistivity model. Here fixed area.
            lengths=np.array([out.edge_geometry[k].deformed_segment_arc_lengths_m.sum()
                              for k in shifts])
            G=area/(resistivity*lengths)
            deformed=out.deformed_cell_m
            result=solve_periodic_linear_transport(graph,deformed,shifts,
                dict(zip(shifts,G)),length_unit="m")
            # Independent cycle-space dual in lattice coordinates.
            J=N@np.linalg.solve(N.T@(N/G[:,None]),N.T@S)
            C=S.T@J
            sigma=deformed@C@deformed.T/np.linalg.det(deformed)
            self.assertEqual(result.winding_rank,3)
            self.assertEqual(result.edge_ids,tuple(shifts))
            np.testing.assert_allclose(result.lattice_conductance_S,C,rtol=1e-10,atol=1e-14)
            np.testing.assert_allclose(result.conductivity_S_per_m,sigma,rtol=1e-10,atol=1e-10)
            np.testing.assert_allclose(result.edge_current_A_per_lattice_V,J,rtol=1e-9,atol=1e-13)
            np.testing.assert_allclose(B.T@J,0.,atol=1e-12)
            responses.append(result.lattice_conductance_S)
        self.assertGreater(np.linalg.norm(responses[0]-responses[1]),1e-10)
        self.assertGreater(np.linalg.norm(responses[0]-responses[2]),1e-10)
