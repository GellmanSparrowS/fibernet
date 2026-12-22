"""Native periodic curves, using only synthetic welded loops."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import solve_periodic_frame_response


BASE = 2**54 + 20
L = .004
CELL = L*np.eye(3)
F = np.diag([1.025,1.,1.])
MAT = Material(youngs_modulus=9e8,poissons_ratio=.31)


def frame(reverse=False, rebase=False):
    x=L*np.array([[0.,0.,0.],[.5,0.,0.],[0.,1/3,0.],[0.,2/3,0.],[0.,0.,1/3],[0.,0.,2/3]])
    images=np.array([[1,-1,0],[-1,0,1],[0,0,0],[0,1,0],[1,0,-1],[0,0,1]]) if rebase else np.zeros((6,3),int)
    ends=[(0,1),(1,0),(0,2),(2,3),(3,0),(0,4),(4,5),(5,0),(3,5)]
    shifts=[(0,0,0),(1,0,0),(0,0,0),(0,0,0),(0,1,0),
            (0,0,0),(0,0,0),(0,0,1),(0,0,0)]
    rows=[];sh={};expected_arcs={}
    for k,((i,j),jump) in enumerate(zip(ends,shifts)):
        jump=np.array(jump)
        points=None
        eid=BASE+100+k
        if k<2:
            u=np.linspace(k/2,(k+1)/2,5)
            p=L*np.column_stack((u,np.zeros(5),.07*np.sin(2*np.pi*u)))
            p[[0,-1],2]=0
            t=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            derivative=CubicSpline(t,p).derivative()
            expected_arcs[eid]=sum(quad(lambda v:np.linalg.norm(derivative(v)),a,b,epsabs=1e-14)[0]
                                   for a,b in zip(t[:-1],t[1:]))
            points=p[1:-1]
        if reverse:
            if points is not None:points=points[::-1]-CELL@jump
            i,j,jump=j,i,-jump
        if points is not None:points=(points+CELL@images[i]).tolist()
        sh[eid]=tuple(jump+images[i]-images[j])
        rows.append(dict(id=eid,node_i=BASE+i,node_j=BASE+j,radius=22e-6,
                         internal_points=points))
    nodes=[dict(id=BASE+k,position=p.tolist()) for k,p in enumerate(x+images@CELL.T)]
    return StructureGraph.from_dict(dict(dimension=3,nodes=nodes[::-1],edges=rows[::-1])),sh,expected_arcs,images


def solve(case,subdivisions=4,tol=1e-5):
    graph,shifts,_,_=case
    return solve_periodic_frame_response(graph,CELL,shifts,F,length_unit='m',
        material_override=MAT,subdivisions=subdivisions,load_steps=24,reference_tolerance_m=tol)


class SmoothReferenceAdmission(unittest.TestCase):
    def test_curved_tangent_refused_before_optional_backends(self):
        graph,shifts,*_=frame()
        with patch('fibernet.sim._periodic_ge_response._load_native_solver',
                   side_effect=AssertionError('should not load the native backend')):
            with self.assertRaisesRegex(ValueError,'straight-reference tangent'):
                solve_periodic_frame_response(graph,CELL,shifts,F,length_unit='m',
                    reference_tolerance_m=1e-5,return_tangent=True)


@unittest.skipUnless(importlib.util.find_spec('exudyn') is not None,'optional native Exudyn')
class SmoothPeriodicReference(unittest.TestCase):
    def test_lift_reversal_and_station_geometry(self):
        case=frame()
        changed=frame(reverse=True,rebase=True)
        initial=solve(case)
        reverse=solve(changed)
        np.testing.assert_allclose(initial.first_piola_Pa,reverse.first_piola_Pa,rtol=3e-7,atol=2e-6)
        self.assertAlmostEqual(initial.strain_energy_J/reverse.strain_energy_J,1.,delta=2e-7)
        self.assertEqual(initial.node_ids,tuple(sorted(case[0].nodes)))
        self.assertIsNone(initial.tangent_Pa)
        origin_offset=None
        for eid,station in initial.edge_geometry.items():
            x=station.centerline_nodes_relative_m
            Q=station.station_director_matrices
            other=reverse.edge_geometry[eid]
            self.assertEqual(len(x),len(station.deformed_segment_arc_lengths_m)+1)
            self.assertEqual(len(x),len(station.initial_segment_arc_lengths_m)+1)
            np.testing.assert_allclose(np.linalg.det(Q),1.,atol=1e-10)
            self.assertFalse(x.flags.writeable)
            self.assertFalse(Q.flags.writeable)
            chord=np.linalg.norm(np.diff(x,axis=0),axis=1)
            self.assertTrue(np.all(station.deformed_segment_arc_lengths_m>=chord-1e-12))
            edge=case[0].edges[eid]
            start=initial.node_positions_relative_m[initial.node_ids.index(edge.node_i)]
            end=initial.node_positions_relative_m[initial.node_ids.index(edge.node_j)]
            np.testing.assert_allclose(x[0],start,rtol=0,atol=1e-11)
            np.testing.assert_allclose(x[-1],end+initial.deformed_cell_m@case[1][eid],
                                       rtol=0,atol=1e-11)
            # Reversal starts from the representative of the old end.
            correction=changed[3][edge.node_j-BASE]-np.asarray(case[1][eid])
            delta=other.centerline_nodes_relative_m[::-1]-initial.deformed_cell_m@correction-x
            if origin_offset is None:origin_offset=delta[0]
            np.testing.assert_allclose(delta,np.broadcast_to(origin_offset,delta.shape),atol=3e-10,rtol=0)
            if eid in case[2]:
                self.assertAlmostEqual(station.initial_segment_arc_lengths_m.sum()/case[2][eid],
                                       1.,delta=1e-4)
                self.assertGreater(station.initial_segment_arc_lengths_m.sum(),L/2)

    def test_reference_tolerance_and_tensor_refinement_are_separate(self):
        case=frame()
        with self.assertRaisesRegex(ValueError,'explicit reference_tolerance_m'):
            solve(case,tol=None)
        coarse,medium,fine=[solve(case,n) for n in (2,4,8)]
        refined_geometry=solve(case,8,tol=1e-9)
        norm=np.linalg.norm(fine.first_piola_Pa)
        # Compare the full tensor, not just the loaded component; this
        # checks these fixed meshes only, not a universal tolerance.
        d0=np.linalg.norm(coarse.first_piola_Pa-fine.first_piola_Pa)
        d1=np.linalg.norm(medium.first_piola_Pa-fine.first_piola_Pa)
        self.assertGreater(d0,1e-4*norm)
        self.assertLess(d1,d0)
        self.assertLess(d1/norm,.05)
        self.assertGreater(sum(len(refined_geometry.edge_geometry[k].initial_segment_arc_lengths_m)
                               for k in case[2]),
                           sum(len(fine.edge_geometry[k].initial_segment_arc_lengths_m) for k in case[2]))
        self.assertLess(refined_geometry.periodic_translation_error_m,1e-11)
        self.assertLess(refined_geometry.periodic_rotation_error,1e-8)


if __name__=='__main__':
    unittest.main()
