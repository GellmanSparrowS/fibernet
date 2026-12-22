# SPDX-License-Identifier: MIT
"""Check native screw-pose results with analytical and curved controls."""
import importlib.util
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.geometrically_exact import (
    GeometricallyExactEdgeGeometry, solve_geometrically_exact_frame_3d,
)

G_N, G_W = np.polynomial.legendre.leggauss(12)


def _screw_velocity(a, b, R, S):
    # Numerically integrate exp(s log(R^T S)) instead of using solver's
    # closed left-Jacobian formula. The speed is then constant on a segment.
    r = Rotation.from_matrix(R.T @ S).as_rotvec()
    J = np.einsum("i,ijk->jk", .5*G_W,
         Rotation.from_rotvec(.5*(G_N+1)[:,None]*r).as_matrix())
    return R @ np.linalg.solve(J, R.T @ (b-a))


class LegacyConstructor(unittest.TestCase):
    def test_old_five_arg_constructor(self):
        arr=np.zeros(3)
        value=GeometricallyExactEdgeGeometry(arr,arr,arr,0.,0.)
        self.assertIsNone(value.station_director_matrices)


@unittest.skipUnless(importlib.util.find_spec("exudyn"), "optional native Exudyn")
class StationDirectors(unittest.TestCase):
    def check_geometry(self,out,eid):
        geo=out.edge_geometry[eid]
        Q=geo.station_director_matrices
        x=geo.centerline_nodes_relative_m
        self.assertEqual(Q.shape,(len(x),3,3))
        np.testing.assert_allclose(np.swapaxes(Q,1,2)@Q,np.broadcast_to(np.eye(3),Q.shape),atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(Q),np.ones(len(Q)),atol=1e-12)
        with self.assertRaises(ValueError):
            Q.setflags(write=True)
        w=np.array([_screw_velocity(a,b,R,S)for a,b,R,S in zip(x[:-1],x[1:],Q[:-1],Q[1:])])
        np.testing.assert_allclose(np.linalg.norm(w,axis=1),geo.deformed_segment_arc_lengths_m,rtol=2e-12)
        return x+out.geometry_origin_m,Q,w

    def test_bending_absolute_pose_distinct_from_node_rotation(self):
        l=.01;r=4e-5;E=1e9;theta=.61; n=5
        q=Rotation.from_rotvec([.31,-.21,.38]).as_matrix()
        for base,rot,reverse in ((10,np.eye(3),False),(2**54+18,q,True)):
            k=base+90;g=StructureGraph.from_dict(dict(dimension=3,
                nodes=[dict(id=base,position=[0.,0.,0.]),dict(id=base+1,position=(rot@[l,0,0]).tolist())],
                edges=[dict(id=k,node_i=base+int(reverse),node_j=base+int(not reverse),radius=r)]))
            out=solve_geometrically_exact_frame_3d(g,length_unit="m",fixed_node_ids=[base],
                moments_by_id={base+1:rot@[0,0,E*np.pi*r**4*theta/(4*l)]},
                subdivisions=n,load_steps=20,material_override=Material(youngs_modulus=E))
            x,Q,_=self.check_geometry(out,k)
            s=np.linspace(0,1,n+1)
            expected=(np.c_[np.cos(theta*s),np.sin(theta*s),np.zeros(len(s))] @ rot.T)
            if reverse:
                np.testing.assert_allclose(Q[:, :, 0],-expected[::-1],atol=2e-7)
            else:
                np.testing.assert_allclose(Q[:, :, 0],expected,atol=2e-7)
            self.assertLess(np.linalg.norm(out.node_rotation_matrices[0]-np.eye(3)),1e-12)
            if reverse:
                self.assertGreater(np.linalg.norm(Q[-1]-out.node_rotation_matrices[0]),.1)
            j=0 if reverse else -1
            np.testing.assert_allclose(x[j],np.array(g.nodes[base+1].position)+out.displacements_m[1],atol=5e-13)

    def test_spatial_curved_rigid_covariance_and_reversal(self):
        base=2**54+300; eid=base+20
        points=np.array([[0,0,0],[.002,.00046,-.00021],[.005,.00088,.0003],
                         [.008,.00038,.00045],[.01,0,0]])
        q=Rotation.from_rotvec([.21,-.15,.25]).as_matrix(); o=np.array([.04,.02,-.03])
        def calc(rot, origin, reverse):
            xx=points@rot.T+origin
            g=StructureGraph.from_dict(dict(dimension=3,
                nodes=[dict(id=base,position=xx[0].tolist()),dict(id=base+1,position=xx[-1].tolist())],
                edges=[dict(id=eid,node_i=base+int(reverse),node_j=base+int(not reverse),radius=4e-5,
                            internal_points=(xx[-2:0:-1] if reverse else xx[1:-1]).tolist())]))
            out=solve_geometrically_exact_frame_3d(g,length_unit="m",fixed_node_ids=[base],
                forces_by_id={base+1:rot@np.array([1e-8,-2e-8,4e-8])},
                subdivisions=1,load_steps=16,reference_tolerance_m=3e-6,
                material_override=Material(youngs_modulus=1e9))
            return self.check_geometry(out,eid)
        a,A,u=calc(np.eye(3),np.zeros(3),False)
        b,B,v=calc(q,o,True)
        np.testing.assert_allclose(b[::-1],a@q.T+o,atol=8e-11)
        # Physical screw tangents reverse, independently of arbitrary
        # right-handed cross-section frame gauge.
        terminal=np.einsum("ijk,ik->ij",A[1:]@np.swapaxes(A[:-1],1,2),u)
        np.testing.assert_allclose(v[::-1],-terminal@q.T,atol=8e-10,rtol=1e-6)
