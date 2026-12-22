"""Microfluctuation recovery from an existing periodic welded-frame solve."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from fibernet.sim.homogenization import homogenize_periodic_frame, PeriodicFrameHomogenization
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.fem import BeamFrameFEM
from test_periodic_frame_homogenization import coupled, graph, rings, VOIGT, BASE


def direct(g, sh, materials, cell, scale):
    """Full 12-DOF matrix oracle; fix only the root translation."""
    ids = sorted(g.nodes)
    row = {k: i for i, k in enumerate(ids)}
    K = np.zeros((6*len(ids),)*2)
    F = np.zeros((6*len(ids),6))
    A = np.zeros((6,6))
    for k,e in g.edges.items():
        d = scale*(g.nodes[e.node_j].position-g.nodes[e.node_i].position+cell@sh[k])
        m = materials[k]
        T = BeamFrameFEM(m.youngs_modulus,m.poissons_ratio)._assemble_3d_physical_stiffness(
            np.array([[0],[1]]),np.array([[0.,0.,0.],d]),[e.radius*scale],None,[0],12).toarray()
        macro = np.zeros((12,6))
        macro[6:9] = np.einsum('aij,j->ia',VOIGT,d)
        ix = np.r_[6*row[e.node_i]+np.arange(6),6*row[e.node_j]+np.arange(6)]
        K[np.ix_(ix,ix)] += T
        F[ix] += T@macro
        A += macro.T@T@macro
    W = np.zeros_like(F)
    W[3:] = np.linalg.solve(K[3:,3:],-F[3:])
    return W.reshape(len(ids),6,6),(A+F.T@W)/(np.linalg.det(cell)*scale**3)


class MicroResponse(unittest.TestCase):
    def test_dense_oracle_units_images_rotation_and_thermal(self):
        g, sh, ma = coupled()
        base = homogenize_periodic_frame(g,[1,1,1],sh,length_unit='m',material_override=ma)
        self.assertEqual(base.node_ids,tuple(sorted(g.nodes)))
        self.assertEqual(base.translation_fluctuation_m.shape,(len(g.nodes),3,6))
        self.assertGreater(np.max(abs(base.translation_fluctuation_m)),.01)
        self.assertGreater(np.max(abs(base.rotation_response_rad)),.01)
        W,C=direct(g,sh,ma,np.eye(3),1.)
        np.testing.assert_allclose(base.translation_fluctuation_m,W[:,:3],rtol=2e-8,atol=1e-10)
        np.testing.assert_allclose(base.rotation_response_rad,W[:,3:],rtol=2e-8,atol=1e-10)
        np.testing.assert_allclose(base.stiffness,C,rtol=2e-8,atol=1e-7)
        with self.assertRaises(ValueError):base.translation_fluctuation_m.setflags(write=True)
        with self.assertRaises(ValueError):base.rotation_response_rad.setflags(write=True)
        rot = Rotation.from_rotvec([.45,.8,-.3]).as_matrix()
        rng=np.random.default_rng(82)
        lift={k:rng.integers(-2,3,3) for k in g.nodes}
        raw=g.to_dict()
        raw['nodes']=list(reversed(raw['nodes']))
        raw['edges']=list(reversed(raw['edges']))
        for d in raw['nodes']:
            d['position']=(1000*(rot@(np.array(d['position'])+lift[d['id']])+[.1,-.2,.3])).tolist()
        for d in raw['edges']:d['radius']*=1000
        images={k:np.asarray(sh[k])+lift[e.node_i]-lift[e.node_j] for k,e in g.edges.items()}
        transformed=homogenize_periodic_frame(StructureGraph.from_dict(raw),1000*rot,images,length_unit='mm',material_override=ma)
        tb=np.einsum('ki,akl,lj->aij',rot,VOIGT,rot)
        T=np.array([tb[:,0,0],tb[:,1,1],tb[:,2,2],2*tb[:,1,2],2*tb[:,0,2],2*tb[:,0,1]])
        for field in ('translation_fluctuation_m','rotation_response_rad'):
            np.testing.assert_allclose(getattr(transformed,field),rot@getattr(base,field)@T,rtol=2e-8,atol=1e-10)
        thermal=homogenize_periodic_frame(g,[1,1,1],sh,length_unit='m',material_override=ma,
            thermal_expansion_per_K_by_edge_id={i:(1+j)*1e-5 for j,i in enumerate(sh)})
        np.testing.assert_array_equal(base.translation_fluctuation_m,thermal.mechanical.translation_fluctuation_m)
        np.testing.assert_array_equal(base.rotation_response_rad,thermal.mechanical.rotation_response_rad)
    def test_nonunique_guard_and_legacy_constructor(self):
        for dirs in ((0,),(0,1),(0,1,2)):
            g,sh=rings(4,dirs)
            r=homogenize_periodic_frame(g,[1,1,1],sh,length_unit='m')
            self.assertEqual(r.translation_fluctuation_m is None,len(dirs)==1)
        g,sh=rings(4)
        raw=g.to_dict()
        raw['nodes'] += [dict(id=BASE+100,position=[.31,.33,.39]),dict(id=BASE+101,position=[.61,.33,.39])]
        raw['edges'] += [dict(id=BASE+2000,node_i=BASE+100,node_j=BASE+101,radius=.01)]
        raw['next_node_id']=BASE+102; raw['next_edge_id']=BASE+2001
        r=homogenize_periodic_frame(StructureGraph.from_dict(raw),[1,1,1],sh,length_unit='m')
        self.assertEqual(r.node_ids,())
        self.assertIsNone(r.translation_fluctuation_m)
        self.assertIsNone(r.rotation_response_rad)
        z=np.zeros((6,6))
        legacy=PeriodicFrameHomogenization(z,z,z,tuple('abcdef'),'Pa',1.,0.,0.,0.,0.,0.,0,0,'euler_bernoulli',6)
        self.assertIsNone(legacy.translation_fluctuation_m)


if __name__=='__main__': unittest.main()
