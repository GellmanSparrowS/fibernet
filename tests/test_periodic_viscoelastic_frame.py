"""Synthetic checks of the shared periodic welded-beam harmonic owner."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from fibernet.sim.fracture._beam import circular_properties,element_stiffness
from fibernet.sim.homogenization import homogenize_periodic_frame,homogenize_periodic_viscoelastic_frame
from test_periodic_frame_homogenization import rings,graph,BASE,VOIGT

FAST=LinearViscoelasticMaterial(2e6,((8e6,.1),))
SLOW=LinearViscoelasticMaterial(2e6,((8e6,2.),))


def geometry(n,seed=17):
    rng=np.random.default_rng(seed)
    lattice=np.indices((n,n,n)).reshape(3,-1).T
    points=(lattice+rng.uniform(-.16,.16,lattice.shape))/n
    index=np.arange(len(lattice)).reshape((n,)*3)
    edges=[];shifts={};axis={};radii=[]
    for i,p in enumerate(lattice):
        for a,step in enumerate(([1,0,0],[0,1,0],[0,0,1],[1,1,0])):
            q=p+step;j=index[tuple(q%n)];eid=BASE+1000+len(edges)
            sh=q//n;L=np.linalg.norm(points[j]-points[i]+sh)
            radii.append(.032/n*np.sqrt((1/n)/L))
            edges.append((i,j));shifts[eid]=tuple(sh);axis[eid]=a
    g=graph(points,edges)
    raw=g.to_dict()
    for e,r in zip(raw['edges'],radii):e['radius']=float(r)
    return StructureGraph.from_dict(raw),shifts,axis


def solve(g,sh,laws,w,cell=np.eye(3),**kw):
    return homogenize_periodic_viscoelastic_frame(g,cell,sh,length_unit='m',
        viscoelastic_material=laws,angular_frequency_rad_per_s=w,**kw)


def full_oracle(g,sh,laws,w):
    """Independent full 12DOF complex assembly, no owner compatibility trace."""
    ids=sorted(g.nodes);row={k:i for i,k in enumerate(ids)};n=6*len(ids)
    K=np.zeros((n,n),complex);F=np.zeros((n,6),complex);H=np.zeros((6,6),complex)
    for eid,e in g.edges.items():
        delta=np.asarray(g.nodes[e.node_j].position)-g.nodes[e.node_i].position+sh[eid]
        z=laws[eid].complex_modulus(w)
        sec=circular_properties(e.radius,1e7,.3)
        ke=element_stiffness(np.zeros(3),delta,sec,model='euler_bernoulli')*(z/1e7)
        ix=np.r_[6*row[e.node_i]+np.arange(6),6*row[e.node_j]+np.arange(6)]
        T=np.zeros((12,6));T[6:9]=np.einsum('aij,j->ia',VOIGT,delta)
        K[np.ix_(ix,ix)]+=ke;F[ix]+=ke@T;H+=T.T@ke@T
    X=np.zeros((n,6),complex);X[3:]=np.linalg.solve(K[3:,3:],-F[3:])
    return H+F.T@X


class PeriodicViscoelasticTests(unittest.TestCase):
    def test_whole_tensor_uniform_and_zero(self):
        g,sh,axis=geometry(3)
        for w in (0.,2.):
            r=solve(g,sh,FAST,w)
            static=homogenize_periodic_frame(g,np.eye(3),sh,length_unit='m',
                material_override=Material(youngs_modulus=2e6,poissons_ratio=.3))
            np.testing.assert_allclose(r.complex_stiffness_Pa,
                static.stiffness*FAST.complex_modulus(w)/2e6,rtol=1e-9,atol=1e-10)
            if w==0:np.testing.assert_array_equal(r.loss_stiffness_Pa,np.zeros((6,6)))
            for a in (r.complex_stiffness_Pa,r.storage_stiffness_Pa,r.loss_stiffness_Pa):
                with self.assertRaises(ValueError):a.setflags(write=True)
        # A purely elastic law stays exactly lossless at positive frequency;
        # the material model's supported nonzero-frequency Maxwell law is
        # admitted when it has positive resolved storage.
        elastic=solve(g,sh,LinearViscoelasticMaterial(2e6),2.)
        np.testing.assert_array_equal(elastic.loss_stiffness_Pa,np.zeros((6,6)))
        maxwell=solve(g,sh,LinearViscoelasticMaterial.maxwell(1e7,1e7),2.)
        self.assertGreater(np.linalg.eigvalsh(maxwell.loss_stiffness_Pa)[0],0.)
        mixed={e:FAST if axis[e]==0 else LinearViscoelasticMaterial(2e6) for e in g.edges}
        r=solve(g,sh,mixed,2.)
        self.assertGreaterEqual(np.min(np.linalg.eigvalsh(r.loss_stiffness_Pa)),-r.loss_roundoff_indicator_Pa)

    def test_full_six_direction_layout_and_rotation(self):
        g,sh,axis=geometry(3)
        Q=Rotation.from_rotvec([.38,.83,-.49]).as_matrix()
        raw=g.to_dict()
        for node in raw['nodes']:node['position']=(Q@np.asarray(node['position'])).tolist()
        raw['edges'].reverse()
        rotated=StructureGraph.from_dict(raw)
        transformed=np.einsum('ki,akl,lj->aij',Q,VOIGT,Q)
        T=np.array([transformed[:,0,0],transformed[:,1,1],transformed[:,2,2],2*transformed[:,1,2],2*transformed[:,0,2],2*transformed[:,0,1]])
        loss=np.zeros((2,2))
        for k,w in enumerate((.5,10.)):
            for a in (0,1):
                laws={e:SLOW if axis[e]==a else FAST for e in reversed(sorted(g.edges))}
                r=solve(g,sh,laws,w)
                ref=full_oracle(g,sh,laws,w)
                np.testing.assert_allclose(r.complex_stiffness_Pa,ref,rtol=1e-8,atol=1e-9)
                s=solve(rotated,sh,laws,w,Q)
                np.testing.assert_allclose(s.complex_stiffness_Pa,T.T@r.complex_stiffness_Pa@T,rtol=1e-8,atol=1e-8)
                self.assertEqual(r.kinematic_stiffness_rank,6)
                self.assertGreater(np.linalg.eigvalsh(r.loss_stiffness_Pa)[0],0.)
                self.assertLess(max(r.equilibrium_force_relative,r.equilibrium_moment_relative,r.energy_consistency_relative),1e-8)
                loss[k,a]=r.loss_stiffness_Pa[0,0]
        self.assertGreater(loss[0,0],loss[0,1])
        self.assertLess(loss[1,0],loss[1,1])

    def test_rank_and_nonwinding(self):
        g,sh=rings(4,(0,))
        r=solve(g,sh,FAST,2.)
        self.assertEqual(r.kinematic_stiffness_rank,1)
        self.assertGreater(r.storage_stiffness_Pa[0,0],0.)
        np.testing.assert_allclose(r.storage_stiffness_Pa[1:,:],0.,atol=1e-9)
        non=solve(graph([(0.,0.,0.),(.2,0.,0.)],[(0,1)]),{},FAST,2.)
        self.assertEqual(non.ignored_nonwinding_components,1)
        self.assertEqual(non.kinematic_stiffness_rank,0)
        np.testing.assert_array_equal(non.complex_stiffness_Pa,np.zeros((6,6)))
        # A valid very stiff isolated member must not alter the conducting
        # (winding) mechanical subproblem or its contrast admission.
        raw=g.to_dict();raw['nodes'] += [dict(id=BASE+4,position=[.1,.5,.1]),
                                      dict(id=BASE+5,position=[.3,.5,.1])]
        raw['edges'] += [dict(id=BASE+1004,node_i=BASE+4,node_j=BASE+5,radius=.01)]
        raw.pop('next_node_id',None);raw.pop('next_edge_id',None)
        mixed=StructureGraph.from_dict(raw)
        laws={e:FAST for e in g.edges};laws[BASE+1004]=LinearViscoelasticMaterial(1e13)
        m=solve(mixed,sh,laws,2.)
        self.assertEqual(m.ignored_nonwinding_components,1)
        np.testing.assert_array_equal(m.complex_stiffness_Pa,r.complex_stiffness_Pa)


    def test_uniform_timoshenko_auxetic_poisson(self):
        g,sh,_=geometry(3,39)
        w=3.2;nu=-.2
        r=solve(g,sh,SLOW,w,poissons_ratio=nu,beam_model="timoshenko")
        static=homogenize_periodic_frame(g,np.eye(3),sh,length_unit="m",
            material_override=Material(youngs_modulus=2e6,poissons_ratio=nu),
            beam_model="timoshenko")
        np.testing.assert_allclose(r.complex_stiffness_Pa,
            static.stiffness*SLOW.complex_modulus(w)/2e6,rtol=1e-8,atol=1e-9)
        self.assertEqual(r.kinematic_stiffness_rank,6)
        self.assertLess(max(r.equilibrium_force_relative,r.equilibrium_moment_relative,
                            r.energy_consistency_relative),1e-8)

    def test_skew_disconnected_elastic_and_viscoelastic_rings(self):
        A=np.array([[1.,.23,.07],[.11,1.2,.17],[-.05,.13,.9]])
        pts=[];edges=[];shifts={}
        laws={}
        elastic=LinearViscoelasticMaterial(3e6)
        for axis,origin,law in ((0,np.array([.0,.1,.2]),elastic),
                                (1,np.array([.35,.0,.67]),SLOW)):
            root=len(pts);step=np.eye(3)[axis]
            pts.extend([A@(origin+step*k/3) for k in range(3)])
            for k in range(3):
                eid=BASE+1000+len(edges)
                edges.append((root+k,root+(k+1)%3))
                shifts[eid]=tuple(step.astype(int)) if k==2 else (0,0,0)
                laws[eid]=law
        r=solve(graph(pts,edges),shifts,laws,2.,A)
        # Independent axial-ring formula. Each ring has one winding strain
        # restriction even in a skew cell, transverse modes are rigid.
        expected=np.zeros((6,6),complex)
        for axis,law in ((0,elastic),(1,SLOW)):
            v=A[:,axis];length=np.linalg.norm(v);x,y,z=v/length
            q=np.array([x*x,y*y,z*z,y*z,x*z,x*y])
            expected+=law.complex_modulus(2.)*np.pi*.01**2*length/np.linalg.det(A)*np.outer(q,q)
        np.testing.assert_allclose(r.complex_stiffness_Pa,expected,rtol=1e-8,atol=1e-10)
        self.assertEqual(r.kinematic_stiffness_rank,2)
        self.assertEqual(np.count_nonzero(np.linalg.eigvalsh(r.storage_stiffness_Pa)>
                                         r.storage_roundoff_indicator_Pa),2)
        self.assertEqual(np.count_nonzero(np.linalg.eigvalsh(r.loss_stiffness_Pa)>
                                         r.loss_roundoff_indicator_Pa),1)

    def test_admission_and_weak_mode(self):
        g,sh,axis=geometry(3)
        law={e:FAST for e in g.edges}
        for m,w in (({},1.),(dict(law,**{})|{True:FAST},1.),
                    (LinearViscoelasticMaterial.maxwell(1e7,1e7),0.),
                    (FAST,-1.),(FAST,np.nan),(FAST,True),(FAST,1e-16),
                    (LinearViscoelasticMaterial(1.),1.)):
            with self.subTest(w=w),self.assertRaises((TypeError,ValueError)):
                solve(g,sh,m,w)
        huge=law.copy();huge[next(iter(huge))]=LinearViscoelasticMaterial(1e13)
        with self.assertRaisesRegex(ValueError,'contrast'):
            solve(g,sh,huge,1.)
        with self.assertRaises(ValueError):
            solve(g,sh,FAST,1.,poissons_ratio=.5)
        q,si=rings(4)
        raw=q.to_dict()
        for i,e in enumerate(raw['edges']):
            if i>=4:e['radius']=3e-6
        with self.assertRaisesRegex(ValueError,'unresolved|ill-conditioned'):
            solve(StructureGraph.from_dict(raw),si,FAST,2.)


if __name__=='__main__':unittest.main()
