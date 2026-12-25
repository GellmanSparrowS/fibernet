"""Generic stress-step periodic welded beam checks."""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.linalg import eigh
from scipy.sparse.linalg import expm_multiply
from fibernet.sim.fracture._beam import circular_properties,element_stiffness
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from fibernet.sim.homogenization import homogenize_periodic_creep_frame, homogenize_periodic_frame
from fibernet.core.material import Material
from test_periodic_viscoelastic_frame import geometry,solve,VOIGT,rings
from test_periodic_frame_homogenization import BASE,graph

def creep(g,sh,laws,t=(0.,.1,1.,4.,12.,20.,1e12),stress=(1.,0.,0.,0.,0.,0.),cell=np.eye(3),unit='m',**kw):
    return homogenize_periodic_creep_frame(g,cell,sh,length_unit=unit,
        viscoelastic_material=laws,times_s=t,stress_Pa=stress,**kw)
def law(E,r,terms):
    return LinearViscoelasticMaterial(E*r,tuple((E*f,t) for f,t in terms))

def direct_compliance(g,sh,laws,times):
    """Full physical 12DOF root + original viscous-state matrix exponential."""
    ids=sorted(g.nodes);lookup={k:i for i,k in enumerate(ids)};eids=sorted(g.edges)
    B=np.zeros((6*len(eids),6*len(ids)));G=np.zeros((6*len(eids),6))
    rows=[];fractions=[];tau=[]
    for i,e in enumerate(eids):
        edge=g.edges[e];delta=np.asarray(g.nodes[edge.node_j].position)-g.nodes[edge.node_i].position+sh[e]
        E=laws[e].instantaneous_spring_modulus
        K=element_stiffness(np.zeros(3),delta,circular_properties(edge.radius,E,.3),model="euler_bernoulli")
        lam,U=eigh(.5*(K+K.T));L=np.sqrt(lam[-6:])[:,None]*U[:,-6:].T
        ix=np.r_[6*lookup[edge.node_i]+np.arange(6),6*lookup[edge.node_j]+np.arange(6)]
        T=np.zeros((12,6));T[6:9]=np.einsum("aij,j->ia",VOIGT,delta)
        B[6*i:6*i+6,ix]=L;G[6*i:6*i+6]=L@T
        for branch,t in laws[e].branches:
            rows.extend(range(6*i,6*i+6));fractions.extend([branch/E]*6);tau.extend([t]*6)
    # Full-rank connected test geometry; eliminate three translations and
    # include six macro strain coordinates in the same equilibrium system.
    M=np.column_stack((B[:,3:],G))
    norm=np.linalg.norm(M,axis=0);A=M/norm
    K=A.T@A
    loads=np.zeros((M.shape[1],6));loads[-6:]=np.eye(6)
    initial=np.linalg.solve(K,loads/norm[:,None])/norm[:,None]
    S=M@initial
    P=A@np.linalg.solve(K,A.T)
    rows=np.asarray(rows,int);a=np.asarray(fractions);tau=np.asarray(tau)
    state=(np.eye(len(rows))-P[np.ix_(rows,rows)]*a[None,:])/tau[:,None]
    equilibrium=np.linalg.solve(state,S[rows]/tau[:,None])
    return np.array([initial[-6:]+S[rows].T@(a[:,None]*(equilibrium-expm_multiply(-t*state,equilibrium))) for t in times])


class PeriodicCreepTests(unittest.TestCase):
    def test_single_branch_analytic_and_rank(self):
        g,sh=rings(4,(0,))
        l=law(8e6,.25,[(.75,4.)]);times=np.array([0.,.1,1.,4.,12.,1e12])
        r=creep(g,sh,l,times)
        exact=(1-(1-.25)*np.exp(-times*.25/4))/(np.pi*.01**2*2e6)
        np.testing.assert_allclose(r.strain[:,0],exact,rtol=1e-11,atol=0)
        self.assertEqual(r.kinematic_stiffness_rank,1)
        np.testing.assert_allclose(r.admissible_stress_projector,np.diag([1,0,0,0,0,0]),atol=1e-12)
        for p in ((0,1,0,0,0,0),(1,.01,0,0,0,0)):
            with self.assertRaisesRegex(ValueError,'stress outside'):creep(g,sh,l,stress=p)
        for x in (r.strain,r.stress_Pa,r.creep_compliance_Pa_inverse,r.admissible_stress_projector):
            with self.assertRaises(ValueError):x.setflags(write=True)
    def test_full_complex(self):
        g,sh,axis=geometry(3,17)
        slow=law(8e6,.25,[(.35,.5),(.4,4.)]);fast=law(12e6,.55,[(.30,.04),(.15,.6)]);mid=law(10e6,.35,[(.25,.1),(.4,1.8)])
        laws={e:slow if axis[e]==0 else fast if axis[e]==1 else mid for e in g.edges}
        p=np.array([1,.6,-.3,.2,-.4,.1])
        r=creep(g,sh,laws,stress=p)
        self.assertEqual(r.kinematic_stiffness_rank,6)
        times=(0.,.1,1.,4.,12.,20.)
        oracle=direct_compliance(g,sh,laws,times)
        np.testing.assert_allclose(r.creep_compliance_Pa_inverse[:-1],oracle,rtol=1e-8,atol=1e-12)
        for s,n in zip(r.creep_compliance_Pa_inverse,r.creep_compliance_Pa_inverse[1:]):
            np.testing.assert_array_equal(s,s.T)
            self.assertGreaterEqual(np.linalg.eigvalsh(n-s)[0],-1e-12)
        np.testing.assert_allclose(r.strain,r.creep_compliance_Pa_inverse@p,rtol=1e-12)
        for modulus,observed in (
            (lambda l:l.instantaneous_spring_modulus,r.instantaneous_compliance_Pa_inverse),
            (lambda l:l.equilibrium_modulus,r.equilibrium_compliance_Pa_inverse)):
            static=homogenize_periodic_frame(g,np.eye(3),sh,length_unit='m',
                material_override={e:Material(youngs_modulus=modulus(l),poissons_ratio=.3) for e,l in laws.items()})
            np.testing.assert_allclose(observed,np.linalg.inv(static.stiffness),rtol=1e-8,atol=1e-12)
        np.testing.assert_array_equal(r.creep_compliance_Pa_inverse[0],r.instantaneous_compliance_Pa_inverse)
        np.testing.assert_allclose(r.creep_compliance_Pa_inverse[-1],r.equilibrium_compliance_Pa_inverse,rtol=1e-8,atol=1e-12)
    def test_scale_rotation_skew(self):
        g,sh,axis=geometry(2,29);l=law(8e6,.25,[(.35,.5),(.4,4.)])
        A=np.array([[1.,.23,.07],[.11,1.2,.17],[-.05,.13,.9]])
        raw=g.to_dict()
        for n in raw['nodes']:n['position']=(A@np.array(n['position'])).tolist()
        skew=StructureGraph.from_dict(raw);r=creep(skew,sh,l,cell=A)
        # Uniform scalar viscoelastic law: same retardation ratio across tensor.
        w=2.;c=solve(skew,sh,l,w,A).complex_stiffness_Pa
        expect=np.linalg.inv(c)*l.complex_modulus(w)/l.instantaneous_spring_modulus
        np.testing.assert_allclose(r.instantaneous_compliance_Pa_inverse,expect.real,rtol=1e-8,atol=1e-12)
        Q=Rotation.from_rotvec([.38,.83,-.49]).as_matrix()
        for n in raw['nodes']:n['position']=(1000*Q@np.array(n['position'])).tolist()
        for e in raw['edges']:e['radius']*=1000
        transformed=StructureGraph.from_dict(raw)
        q=creep(transformed,sh,l,cell=1000*Q@A,unit='mm')
        L=np.einsum('ki,akl,lj->aij',Q,VOIGT,Q)
        T=np.array([L[:,0,0],L[:,1,1],L[:,2,2],2*L[:,1,2],2*L[:,0,2],2*L[:,0,1]])
        # C_rot=T^T C T -> D_rot=T^-1 D T^-T.
        Ti=np.linalg.inv(T)
        np.testing.assert_allclose(q.creep_compliance_Pa_inverse,Ti@r.creep_compliance_Pa_inverse@Ti.T,rtol=1e-8,atol=1e-12)
        self.assertAlmostEqual(q.cell_measure_SI,np.linalg.det(A))
    def test_cap_and_admission(self):
        g,sh,_=geometry(3,17);l=law(8e6,.25,[(.15,.2),(.2,.5),(.4,4.)])
        with patch('fibernet.sim._periodic_frame.element_stiffness',side_effect=AssertionError('assembled')):
            with self.assertRaisesRegex(ValueError,'state limit'):creep(g,sh,l)
        g,sh=rings(4,(0,))
        for p in ([True,0,0,0,0,0],[float('nan'),0,0,0,0,0],[1,2],np.ma.array([1,0,0,0,0,0],mask=[1,0,0,0,0,0])):
            with self.assertRaises(ValueError):creep(g,sh,l,stress=p)
        e=LinearViscoelasticMaterial(1e7)
        r=creep(g,sh,e)
        np.testing.assert_array_equal(r.creep_compliance_Pa_inverse,np.broadcast_to(r.instantaneous_compliance_Pa_inverse,r.creep_compliance_Pa_inverse.shape))


    def test_uncertain_rank_and_no_winding(self):
        g,sh=rings(4,(0,1));raw=g.to_dict()
        for i,e in enumerate(raw["edges"]):
            if i>=4:e["radius"]=.001
        l=law(8e6,.25,[(.75,4.)])
        with self.assertRaisesRegex(ValueError,"uncertain periodic creep stress rank"):
            creep(StructureGraph.from_dict(raw),sh,l)
        # No winding: only zero stress is admitted; zero-compliance array
        # is not a statement of infinite stiffness.
        q=graph([[0,0,0],[.3,.1,.2]],[(0,1)])
        with self.assertRaisesRegex(ValueError,"stress outside"):
            creep(q,{},l)
        r=creep(q,{},l,stress=[0]*6)
        self.assertEqual(r.kinematic_stiffness_rank,0)
        np.testing.assert_array_equal(r.admissible_stress_projector,np.zeros((6,6)))
        np.testing.assert_array_equal(r.strain,np.zeros_like(r.strain))


    def test_stress_representability(self):
        l=law(8e6,.25,[(.75,4.)])
        q=graph([[0,0,0],[.3,.1,.2]],[(0,1)])
        # Extended precision availability differs across platforms. Where
        # representable, a nonzero raw value must not become a rank0 zero.
        with np.errstate(under="ignore"):
            extended=np.longdouble("1e-400")
        if extended!=0:
            with self.assertRaisesRegex(ValueError,"binary64 normal range"):
                creep(q,{},l,stress=[extended,0,0,0,0,0])
        np.testing.assert_array_equal(creep(q,{},l,stress=[0]*6).strain,0.)
        g,sh=rings(4,(0,))
        with self.assertRaisesRegex(ValueError,"binary64 normal range"):
            creep(g,sh,l,stress=[np.nextafter(0.,1.),0,0,0,0,0])
        # Normal inputs can still underflow the nonzero quadratic response
        # or overflow it (despite finite strains).
        for amplitude in (1e-200,1e200):
            with self.assertRaisesRegex(ValueError,"quadratic response"):
                creep(g,sh,l,stress=[amplitude,0,0,0,0,0])
        reference=creep(g,sh,l)
        for amplitude in (1e-120,1e120):
            r=creep(g,sh,l,stress=[amplitude,0,0,0,0,0])
            np.testing.assert_array_equal(r.creep_compliance_Pa_inverse,reference.creep_compliance_Pa_inverse)
            np.testing.assert_allclose(r.strain/amplitude,reference.strain,rtol=1e-12,atol=0)
