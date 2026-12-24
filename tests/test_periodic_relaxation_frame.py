"""Independent physical and analytic time-domain periodic controls."""
import unittest
import numpy as np
from scipy.linalg import eigh,qr
from scipy.sparse.linalg import expm_multiply
from fibernet.core.material import Material
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.fracture._beam import circular_properties,element_stiffness
from fibernet.sim.homogenization import homogenize_periodic_frame,homogenize_periodic_relaxation_frame
from test_periodic_viscoelastic_frame import geometry,FAST,SLOW
from test_periodic_frame_homogenization import graph,rings,BASE,VOIGT


def relax(g,sh,law,times,**kw):
    return homogenize_periodic_relaxation_frame(g,np.eye(3),sh,length_unit='m',
        viscoelastic_material=law,times_s=times,**kw)


def independent_step(g,sh,laws,times):
    ids=sorted(g.nodes);row={e:i for i,e in enumerate(ids)};eids=sorted(g.edges)
    B=np.zeros((6*len(eids),6*len(ids)));G=np.zeros((6*len(eids),6))
    for i,e in enumerate(eids):
        edge=g.edges[e];delta=np.asarray(g.nodes[edge.node_j].position)-g.nodes[edge.node_i].position+sh[e]
        K=element_stiffness(np.zeros(3),delta,circular_properties(edge.radius,laws[e].instantaneous_spring_modulus,.3),model='euler_bernoulli')
        lam,U=eigh(.5*(K+K.T));L=np.sqrt(lam[-6:])[:,None]*U[:,-6:].T
        ix=np.r_[6*row[edge.node_i]+np.arange(6),6*row[edge.node_j]+np.arange(6)]
        T=np.zeros((12,6));T[6:9]=np.einsum('aij,j->ia',VOIGT,delta)
        B[6*i:6*i+6,ix]=L;G[6*i:6*i+6]=L@T
    Q,_=qr(B[:,3:]/np.linalg.norm(B[:,3:],axis=0),mode='economic')
    P=Q@Q.T;R0=G-P@G
    state_row=[];a=[];tau=[]
    for i,e in enumerate(eids):
        for branch,t in laws[e].branches:
            state_row.extend(range(6*i,6*i+6))
            a.extend([branch/laws[e].instantaneous_spring_modulus]*6);tau.extend([t]*6)
    state_row=np.asarray(state_row,dtype=int);a=np.asarray(a);tau=np.asarray(tau)
    C0=R0.T@R0
    if not len(a):return np.repeat(C0[None],len(times),axis=0)
    Pstate=P[np.ix_(state_row,state_row)];Rstate=R0[state_row]
    M=(np.eye(len(a))-Pstate*a[None,:])/tau[:,None]
    v0=np.linalg.solve(M,Rstate/tau[:,None])
    return np.array([C0-Rstate.T@(a[:,None]*(v0-expm_multiply(-t*M,v0))) for t in times])


class PeriodicRelaxationTests(unittest.TestCase):
    def test_uniform_and_exact_endpoints(self):
        g,sh,_=geometry(3)
        times=[0.,.1,1.,10.,1e12]
        r=relax(g,sh,SLOW,times)
        ref=homogenize_periodic_frame(g,np.eye(3),sh,length_unit='m',
            material_override=Material(youngs_modulus=1e7,poissons_ratio=.3))
        target=ref.stiffness[None]*(.2+.8*np.exp(-np.asarray(times)/2.))[:,None,None]
        np.testing.assert_allclose(r.relaxation_stiffness_Pa,target,rtol=1e-8,atol=1e-9)
        np.testing.assert_array_equal(r.relaxation_stiffness_Pa[0],r.instantaneous_stiffness_Pa)
        np.testing.assert_array_equal(r.relaxation_stiffness_Pa[-1],r.equilibrium_stiffness_Pa)
        for a in (r.times_s,r.relaxation_stiffness_Pa,r.instantaneous_stiffness_Pa,r.equilibrium_stiffness_Pa):
            with self.assertRaises(ValueError):a.setflags(write=True)

    def test_heterogeneous_series_exact(self):
        g,sh=rings(4,(0,))
        E1,r1,t1=6e6,.15,2.5
        E2,r2,t2=14e6,.65,.08
        laws={k:LinearViscoelasticMaterial(E*r,((E*(1-r),t),)) for i,k in enumerate(sorted(g.edges))
                for E,r,t in [(E1,r1,t1) if i%2==0 else (E2,r2,t2)]}
        times=[0.,.1,1.,2.5,5.,20.,1e12]
        a,b=1/t1,1/t2
        numerator=2*E1*E2*np.poly1d([1.,r1*a])*np.poly1d([1.,r2*b])
        denominator=E1*np.poly1d([1.,r1*a])*np.poly1d([1.,b])+E2*np.poly1d([1.,r2*b])*np.poly1d([1.,a])
        lam=-np.roots(denominator)
        weights=-np.array([numerator(-v)/denominator.deriv()(-v) for v in lam])/lam
        target=np.pi*.01**2*(numerator(0)/denominator(0)+np.exp(-np.asarray(times)[:,None]*lam)@weights)
        out=relax(g,sh,laws,times)
        np.testing.assert_allclose(out.relaxation_stiffness_Pa[:,0,0],target,rtol=1e-8,atol=1e-8)
        self.assertEqual(out.kinematic_stiffness_rank,1)
        np.testing.assert_allclose(out.relaxation_stiffness_Pa[:,1:,:],0.,atol=1e-8)

    def test_heterogeneous_full_tensor_direct_transient(self):
        g,sh,axis=geometry(3,29)
        params={e:(6e6,.15,2.5) if axis[e]==0 else (14e6,.65,.08) if axis[e]==1 else (9e6,.35,.5)
                for e in g.edges}
        laws={e:LinearViscoelasticMaterial(E*r,((E*(1-r),tau),)) for e,(E,r,tau) in params.items()}
        times=[0.,.1,1.,2.5,5.,20.]
        r=relax(g,sh,laws,times)
        ref=independent_step(g,sh,laws,times)
        np.testing.assert_allclose(r.relaxation_stiffness_Pa,ref,rtol=1e-8,atol=1e-8)
        for curr,nxt in zip(r.relaxation_stiffness_Pa,r.relaxation_stiffness_Pa[1:]):
            np.testing.assert_array_equal(curr,curr.T)
            self.assertGreater(np.linalg.eigvalsh(curr)[0],0.)
            self.assertGreaterEqual(np.linalg.eigvalsh(curr-nxt)[0],-1e-8)
        self.assertLess(max(r.equilibrium_force_relative,r.equilibrium_moment_relative,
                            r.energy_consistency_relative),1e-8)

    def test_units_and_ignored_material_and_mixed_relaxation(self):
        g,sh=rings(4,(0,))
        raw=g.to_dict()
        for n in raw["nodes"]:n["position"]=(1000*np.asarray(n["position"])).tolist()
        for e in raw["edges"]:e["radius"]*=1000
        times=[0.,.5,7.]
        r=relax(g,sh,FAST,times)
        mm=homogenize_periodic_relaxation_frame(StructureGraph.from_dict(raw),[1000]*3,sh,
            length_unit="mm",viscoelastic_material=FAST,times_s=times)
        np.testing.assert_allclose(r.relaxation_stiffness_Pa,mm.relaxation_stiffness_Pa,rtol=1e-8,atol=1e-8)
        raw=g.to_dict()
        raw["nodes"] += [dict(id=BASE+4,position=[.1,.5,.1]),dict(id=BASE+5,position=[.3,.5,.1])]
        raw["edges"] += [dict(id=BASE+1004,node_i=BASE+4,node_j=BASE+5,radius=.01)]
        raw.pop("next_node_id",None);raw.pop("next_edge_id",None)
        mixed=StructureGraph.from_dict(raw)
        laws={e:FAST for e in g.edges};laws[BASE+1004]=LinearViscoelasticMaterial(1e13)
        m=relax(mixed,sh,laws,times)
        self.assertEqual(m.ignored_nonwinding_components,1)
        np.testing.assert_array_equal(r.relaxation_stiffness_Pa,m.relaxation_stiffness_Pa)
        # Elastic members have no internal branch state but enter the same
        # static geometry. The rank-one active loop still relaxes.
        el=LinearViscoelasticMaterial(2e6)
        active={e:el if i%2 else FAST for i,e in enumerate(sorted(g.edges))}
        r=relax(g,sh,active,[0.,1.,20.])
        self.assertGreater(r.relaxation_stiffness_Pa[0,0,0],r.relaxation_stiffness_Pa[-1,0,0])
        # A branch on an attached free pendant can be physically invisible
        # in the effective tensor. The bounded spectral reference rejects
        # unresolved nonzero local relaxation, rather than clamping a weak
        # decrement to zero. The elastic winding backbone remains valid.
        pendant=g.to_dict()
        pendant["nodes"].append(dict(id=BASE+4,position=[.1,.25,.1]))
        pendant["edges"].append(dict(id=BASE+1004,node_i=BASE,node_j=BASE+4,radius=.01))
        pendant.pop("next_node_id",None);pendant.pop("next_edge_id",None)
        laws={e:el for e in g.edges};laws[BASE+1004]=FAST
        with self.assertRaisesRegex(ValueError,"unresolved relaxation decrement"):
            relax(StructureGraph.from_dict(pendant),sh,laws,[0.,1.])

    def test_three_branch_series_analytic_time_spectrum(self):
        slow=LinearViscoelasticMaterial(.9e6,((1.2e6,.1),(1.5e6,1.2),(2.4e6,2.5)))
        fast=LinearViscoelasticMaterial(9.1e6,((2.1e6,.03),(1.4e6,.12),(1.4e6,.6)))
        def rational(law):
            denominator=np.poly1d([1.])
            for _,tau in law.branches:denominator*=np.poly1d([1.,1/tau])
            numerator=law.equilibrium_modulus*denominator
            for i,(eb,tau) in enumerate(law.branches):
                p=np.poly1d([1.])
                for j,(_,t) in enumerate(law.branches):
                    if i!=j:p*=np.poly1d([1.,1/t])
                numerator+=eb*np.poly1d([1.,0.])*p
            return numerator,denominator
        N1,D1=rational(slow);N2,D2=rational(fast)
        numerator=2*N1*N2;denominator=N1*D2+N2*D1
        rates=-np.roots(denominator)
        self.assertLess(max(abs(rates.imag)),1e-9)
        rates=rates.real
        weights=-np.array([numerator(-l)/denominator.deriv()(-l) for l in rates])/rates
        self.assertGreater(min(weights),0.)
        g,sh=rings(4,(0,))
        laws={e:slow if i%2==0 else fast for i,e in enumerate(sorted(g.edges))}
        times=[0.,.1,.5,2.,10.,1e12]
        target=np.pi*.01**2*(numerator(0)/denominator(0)+np.exp(-np.asarray(times)[:,None]*rates)@weights)
        out=relax(g,sh,laws,times)
        np.testing.assert_allclose(out.relaxation_stiffness_Pa[:,0,0],target,rtol=1e-8,atol=1e-8)

    def test_true_multibranch_and_preassembly_state_cap(self):
        from unittest.mock import patch
        slow2=LinearViscoelasticMaterial(2e6,((2.8e6,.5),(3.2e6,4.)))
        fast2=LinearViscoelasticMaterial(6.6e6,((3.6e6,.04),(1.8e6,.6)))
        slow3=LinearViscoelasticMaterial(.9e6,((1.2e6,.1),(1.5e6,1.2),(2.4e6,2.5)))
        fast3=LinearViscoelasticMaterial(9.1e6,((2.1e6,.03),(1.4e6,.12),(1.4e6,.6)))
        times=[0.,.1,2.,10.]
        for n,slow,fast in ((3,slow2,fast2),(2,slow3,fast3)):
            with self.subTest(n=n):
                g,sh,axis=geometry(n,17)
                laws={e:slow if axis[e]==0 else fast for e in g.edges}
                r=relax(g,sh,laws,times)
                ref=independent_step(g,sh,laws,times)
                np.testing.assert_allclose(r.relaxation_stiffness_Pa,ref,rtol=1e-8,atol=1e-8)
                self.assertLess(max(r.equilibrium_force_relative,r.equilibrium_moment_relative,
                                    r.energy_consistency_relative),1e-8)
                np.testing.assert_array_equal(r.relaxation_stiffness_Pa[0],r.instantaneous_stiffness_Pa)
        g,sh,_=geometry(3)
        # 108 edges ×3 branches ×6 coordinates =1944 states. Reject
        # before even building local beam operators.
        with patch("fibernet.sim._periodic_frame.element_stiffness",side_effect=AssertionError("assembled before cap")):
            with self.assertRaisesRegex(ValueError,"active branch state limit"):
                relax(g,sh,slow3,[0.,1.])
        # State bound applies only to winding edges, not finite ignored bodies.
        ring,image=rings(4,(0,));raw=ring.to_dict()
        raw['nodes'] += [dict(id=BASE+4,position=[.1,.5,.1]),dict(id=BASE+5,position=[.3,.5,.1])]
        raw['edges'] += [dict(id=BASE+1004,node_i=BASE+4,node_j=BASE+5,radius=.01)]
        raw.pop('next_node_id',None);raw.pop('next_edge_id',None)
        laws={e:FAST for e in ring.edges}
        laws[BASE+1004]=LinearViscoelasticMaterial(5e6,tuple((1e4,1.+i) for i in range(256)))
        out=relax(StructureGraph.from_dict(raw),image,laws,times)
        base=relax(ring,image,FAST,times)
        np.testing.assert_array_equal(out.relaxation_stiffness_Pa,base.relaxation_stiffness_Pa)

    def test_nonwinding_elastic_and_admission(self):
        g,sh=rings(4,(0,))
        elastic=LinearViscoelasticMaterial(2e6)
        r=relax(g,sh,elastic,[0.,2.])
        np.testing.assert_array_equal(r.relaxation_stiffness_Pa[0],r.relaxation_stiffness_Pa[1])
        q=relax(graph([(0.,0.,0.),(.2,0.,0.)],[(0,1)]),{},FAST,[0.,1.])
        self.assertEqual(q.ignored_nonwinding_components,1)
        np.testing.assert_array_equal(q.relaxation_stiffness_Pa,np.zeros((2,6,6)))
        for times in ([],[-1.],[0.,0.],[2.,1.],[np.nan],[True],np.ma.array([0.],mask=False),list(range(129))):
            with self.subTest(times=times),self.assertRaises(ValueError):relax(g,sh,FAST,times)
        for material in (LinearViscoelasticMaterial.maxwell(1e7,1e7),
                         LinearViscoelasticMaterial.kelvin_voigt(1e7,1e7),
                         LinearViscoelasticMaterial(1e7,((1e6,.1),(1e-4,1.))),
                         {}):
            with self.assertRaises(ValueError):relax(g,sh,material,[0.,1.])
        big,shift,_=geometry(5)
        with self.assertRaisesRegex(ValueError,'dense-state graph limit'):relax(big,shift,FAST,[0.,1.])
        q,si=rings(4);raw=q.to_dict()
        for i,e in enumerate(raw["edges"]):
            if i>=4:e["radius"]=3e-6
        with self.assertRaisesRegex(ValueError,'unresolved|ill-conditioned'):
            relax(StructureGraph.from_dict(raw),si,FAST,[0.,1.])


if __name__=='__main__':unittest.main()
