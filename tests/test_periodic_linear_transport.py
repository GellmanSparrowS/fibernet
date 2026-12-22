"""Analytical tests for periodic resistor-graph work and gauge."""
import unittest
import numpy as np
from fibernet import StructureGraph
from fibernet.sim.linear_transport import solve_periodic_linear_transport


class PeriodicTransport(unittest.TestCase):
    def setUp(self):
        self.ids = list(range(2**54 + 3, 2**54 + 7))
        self.edges = list(range(2**55 + 11, 2**55 + 17))
        a,b,c,d = self.ids
        self.ends = [(a,b),(b,a),(a,c),(c,a),(a,d),(d,a)]
        self.shift = dict(zip(self.edges,[(0,0,0),(1,0,0),(0,0,0),(0,1,0),(0,0,0),(0,0,1)]))
        self.g = dict(zip(self.edges,[2.,3.,.8,5.,12.,4.]))
        self.A = np.array([[1.,.2,.1],[0,1.4,.3],[0,0,.9]])
        self.points = np.array([[.1,.1,.1],[.3,.6,.8],[.5,.2,.7],[.2,.5,.4]])

    def run_case(self, *, g=None, shift=None, A=None, reverse=False, points=None):
        p=self.points if points is None else points
        graph=StructureGraph.from_dict(dict(dimension=3,
            nodes=[dict(id=k,position=x.tolist()) for k,x in zip(self.ids,p)],
            edges=[dict(id=k,node_i=b if reverse else a,node_j=a if reverse else b,radius=.01)
                   for k,(a,b) in zip(self.edges,self.ends)]))
        return solve_periodic_linear_transport(graph,self.A if A is None else A,
            self.shift if shift is None else shift,self.g if g is None else g,length_unit="mm")

    def test_rank_one_two_parallel_and_zero_members(self):
        expected=np.array([1/(1/2+1/3),1/(1/.8+1/5),1/(1/12+1/4)])
        for rank in range(4):
            g={k: v if i//2<rank else 0. for i,(k,v) in enumerate(self.g.items())}
            r=self.run_case(g=g)
            want=np.r_[expected[:rank],np.zeros(3-rank)]
            np.testing.assert_allclose(r.lattice_conductance_S,np.diag(want),rtol=5e-14,atol=0.)
            np.testing.assert_allclose(r.conductivity_S_per_m,1000*self.A@np.diag(want)@self.A.T/np.linalg.det(self.A),rtol=5e-14,atol=2e-13)
            self.assertEqual(r.winding_rank,rank)
            self.assertEqual(r.edge_ids,tuple(self.edges))
            self.assertFalse(r.edge_current_A_per_lattice_V.flags.writeable)
            self.assertFalse(np.any(r.edge_current_A_per_lattice_V[2*rank:]))

    def test_integer_gauge_reversal_joule_and_nonwinding(self):
        a=self.run_case()
        z=dict(zip(self.ids,[(9,0,-7),(1,100,2),(-7,0,1),(3,-1,1)]))
        shifted={k:tuple(-np.asarray(self.shift[k]) + np.asarray(z[j])-z[i])
                 for k,(i,j) in zip(self.edges,self.ends)}
        R=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        b=self.run_case(shift=shifted, A=R@self.A, reverse=True,
                        points=(self.points+np.array(list(z.values()))@self.A.T)@R.T+7.)
        np.testing.assert_allclose(b.lattice_conductance_S,a.lattice_conductance_S,atol=1e-14)
        np.testing.assert_allclose(b.edge_current_A_per_lattice_V,-a.edge_current_A_per_lattice_V,atol=1e-14)
        np.testing.assert_allclose(b.conductivity_S_per_m,R@a.conductivity_S_per_m@R.T,atol=1e-12)
        d=np.array([.1,-.7,.5]); i=a.edge_current_A_per_lattice_V@d
        np.testing.assert_allclose(np.sum(i*i/np.array(list(self.g.values()))),d@a.lattice_conductance_S@d,rtol=1e-14)
        self.assertFalse(np.any(self.run_case(shift={}).lattice_conductance_S))

    def test_fail_closed_types_geometry_and_contrast(self):
        for args in (dict(A=[[True,0,0],[0,1,0],[0,0,1]]),
                     dict(A=np.ma.array(self.A,mask=False)),dict(A=-self.A),
                     dict(shift={self.edges[0]:(1.,0,0)}),dict(shift={8:(1,0,0)}),
                     dict(g={}),dict(g=self.g|{self.edges[0]:True}),
                     dict(g=self.g|{self.edges[0]:1e-50})):
            with self.subTest(args=args),self.assertRaises(ValueError):
                self.run_case(**args)

    def test_ill_resolved_lattice_winding_refuses_false_directional_power(self):
        a,b=self.ids[:2]
        self.ids=self.ids[:2]; self.points=self.points[:2]
        self.edges=self.edges[:3]; self.ends=[(a,b)]*3
        self.g=dict.fromkeys(self.edges,1.)
        A=np.array([[1.,.45,.13],[.05,1.4,.27],[-.12,.23,.87]])
        for N in (10**6,10**9):
            shift=dict(zip(self.edges,[(0,0,0),(N,N-1,0),(N+1,N,0)]))
            with self.subTest(N=N),self.assertRaisesRegex(ValueError,"directional periodic conductance"):
                self.run_case(shift=shift,A=A)

    def test_spatial_conditioning_and_resolved_directional_power(self):
        a,b=self.ids[:2]
        self.ids=self.ids[:2]; self.points=self.points[:2]
        self.edges=self.edges[:3]; self.ends=[(a,b)]*3
        self.g=dict.fromkeys(self.edges,1.)
        N=20
        shift=dict(zip(self.edges,[(0,0,0),(N,N-1,0),(N+1,N,0)]))
        r=self.run_case(shift=shift,A=np.eye(3))
        d=np.array([N-1,-N,0.])
        np.testing.assert_allclose(d@r.lattice_conductance_S@d,2/3,rtol=1e-8)
        np.testing.assert_allclose(r.edge_current_A_per_lattice_V@d,[1/3,1/3,-2/3],rtol=1e-8)
        thin=np.array([[1.,.23,.08],[0.,.001,.0001],[0.,0.,1.]])
        with self.assertRaisesRegex(ValueError,"directional periodic conductance"):
            self.run_case(shift=shift,A=thin)
