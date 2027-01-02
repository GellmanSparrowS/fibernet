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

    def test_mutated_dict_key_hash_does_not_pass_complete_conductance_check(self):
        class MutableHash(int):
            def __hash__(self):
                return self.h

        graph = StructureGraph.from_numpy(np.zeros((3, 3)), [[0, 1], [1, 2]],
                                          [.001, .001], dimension=3, edge_ids=[10, 11])
        key = MutableHash(10)
        key.h = 999
        conductance = {key: 1., 11: 2.}
        key.h = 10
        # A key can pass the ID check yet have the wrong stored dict hash.
        # Cardinality alone cannot replace the complete-key set check.
        with self.assertRaisesRegex(ValueError, "use known edge IDs with complete conductances"):
            solve_periodic_linear_transport(graph, np.eye(3), {}, conductance, length_unit="m")

    def test_changing_ndarray_shift_does_not_broadcast_after_validation(self):
        class DynamicShift(np.ndarray):
            def __new__(cls):
                obj = np.array([1, 0, 0], dtype=np.int64).view(cls)
                obj.iterations = 0
                return obj

            def __iter__(self):
                self.iterations += 1
                return iter((1, 0, 0) if self.iterations == 1 else (1,))

        # Just above the large-graph node threshold, with only one edge.
        # The second iteration yields one item; broadcasting it to a 3-vector
        # would silently admit an input the original conversion rejects.
        graph = StructureGraph.from_numpy(np.zeros((8001, 3)), [[0, 1]], [.001],
                                          dimension=3, edge_ids=[10])
        with self.assertRaises(ValueError):
            solve_periodic_linear_transport(graph, np.eye(3), {10: DynamicShift()},
                                            {10: 1.}, length_unit="m")

    def test_large_graph_small_winding_component_keeps_parallel_ids(self):
        # A large snapshot may still contain a tiny winding component.
        # Its compact incidence rows must preserve edge order and identity.
        edges = [2**55 + 11, 2**55 + 3, 2**55 + 7]
        graph = StructureGraph.from_numpy(np.zeros((8001, 3)),
                                          [[0, 1], [1, 0], [2, 3]], [.001] * 3,
                                          dimension=3, edge_ids=edges)
        result = solve_periodic_linear_transport(graph, np.eye(3),
                                                 {edges[1]: (1, 0, 0)},
                                                 dict(zip(edges, [2., 3., 0.])), length_unit="m")
        self.assertEqual(result.edge_ids, tuple(edges))
        self.assertEqual(result.winding_rank, 1)
        np.testing.assert_allclose(result.lattice_conductance_S, np.diag([1.2, 0., 0.]),
                                   rtol=1e-14, atol=0.)
        np.testing.assert_allclose(result.conductivity_S_per_m, np.diag([1.2, 0., 0.]),
                                   rtol=1e-14, atol=0.)
        np.testing.assert_allclose(result.edge_current_A_per_lattice_V,
                                   [[1.2, 0., 0.], [1.2, 0., 0.], [0., 0., 0.]],
                                   rtol=1e-14, atol=0.)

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


    def test_complex_skew_cell_against_independent_grounded_nodal_solve(self):
        # 24 conducting members, including parallel edge identities, over 14 nodes.
        # Build a separate grounded Laplacian (normal equations), not solver's
        # tree-lift/cycle and weighted-incidence least-squares construction.
        rng = np.random.default_rng(14)
        ids = [2**54+3+i for i in range(14)]
        edges = [2**55+11+3*i for i in range(24)]
        pairs = [(i, i+1) for i in range(13)]
        pairs += [(2,0),(5,1),(8,3),(1,9),(11,0),(6,12),
                  (4,13),(12,3),(7,8),(7,8),(2,0)]
        shifts = np.zeros((24,3), dtype=int)
        shifts[13:]=[(1,0,0),(0,1,0),(0,0,1),(0,0,0),(-1,1,0),
                     (1,0,-1),(0,1,1),(0,0,-1),(1,1,0),(0,-1,1),(0,0,0)]
        g=np.exp(rng.uniform(-2,2,len(edges)))
        A=np.array([[1.,.42,.21],[.12,1.4,.31],[-.07,.16,.93]])*1e-3
        xyz=rng.uniform(.1,.9,(14,3))
        # Graph storage order deliberately differs from oracle order.
        order=rng.permutation(len(edges))
        graph=StructureGraph.from_dict(dict(dimension=3,
            nodes=[dict(id=k,position=x.tolist()) for k,x in zip(ids,xyz)],
            edges=[dict(id=edges[k],node_i=ids[pairs[k][0]],node_j=ids[pairs[k][1]],
                        radius=.01) for k in order]))
        r=solve_periodic_linear_transport(graph,A,dict(zip(edges,shifts)),
                                          dict(zip(edges,g)),length_unit="m")
        B=np.zeros((24,14))
        for k,(i,j) in enumerate(pairs):
            B[k,i]=-1
            B[k,j]=1
        Q=B[:,1:]
        phi=np.linalg.solve(Q.T@(g[:,None]*Q), Q.T@(g[:,None]*shifts))
        I=g[:,None]*(shifts-Q@phi)
        C=shifts.T@I
        sigma=A@C@A.T/np.linalg.det(A)
        self.assertEqual(r.winding_rank,3)
        self.assertEqual(set(r.edge_ids),set(edges))
        lookup={e:k for k,e in enumerate(r.edge_ids)}
        observed=r.edge_current_A_per_lattice_V[[lookup[e] for e in edges]]
        np.testing.assert_allclose(observed,I,rtol=1e-11,atol=1e-12)
        np.testing.assert_allclose(r.lattice_conductance_S,C,rtol=1e-11,atol=1e-12)
        np.testing.assert_allclose(r.conductivity_S_per_m,sigma,rtol=1e-11,atol=1e-10)
        np.testing.assert_allclose(B.T@observed,0,atol=1e-12)
        np.testing.assert_allclose(C,C.T,atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(sigma)[0],0)
        field=np.array([20.,-41.,17.])
        d=A.T@field
        current=observed@d
        np.testing.assert_allclose(np.sum(current**2/g),d@C@d,rtol=1e-12)
        np.testing.assert_allclose(d@C@d,np.linalg.det(A)*(field@sigma@field),rtol=1e-12)


    def test_explicit_si_equivalence_admission_and_snapshot(self):
        graph=StructureGraph.from_dict(dict(dimension=3,
            nodes=[dict(id=k,position=x.tolist()) for k,x in zip(self.ids,self.points)],
            edges=[dict(id=k,node_i=a,node_j=b,radius=.01)
                   for k,(a,b) in zip(self.edges,self.ends)]))
        import copy
        before=copy.deepcopy(graph.to_dict())
        A=self.A.copy()
        shift=dict(self.shift)
        g=dict(self.g)
        r=solve_periodic_linear_transport(graph,A,shift,g,length_unit="mm")
        meter=solve_periodic_linear_transport(graph,A*1e-3,shift,g,length_unit="m")
        np.testing.assert_array_equal(r.lattice_conductance_S,meter.lattice_conductance_S)
        np.testing.assert_allclose(r.conductivity_S_per_m,meter.conductivity_S_per_m,rtol=1e-14)
        np.testing.assert_array_equal(A,self.A)
        self.assertEqual(shift,self.shift)
        self.assertEqual(g,self.g)
        self.assertEqual(graph.to_dict(),before)
        for v in (-1.,np.nan,np.inf,-np.inf):
            with self.subTest(g=v),self.assertRaises(ValueError):
                solve_periodic_linear_transport(graph,A,shift,g|{self.edges[0]:v},
                                                length_unit="mm")
        for unit in (None,"px",""):
            with self.subTest(unit=unit),self.assertRaises(ValueError):
                solve_periodic_linear_transport(graph,A,shift,g,length_unit=unit)
        for arr in (r.lattice_conductance_S, r.conductivity_S_per_m,
                    r.edge_current_A_per_lattice_V):
            self.assertFalse(arr.flags.writeable)
            with self.assertRaises(ValueError):
                arr.setflags(write=True)
