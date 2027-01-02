"""Compare the sparse periodic electrical owner with independent controls."""
import unittest
from unittest.mock import patch
import numpy as np
from fibernet import StructureGraph
from fibernet.sim import linear_transport as owner


def irregular(n, seed, *, rank=3, with_zero=False, shuffle=False):
    rng=np.random.default_rng(seed)
    xyz=np.indices((n,n,n)).reshape(3,-1).T
    nn=len(xyz)
    ids=np.arange(nn).reshape(n,n,n)
    points=(xyz+rng.uniform(-.2,.2,xyz.shape))/n
    z=np.array([(1,0,0),(0,1,0),(0,0,1),(1,1,0),(0,1,1),(1,0,1),(-1,1,0)])
    i=np.repeat(np.arange(nn),3)
    ax=np.tile(np.arange(3),nn)
    keep=rng.random(len(i))>.25
    i=i[keep];ax=ax[keep]
    i=np.r_[i,np.arange(nn)]; ax=np.r_[ax,rng.integers(3,len(z),nn)]
    dest=xyz[i]+z[ax]
    d=dest//n
    j=ids[tuple((dest%n).T)]
    d[:,rank:]=0
    g=np.exp(rng.uniform(-2.3,2.3,len(i)))
    if with_zero:
        # One independently isolated finite component and disconnected zero edges.
        points=np.vstack((points,[[.1,.1,.2],[.2,.1,.2],[.3,.1,.2]]))
        i=np.r_[i,nn,nn+1]
        j=np.r_[j,nn+1,nn+2]
        d=np.vstack((d,[[0,0,0],[1,1,1]]))
        g=np.r_[g,2.,0.]
    node_ids=[2**54+3*k for k in range(len(points))]
    edge_ids=[2**55+3*k for k in range(len(i))]
    order=np.arange(len(i))
    if shuffle:
        rng.shuffle(order)
    graph=StructureGraph.from_dict(dict(dimension=3,
        nodes=[dict(id=k,position=x.tolist()) for k,x in zip(node_ids,points)],
        edges=[dict(id=edge_ids[k],node_i=node_ids[i[k]],node_j=node_ids[j[k]],
                    radius=.01) for k in order]))
    A=np.array([[1.,.42,.21],[.12,1.4,.31],[-.07,.16,.93]])*1e-3
    return graph,A,dict(zip(edge_ids,d)),dict(zip(edge_ids,g)),i,j,d,g,edge_ids


def solve(case):
    g,A,d,c,*_=case
    return owner.solve_periodic_linear_transport(g,A,d,c,length_unit="m")


def compare(a,b):
    np.testing.assert_allclose(a.lattice_conductance_S,b.lattice_conductance_S,rtol=2e-9,atol=2e-10)
    np.testing.assert_allclose(a.conductivity_S_per_m,b.conductivity_S_per_m,rtol=2e-9,atol=2e-7)
    locations={e:k for k,e in enumerate(b.edge_ids)}
    current=b.edge_current_A_per_lattice_V[[locations[e] for e in a.edge_ids]]
    np.testing.assert_allclose(a.edge_current_A_per_lattice_V,current,rtol=2e-8,atol=2e-9)


class SparsePeriodicTransport(unittest.TestCase):
    def test_small_replay_against_dense_and_independent_grounded(self):
        for n,seed in ((4,6),(5,17)):
            with self.subTest(n=n):
                case=irregular(n,seed)
                ref=solve(case)
                with patch.object(owner,"_PERIODIC_DENSE_NODES",0):
                    got=solve(case)
                compare(got,ref)
                # Grounded primal independent of sparse CG and tree-lift solve.
                i,j,d,g,edge_ids=case[4:]
                B=np.zeros((len(i),n**3))
                B[np.arange(len(i)),i]=-1
                B[np.arange(len(i)),j]=1
                Q=B[:,1:]
                phi=np.linalg.solve(Q.T@(g[:,None]*Q),Q.T@(g[:,None]*d))
                I=g[:,None]*(d-Q@phi)
                C=d.T@I
                np.testing.assert_allclose(got.lattice_conductance_S,C,rtol=1e-9,atol=1e-10)
                locations={e:k for k,e in enumerate(got.edge_ids)}
                observed=got.edge_current_A_per_lattice_V[[locations[e] for e in edge_ids]]
                np.testing.assert_allclose(observed,I,rtol=1e-8,atol=1e-9)

    def test_sparse_rank_deficiency_and_reordering(self):
        for rank in (0,1,2,3):
            with self.subTest(rank=rank):
                a=solve(irregular(6,23,rank=rank,with_zero=True))
                b=solve(irregular(6,23,rank=rank,with_zero=True,shuffle=True))
                self.assertEqual(a.winding_rank,rank)
                compare(a,b)
                if rank<3:
                    np.testing.assert_array_equal(a.lattice_conductance_S[rank:,:],0.)
                    np.testing.assert_array_equal(a.edge_current_A_per_lattice_V[:,rank:],0.)
                self.assertFalse(np.any(a.edge_current_A_per_lattice_V[-2:]))

    def test_large_graph_breadth_first_gauge_against_harmonic_oracle(self):
        # Actual graph exceeds the previous 8000-node cap. Three-dimensional
        # layered material, independently known series/parallel conductance.
        n=21;N=n**3
        xyz=np.indices((n,n,n)).reshape(3,-1).T
        node_ids=2**54+3*np.arange(N,dtype=np.int64)
        layer=np.random.default_rng(67).uniform(.2,1.,(3,n))
        rows=np.arange(N).reshape((n,n,n))
        e=[];shifts={};material={}
        for k in range(3):
            ends=np.roll(rows,-1,axis=k).ravel()
            for a,b in enumerate(ends):
                eid=2**55+3*(k*N+a)
                e.append(dict(id=eid,node_i=int(node_ids[a]),node_j=int(node_ids[b]),radius=.01))
                shift=[0,0,0];shift[k]=int(xyz[a,k]==n-1)
                if any(shift):shifts[eid]=shift
                material[eid]=float(layer[k,xyz[a,k]])
        graph=StructureGraph.from_dict(dict(dimension=3,
            nodes=(dict(id=int(k),position=v/n) for k,v in zip(node_ids,xyz)),edges=e))
        A=np.array([[1.,.12,.08],[0.,1.1,.15],[0.,0.,.9]])
        got=owner.solve_periodic_linear_transport(graph,A,shifts,material,length_unit="m")
        expected=np.diag(n*n/np.sum(1/layer,axis=1))
        self.assertEqual(got.winding_rank,3)
        self.assertEqual(got.edge_ids,tuple(material))
        np.testing.assert_allclose(got.lattice_conductance_S,expected,rtol=1e-9,atol=1e-10)
        np.testing.assert_allclose(got.conductivity_S_per_m,A@expected@A.T/np.linalg.det(A),rtol=1e-9,atol=1e-10)

    def test_sparse_weak_direction_and_cap_reject(self):
        ids=[2**54+4,2**54+7]
        edges=[2**55+4+3*k for k in range(4)]
        graph=StructureGraph.from_dict(dict(dimension=3,
            nodes=[dict(id=k,position=[.1*k0,.2,.3]) for k0,k in enumerate(ids)],
            edges=[dict(id=e,node_i=ids[0],node_j=ids[1],radius=.01) for e in edges]))
        for N in (10**4,10**6):
            with self.subTest(N=N),patch.object(owner,"_PERIODIC_DENSE_NODES",0):
                with self.assertRaisesRegex(ValueError,"directional periodic conductance"):
                    owner.solve_periodic_linear_transport(graph,np.eye(3),
                        dict(zip(edges,[(0,0,0),(N,N-1,0),(N+1,N,0),(0,0,1)])),
                        dict.fromkeys(edges,1.),length_unit="m")
        with patch.object(owner,"_PERIODIC_CG_MAXITER",1):
            with self.assertRaisesRegex(ValueError,"sparse periodic CG"):
                solve(irregular(6,23))
        with patch.object(owner,"_PERIODIC_MAX_NODES",10):
            with self.assertRaisesRegex(ValueError,"bounded 3D graph"):
                solve(irregular(6,23))

    def test_nonaxis_rank_and_high_contrast_gate(self):
        case=irregular(4,6,rank=2)
        shifts={e:np.array([d[0],d[1],d[0]+2*d[1]]) for e,d in case[2].items()}
        modified=(case[0],case[1],shifts,case[3])+case[4:]
        ref=solve(modified)
        with patch.object(owner,"_PERIODIC_DENSE_NODES",0):
            got=solve(modified)
        self.assertEqual(got.winding_rank,2)
        compare(got,ref)
        np.testing.assert_allclose(got.edge_current_A_per_lattice_V@[-1.,-2.,1.],0.,atol=1e-9)
        # Explicit sparse contrast limit, independently checked just below it.
        large=irregular(4,6)
        rng=np.random.default_rng(16)
        logs=rng.uniform(0,1,len(large[-1]))
        logs=(logs-logs.min())/(logs.max()-logs.min())
        g=dict(zip(large[-1],np.exp(logs*np.log(9900.))))
        case=(large[0],large[1],large[2],g)+large[4:]
        ref=solve(case)
        with patch.object(owner,"_PERIODIC_DENSE_NODES",0):
            got=solve(case)
        compare(got,ref)
        # New bounded extension: the same irregular graph is compared with
        # the existing independent dense owner, not merely admitted by a cap.
        for contrast in (10001.,99000.):
            ext=dict(g)
            ext[min(ext,key=ext.get)]=max(ext.values())/contrast
            extended_case=(large[0],large[1],large[2],ext)+large[4:]
            ref=solve(extended_case)
            with patch.object(owner,"_PERIODIC_DENSE_NODES",0):
                got=solve(extended_case)
            compare(got,ref)
        for contrast in (100001.,1e8,1e13):
            g=dict(g)
            g[min(g,key=g.get)]=max(g.values())/contrast
            with patch.object(owner,"_PERIODIC_DENSE_NODES",0):
                with self.subTest(contrast=contrast),self.assertRaisesRegex(ValueError,"contrast"):
                    solve((large[0],large[1],large[2],g)+large[4:])

    def test_sparse_legacy_cg_keyword_wrapper(self):
        # Check argument compatibility without requiring a separate SciPy install.
        actual=owner.cg
        calls=[]
        def legacy(A,b,M=None,maxiter=None,tol=None,atol=None):
            calls.append((tol,atol))
            import inspect
            keyword="rtol" if "rtol" in inspect.signature(actual).parameters else "tol"
            return actual(A,b,M=M,maxiter=maxiter,atol=atol,**{keyword:tol})
        with patch.object(owner,"cg",legacy),patch.object(owner,"_PERIODIC_DENSE_NODES",0):
            got=solve(irregular(4,6))
        self.assertEqual(len(calls),3)
        self.assertEqual(calls,[(1e-12,0.)]*3)
        self.assertEqual(got.winding_rank,3)
