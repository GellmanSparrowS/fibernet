"""Synthetic complete Graph above the old periodic transport node cap."""
import unittest
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim import linear_transport as owner
class LargePeriodicTransport(unittest.TestCase):
    def test_full_graph_grounded_oracle_and_gauge(self):
        n=21; N=n**3
        rng=np.random.default_rng(390)
        xyz=np.indices((n,n,n)).reshape(3,-1).T
        ids=np.arange(N).reshape(n,n,n)
        edges=[];sh=[]
        for k in range(3):
            edges.append(np.column_stack((np.arange(N),np.roll(ids,-1,axis=k).ravel())))
            d=np.zeros((N,3),dtype=np.int64);d[:,k]=(xyz[:,k]==n-1);sh.append(d)
        sel=np.sort(rng.choice(N,N*2//5,replace=False))
        v=xyz[sel]+1
        ends=np.vstack((*edges,np.column_stack((sel,np.ravel_multi_index((v%n).T,(n,n,n))))))
        D=np.vstack((*sh,v//n));m=len(ends);g=rng.uniform(.1,1.,m)
        p=xyz+rng.uniform(-.1,.1,xyz.shape)
        A=n*np.array([[1.,.16,.05],[0.,1.,.09],[0.,0.,1.]])
        base=2**54;eb=2**55;eid=tuple(eb+i for i in range(m))
        conductance=dict(zip(eid,map(float,g)))
        def build(x,reverse=False):
            order=range(m-1,-1,-1) if reverse else range(m)
            return StructureGraph.from_dict(dict(dimension=3,nodes=(dict(id=base+i,position=z) for i,z in enumerate(x)),
                edges=(dict(id=eb+k,node_i=base+int(ends[k,int(reverse)]),node_j=base+int(ends[k,1-int(reverse)])) for k in order)))
        def shifts(d):return {eb+k:tuple(map(int,v)) for k,v in enumerate(d) if np.any(v)}
        graph=build(p)
        B=coo_matrix((np.tile([-1.,1.],m),(np.repeat(np.arange(m),2),ends.ravel())),shape=(m,N)).tocsr()
        H=(B.T@diags(g)@B).tocsr()
        rhs=B.T@(g[:,None]*D)
        phi=np.vstack((np.zeros((1,3)),spsolve(H[1:,1:],rhs[1:])))
        current=g[:,None]*(D-B@phi)
        C=current.T@(current/g[:,None])
        got=owner.solve_periodic_linear_transport(graph,A,shifts(D),conductance,length_unit='m')
        self.assertEqual(got.edge_ids,eid);self.assertEqual(got.winding_rank,3)
        np.testing.assert_allclose(got.lattice_conductance_S,C,rtol=1e-9,atol=1e-9)
        np.testing.assert_allclose(got.conductivity_S_per_m,A@C@A.T/np.linalg.det(A),rtol=1e-9,atol=1e-10)
        np.testing.assert_allclose(got.edge_current_A_per_lattice_V,current,rtol=1e-7,atol=1e-9)
        u=rng.integers(-3,4,size=(N,3))
        # Shift each original node to an integer image then reverse the edge.
        rev=build(p+u@A.T,True)
        shifted=-(D+u[ends[:,0]]-u[ends[:,1]])
        changed=owner.solve_periodic_linear_transport(rev,A,shifts(shifted),conductance,length_unit='m')
        self.assertEqual(changed.edge_ids,eid[::-1])
        np.testing.assert_allclose(changed.edge_current_A_per_lattice_V[::-1],-got.edge_current_A_per_lattice_V,rtol=1e-7,atol=1e-9)
        np.testing.assert_allclose(changed.lattice_conductance_S,C,rtol=1e-9,atol=1e-9)
        for rank in (1,2):
            d=D.copy();d[:,rank:]=0
            low=owner.solve_periodic_linear_transport(graph,A,shifts(d),conductance,length_unit='m')
            self.assertEqual(low.winding_rank,rank)
            np.testing.assert_array_equal(low.edge_current_A_per_lattice_V[:,rank:],0.)
            np.testing.assert_allclose(low.lattice_conductance_S[:rank,:rank],C[:rank,:rank],rtol=1e-9,atol=1e-9)
            np.testing.assert_array_equal(low.lattice_conductance_S[rank:,:],0.)
if __name__=='__main__':unittest.main(verbosity=2)
