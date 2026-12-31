"""Independent actual spanning forest for connected large array owner."""
import numpy as np
from scipy.sparse import coo_matrix
from fibernet.sim._periodic_connected_tree import connected_tree
from fibernet.sim._periodic_packed_incidence import _PackedIncidence
from fibernet.sim.linear_transport import _periodic_sparse_component
def test_connected_actual_tree_parallel_reversed_and_relift():
    rng=np.random.default_rng(21);n=4;xyz=np.indices((n,n,n)).reshape(3,-1).T;N=len(xyz)
    off=np.array([(1,0,0),(0,1,0),(0,0,1),(1,1,0)])
    q=(xyz[None,:,:]+off[:,None,:]).reshape(-1,3);i=np.tile(np.arange(N),len(off));j=np.ravel_multi_index((q%n).T,(n,n,n));s=q//n
    ij=np.c_[i,j];# duplicate real distinct parallel rows, remove some diagonals
    ij=np.r_[ij,ij[:11]];s=np.r_[s,s[:11]];g=.2+rng.random(len(ij))
    keep=np.ones(len(ij),bool);keep[3*N:3*N+7]=False
    ij,s,g=ij[keep],s[keep],g[keep]
    eorder=rng.permutation(len(ij));ij,s,g=ij[eorder],s[eorder],g[eorder]
    rev=rng.random(len(ij))<.5;ij[rev]=ij[rev,::-1];s[rev]*=-1
    relift=rng.integers(-2,3,size=(N,3));s+=relift[ij[:,0]]-relift[ij[:,1]]
    D,tree=connected_tree(ij,s,N);assert len(tree)==N-1 and np.linalg.matrix_rank(D)==3
    # Independently reconstruct tree lifts from actual oriented rows.
    lift=np.zeros((N,3),int);seen={0}
    for c,p,k,d in tree:
        assert p in seen and c not in seen
        assert tuple(ij[k])==((p,c) if d==1 else (c,p))
        lift[c]=lift[p]+d*s[k];seen.add(c)
    np.testing.assert_array_equal(D,s+lift[ij[:,0]]-lift[ij[:,1]])
    B=coo_matrix((np.tile([-1.,1.],len(ij)),(np.repeat(np.arange(len(ij)),2),ij.ravel())),shape=(len(ij),N)).tocsr()
    # Independently solve physical cycle least squares fixing the root.
    dense=B[:,1:].toarray();v=np.linalg.lstsq(np.sqrt(g)[:,None]*dense,np.sqrt(g)[:,None]*D,rcond=None)[0]
    I=g[:,None]*(D-dense@v)
    _,actual=_periodic_sparse_component(_PackedIncidence(ij,N),D,g,tree,3)
    np.testing.assert_allclose(I,actual,rtol=1e-9,atol=1e-10)
def test_connected_declines_disconnected():
    assert connected_tree(np.array([[0,1],[2,3]],dtype=np.int64),np.zeros((2,3),np.int64),4) is None
