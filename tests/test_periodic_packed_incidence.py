import numpy as np
from scipy.sparse import coo_matrix
from fibernet.sim._periodic_packed_incidence import _PackedIncidence
from fibernet.sim.linear_transport import _periodic_sparse_component
from fibernet.sim._periodic_grid_tree import _regular_grid_tree_plan

def test_matrixfree_incidence_and_weighted_solver_match():
    n=4;xyz=np.indices((n,n,n)).reshape(3,-1).T;N=len(xyz);off=np.eye(3,dtype=int)
    q=(xyz[None,:,:]+off[:,None,:]).reshape(-1,3);i=np.tile(np.arange(N),3);j=np.ravel_multi_index((q%n).T,(n,n,n));ij=np.c_[i,j];shift=q//n;g=np.linspace(.1,1.,len(i))
    D,tree,grid=_regular_grid_tree_plan(xyz/n,np.eye(3),ij,shift,g,min_nodes=1)
    B=coo_matrix((np.tile([-1.,1.],len(i)),(np.repeat(np.arange(len(i)),2),ij.ravel())),shape=(len(i),N)).tocsr()
    M=_PackedIncidence(ij,N,grid)
    rng=np.random.default_rng(11);p=rng.normal(size=(N,3));e=rng.normal(size=(len(i),3))
    np.testing.assert_allclose(M@p,B@p,rtol=0,atol=0)
    np.testing.assert_allclose(M.T@e,B.T@e,rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(M.weighted_diagonal(g),(B.T@B.multiply(g[:,None])).diagonal(),rtol=1e-14,atol=1e-14)
    z,c=_periodic_sparse_component(B,D,g,tree,3);zz,cc=_periodic_sparse_component(M,D,g,tree,3)
    np.testing.assert_allclose(z.T@z,zz.T@zz,rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(c,cc,rtol=1e-9,atol=1e-10)
