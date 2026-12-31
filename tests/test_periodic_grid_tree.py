import numpy as np
import pytest
from fibernet.sim._periodic_grid_tree import _regular_grid_tree_plan,_STENCIL
def fixture(n=4):
    xyz=np.indices((n,n,n)).reshape(3,-1).T
    N=len(xyz);raw=(xyz[None,:,:]+_STENCIL[:,None,:]).reshape(-1,3)
    i=np.tile(np.arange(N),len(_STENCIL));j=np.ravel_multi_index((raw%n).T,(n,n,n))
    return xyz/n,np.eye(3),np.c_[i,j],raw//n,np.ones(len(i))

def test_tree_plan_proves_exact_connectivity_and_windings():
    from fibernet.sim._periodic_grid_tree import _regular_grid_tree_plan
    p,A,e,s,g=fixture();N=len(p);result=_regular_grid_tree_plan(p,A,e,s,g,min_nodes=1)
    assert result is not None
    D,tree,grid=result
    assert len(tree)==N-1 and np.all(D[[t[2] for t in tree]]==0)
    assert np.linalg.matrix_rank(D)==3
    # Tree parent previously introduced; oriented actual edge retained.
    seen={tree[0][1]}
    for child,parent,edge,sign in tree:
        assert parent in seen and child not in seen
        assert tuple(e[edge])==((parent,child) if sign==1 else (child,parent))
        seen.add(child)
    assert len(seen)==N
    # An axis vacancy is not allowed to claim the constructive full-grid plan.
    keep=np.arange(len(g))!=0
    assert _regular_grid_tree_plan(p,A,e[keep],s[keep],g[keep],min_nodes=1) is None

@pytest.mark.parametrize("mutation",["positions","shift","duplicate","zero","noncubic","nonperiodic"])
def test_ineligible_grid_falls_back(mutation):
    p,A,e,s,g=fixture()
    if mutation=="positions":p[1]=p[0]
    elif mutation=="shift":s[0,0]+=1
    elif mutation=="duplicate":e[1]=e[0];s[1]=s[0]
    elif mutation=="zero":g[0]=0.
    elif mutation=="noncubic":p=p[:-1]
    elif mutation=="nonperiodic":s[:]=0
    assert _regular_grid_tree_plan(p,A,e,s,g,min_nodes=1) is None

@pytest.mark.parametrize("variant",["translated_reordered","axis_vacancy","zero_conductance"])
def test_native_grid_owner_and_fallback_identical(variant,monkeypatch):
    from fibernet.core.structure_graph import StructureGraph
    from fibernet.sim import linear_transport as lt
    n=16;p,_,e,s,g=fixture(n);N=len(p)
    rng=np.random.default_rng(21);node_order=rng.permutation(N);edge_order=rng.permutation(len(e))
    inv=np.argsort(node_order);p=p[node_order];e=inv[e][edge_order];s=s[edge_order].copy();g=g[edge_order].copy()
    ids=(2**54+3*np.arange(N,dtype=np.int64))[node_order]
    ei=(2**55+5*np.arange(len(e),dtype=np.int64))[edge_order]
    if variant=="translated_reordered":
        # Arbitrary record order, orientation reversal and a whole-cell
        # coordinate relift of selected nodes, including large stable IDs.
        reverse=np.arange(len(e))%3==0;e[reverse]=e[reverse,::-1];s[reverse]*=-1
        relift=np.zeros((N,3),dtype=int);relift[:N//5,0]=1;relift[N//5:N//3,1]=-1
        p=p+relift+np.array([.043,.127,-.089]);s+=relift[e[:,0]]-relift[e[:,1]]
    elif variant=="axis_vacancy":
        # Axis edge 0 is enough to force generic traversal despite remaining winding.
        keep=ei!=2**55;e=e[keep];s=s[keep];g=g[keep];ei=ei[keep]
    else:g[0]=0.
    g*=1+.2*rng.random(len(g))
    A=np.array([[1.1,.1,0.],[0.,.9,.05],[0.,0.,1.2]])
    p=p@A.T
    graph=StructureGraph.from_numpy(p,e,dimension=3,radii=.005,node_ids=ids,edge_ids=ei,tolerance=1e-12)
    assert len(graph.nodes)==N and len(graph.edges)==len(e)
    sh={int(k):tuple(map(int,z)) for k,z in zip(ei,s) if np.any(z)}
    weights=dict(zip(map(int,ei),g))
    calls=[];old=lt._try_regular_grid_transport
    def observe(*a,**kw):
        out=old(*a,**kw);calls.append(out is not None);return out
    monkeypatch.setattr(lt,'_try_regular_grid_transport',observe)
    r=lt.solve_periodic_linear_transport(graph,A,sh,weights,length_unit='m')
    assert calls==[variant=="translated_reordered"]
    monkeypatch.setattr(lt,'_try_regular_grid_transport',lambda *a,**kw:None)
    q=lt.solve_periodic_linear_transport(graph,A,sh,weights,length_unit='m')
    assert tuple(r.edge_ids)==tuple(q.edge_ids) and r.winding_rank==q.winding_rank==3
    np.testing.assert_allclose(r.conductivity_S_per_m,q.conductivity_S_per_m,rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(r.lattice_conductance_S,q.lattice_conductance_S,rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(r.edge_current_A_per_lattice_V,q.edge_current_A_per_lattice_V,rtol=1e-8,atol=1e-9)


def test_compact_shift_multiplication_cannot_alias_a_complete_grid():
    from fibernet.sim._periodic_grid_tree import _grid_plan
    n=16;N=n**3;xyz=np.indices((n,n,n)).reshape(3,-1).T
    i=np.tile(np.arange(N),3);off=np.eye(3,dtype=np.int64)
    q=(xyz[None,:,:]+off[:,None,:]).reshape(-1,3)
    j=np.ravel_multi_index((q%n).T,(n,n,n));s=(q//n).astype(np.int32)
    ends=np.c_[i,j].astype(np.int32);g=np.ones(len(i));A=np.eye(3)*n
    assert _grid_plan(xyz,A,ends,s,g) is not None
    s[1,0]+=np.int32(2**28)
    assert _grid_plan(xyz,A,ends,s,g) is None
    assert _grid_plan(xyz,A,ends,s.astype(np.int64),g) is None
