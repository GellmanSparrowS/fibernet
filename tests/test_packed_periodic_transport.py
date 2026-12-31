"""Explicit stable-ID packed entrance, no graph object or implicit row alignment."""
import numpy as np
import pytest
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.linear_transport import (prepare_periodic_linear_transport_arrays,
    solve_periodic_linear_transport)

def fixture(n=4):
    xyz=np.indices((n,n,n)).reshape(3,-1).T;N=len(xyz);offs=np.eye(3,dtype=int)
    q=(xyz[None,:,:]+offs[:,None,:]).reshape(-1,3);i=np.tile(np.arange(N),3);j=np.ravel_multi_index((q%n).T,(n,n,n))
    ids=2**54+3*np.arange(N,dtype=np.int64);ei=2**55+5*np.arange(len(i),dtype=np.int64)
    return xyz/n,ids,ei,np.c_[ids[i],ids[j]],q//n,np.c_[i,j]

@pytest.mark.parametrize("positions",[False,True])
def test_packed_actual_same_graph_physics_detached(positions):
    p,ids,ei,end,s,ij=fixture();graph=StructureGraph.from_numpy(p,ij,dimension=3,node_ids=ids,edge_ids=ei,radii=.01,tolerance=1e-12)
    sh={int(k):tuple(map(int,z)) for k,z in zip(ei,s) if np.any(z)}
    if positions:
        order=np.random.default_rng(7).permutation(len(ids));ids=ids[order];p=p[order]
    plan=prepare_periodic_linear_transport_arrays(ids,ei,end,s,length_unit='m',positions=p if positions else None)
    keys=np.array(plan.edge_ids,dtype=np.int64);assert np.array_equal(keys,ei)
    g=np.linspace(.2,2.,len(ei))
    A=np.array([[1.1,.1,0.],[0.,.9,.03],[0.,0.,1.2]])
    # Destroy the caller topology arrays after construction; owner immutable.
    ids[:]=1;end[:]=0;s[:]=9;p[:]=42
    for w in [g,2*g,np.zeros_like(g),g]:
        a=plan.solve(A,w,edge_ids=keys)
        b=solve_periodic_linear_transport(graph,A,sh,dict(zip(map(int,ei),w)),length_unit='m')
        assert a.edge_ids==b.edge_ids and a.winding_rank==b.winding_rank
        np.testing.assert_allclose(a.conductivity_S_per_m,b.conductivity_S_per_m,rtol=1e-9,atol=1e-10)
        np.testing.assert_allclose(a.edge_current_A_per_lattice_V,b.edge_current_A_per_lattice_V,rtol=1e-8,atol=1e-9)

@pytest.mark.parametrize("bad",["duplicate_node","duplicate_edge","unknown","bad_shift","float_ids","unsigned_overflow","masked","bad_pos"])
def test_packed_rejects_invalid_admission(bad):
    p,ids,ei,end,s,ij=fixture()
    if bad=="duplicate_node":ids[1]=ids[0]
    elif bad=="duplicate_edge":ei[1]=ei[0]
    elif bad=="unknown":end[0,1]+=1
    elif bad=="bad_shift":s[0,0]=2**31
    elif bad=="float_ids":ei=ei.astype(float)
    elif bad=="unsigned_overflow":ids=ids.astype(np.uint64);ids[-1]=2**64-1
    elif bad=="masked":s=np.ma.array(s,mask=False)
    elif bad=="bad_pos":p[0,0]=np.nan
    with pytest.raises(ValueError):prepare_periodic_linear_transport_arrays(ids,ei,end,s,length_unit='m',positions=p)


def test_self_edge_with_winding_is_rejected_like_graph_owner():
    # A self-edge is not part of the existing native graph contract. Do
    # not silently overwrite its dense incidence coefficient.
    ids=np.array([1,2],dtype=np.int64);ei=np.array([0,1],dtype=np.int64)
    end=np.array([[1,2],[2,2]],dtype=np.int64);sh=np.array([[0,0,0],[1,0,0]],dtype=np.int64)
    with pytest.raises(ValueError,match='distinct'):
        prepare_periodic_linear_transport_arrays(ids,ei,end,sh,length_unit='m')

def test_packed_cap_rejected_before_other_arrays_are_inspected():
    nodes=np.broadcast_to(np.array([1],dtype=np.int64),(1000001,))
    edges=np.broadcast_to(np.array([1],dtype=np.int64),(8000001,))
    with pytest.raises(ValueError,match='bounded topology'):
        prepare_periodic_linear_transport_arrays(nodes,np.empty(0,dtype=np.int64),None,None,length_unit='m')
    with pytest.raises(ValueError,match='bounded topology'):
        prepare_periodic_linear_transport_arrays(np.array([1,2],dtype=np.int64),edges,None,None,length_unit='m')


def test_extended_generic_support_excludes_only_isolated_stations():
    ids=np.arange(288001,dtype=np.int64);ei=np.arange(1,5,dtype=np.int64)
    end=np.array([[0,1],[0,1],[2,3],[2,3]],dtype=np.int64)
    sh=np.array([[0,0,0],[1,0,0],[0,0,0],[0,1,0]],dtype=np.int64)
    p=prepare_periodic_linear_transport_arrays(ids,ei,end,sh,length_unit='m')
    zero=p.solve(np.eye(3),np.zeros(4),edge_ids=ei)
    assert zero.winding_rank==0 and np.array_equal(zero.edge_current_A_per_lattice_V,np.zeros((4,3)))
    assert np.array_equal(zero.conductivity_S_per_m,np.zeros((3,3)))
    one=p.solve(np.eye(3),np.array([1.,1.,0.,0.]),edge_ids=ei)
    assert one.winding_rank==1 and one.edge_ids==tuple(ei)
    np.testing.assert_allclose(one.conductivity_S_per_m,np.diag([.5,0.,0.]),rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(one.edge_current_A_per_lattice_V,np.array([[-.5,0.,0.],[.5,0.,0.],[0.,0.,0.],[0.,0.,0.]]),rtol=1e-14,atol=1e-14)
    both=p.solve(np.eye(3),np.ones(4),edge_ids=ei)
    assert both.winding_rank==2 and both.edge_ids==tuple(ei)
    np.testing.assert_allclose(both.conductivity_S_per_m,np.diag([.5,.5,0.]),rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(both.edge_current_A_per_lattice_V,np.array([[-.5,0.,0.],[.5,0.,0.],[0.,-.5,0.],[0.,.5,0.]]),rtol=1e-14,atol=1e-14)
    assert p._owner.plan_builds==3
    again=p.solve(np.eye(3),np.array([1.,1.,0.,0.]),edge_ids=ei)
    np.testing.assert_array_equal(again.conductivity_S_per_m,one.conductivity_S_per_m)
    assert p._owner.plan_builds==4


def test_high_grid_physical_refusal_keeps_original_error(monkeypatch):
    import fibernet.sim._prepared_periodic_transport as owner_module
    p,ids,ei,end,s,ij=fixture(16)
    # Lower only the generic resource bound for a small, exact full-grid
    # reproduction. Axis-only grid remains connected, rank three.
    monkeypatch.setattr(owner_module,'_PACKED_GENERIC_MAX_NODES',100)
    plan=prepare_periodic_linear_transport_arrays(ids,ei,end,s,length_unit='m',positions=p)
    w=np.ones(len(ei))
    def reject(*args,**kw):raise ValueError("test original physical rejection")
    monkeypatch.setattr(plan._owner,'_evaluate_plan',reject)
    with pytest.raises(ValueError,match='test original physical rejection'):
        plan.solve(np.eye(3),w,edge_ids=ei)
    assert plan._owner._plan[2] is True and plan._owner.plan_builds==1

def test_extended_connected_support_matches_native(monkeypatch):
    import fibernet.sim._prepared_periodic_transport as mod
    p,ids,ei,end,s,ij=fixture(4)
    monkeypatch.setattr(mod,'_PACKED_GENERIC_MAX_NODES',10)
    graph=StructureGraph.from_numpy(p,ij,dimension=3,node_ids=ids,edge_ids=ei,radii=.01,tolerance=1e-12)
    sh={int(k):tuple(map(int,z)) for k,z in zip(ei,s) if np.any(z)}
    plan=prepare_periodic_linear_transport_arrays(ids,ei,end,s,length_unit='m',positions=p)
    w=np.ones(len(ei));w[0]=0 # breaks complete axis tree, network remains connected
    a=plan.solve(np.eye(3),w,edge_ids=ei)
    b=solve_periodic_linear_transport(graph,np.eye(3),sh,dict(zip(map(int,ei),w)),length_unit='m')
    assert a.winding_rank==b.winding_rank==3
    np.testing.assert_allclose(a.conductivity_S_per_m,b.conductivity_S_per_m,rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(a.edge_current_A_per_lattice_V,b.edge_current_A_per_lattice_V,rtol=1e-9,atol=1e-10)


def test_packed_private_compact_shifts_keep_exact_winding(monkeypatch):
    import fibernet.sim._prepared_periodic_transport as mod
    nodes=np.array([2**54,2**54+17],dtype=np.int64)
    keys=np.array([2**55,2**55+19],dtype=np.int64)
    ends=np.array([[nodes[0],nodes[1]],[nodes[0],nodes[1]]],dtype=np.int64)
    a=2**31-1;shifts=np.array([[a,0,0],[-a,0,0]],dtype=np.int64)
    for bound in (288000,1):
        monkeypatch.setattr(mod,'_PACKED_GENERIC_MAX_NODES',bound)
        p=prepare_periodic_linear_transport_arrays(nodes,keys,ends,shifts,length_unit='m')
        r=p.solve(np.eye(3),np.ones(2),edge_ids=keys)
        assert p._owner._ij.dtype==np.int32 and p._owner._shifts.dtype==np.int32
        assert r.edge_ids==tuple(keys) and r.winding_rank==1
        np.testing.assert_allclose(r.lattice_conductance_S,np.diag([2.*a*a,0.,0.]),rtol=1e-14)
        np.testing.assert_allclose(r.edge_current_A_per_lattice_V[:,0],[a,-a],rtol=1e-14)


def test_large_multicomponent_small_cyclic_batch_refreshes_cache():
    ids=np.arange(288001,dtype=np.int64);ends=np.repeat(np.arange(130,dtype=np.int64).reshape(65,2),2,axis=0)
    keys=np.arange(len(ends),dtype=np.int64);sh=np.zeros((len(ends),3),dtype=np.int64);sh[1::2,0]=1
    p=prepare_periodic_linear_transport_arrays(ids,keys,ends,sh,length_unit='m')
    zero=p.solve(np.eye(3),np.zeros(len(keys)),edge_ids=keys);assert zero.winding_rank==0
    active=p.solve(np.eye(3),np.ones(len(keys)),edge_ids=keys);assert active.winding_rank==1
    np.testing.assert_allclose(active.conductivity_S_per_m,np.diag([65*.5,0,0]),rtol=1e-14,atol=1e-14)
    assert p._owner.plan_builds==2
    assert p.solve(np.eye(3),np.zeros(len(keys)),edge_ids=keys).winding_rank==0
    assert p._owner.plan_builds==3

def test_large_component_winding_rank_is_union_not_sum():
    ids=np.arange(288001,dtype=np.int64);keys=np.arange(4,dtype=np.int64)
    ends=np.array([[0,1],[0,1],[2,3],[2,3]],dtype=np.int64)
    shifts=np.array([[0,0,0],[1,0,0],[0,0,0],[1,0,0]],dtype=np.int64)
    p=prepare_periodic_linear_transport_arrays(ids,keys,ends,shifts,length_unit='m')
    r=p.solve(np.eye(3),np.ones(4),edge_ids=keys)
    assert r.winding_rank==1 and r.edge_ids==tuple(keys)
    np.testing.assert_allclose(r.conductivity_S_per_m,np.diag([1.,0.,0.]),rtol=1e-14,atol=1e-14)


def test_large_positive_tree_fragments_have_exact_zero_periodic_current():
    ids=np.arange(288001,dtype=np.int64);keys=np.arange(3,dtype=np.int64)
    ends=np.array([[0,1],[1,2],[3,4]],dtype=np.int64)
    shifts=np.array([[2,1,0],[-1,3,0],[0,-1,2]],dtype=np.int64)
    p=prepare_periodic_linear_transport_arrays(ids,keys,ends,shifts,length_unit='m')
    r=p.solve(np.eye(3),np.ones(3),edge_ids=keys)
    assert r.winding_rank==0 and r.edge_ids==tuple(keys)
    assert np.count_nonzero(r.edge_current_A_per_lattice_V)==0 and np.count_nonzero(r.conductivity_S_per_m)==0


def test_many_zero_shift_cyclic_fragments_beyond_high_component_bound():
    # 110 real cyclic fragments and three orthogonal winding components.
    # Explicitly above generic node bound; stable-ID mapping and order retained.
    L=110;N=288001;ids=2**54+np.arange(N,dtype=np.int64)
    t=np.arange(3*L,dtype=np.int64)
    ii=np.r_[0,0,2,2,4,4,6+t];jj=np.r_[1,1,3,3,5,5,6+3*(t//3)+(t+1)%3]
    shifts=np.zeros((len(ii),3),dtype=np.int64);shifts[1,0]=shifts[3,1]=shifts[5,2]=1
    keys=2**55+np.arange(len(ii),dtype=np.int64);ends=np.c_[ids[ii],ids[jj]]
    p=prepare_periodic_linear_transport_arrays(ids[::-1],keys,ends,shifts,length_unit='m')
    for w,K in ((np.ones(len(ii)),np.eye(3)*.5),(np.r_[np.zeros(6),np.ones(3*L)],np.zeros((3,3))), (np.ones(len(ii)),np.eye(3)*.5)):
        out=p.solve(np.eye(3),w,edge_ids=keys)
        np.testing.assert_allclose(out.conductivity_S_per_m,K,rtol=1e-14,atol=1e-14)
        assert np.count_nonzero(out.edge_current_A_per_lattice_V[6:])==0
        assert out.winding_rank==int(np.count_nonzero(K.diagonal()))
        assert out.edge_ids==tuple(keys)


def test_nonzero_edge_shifts_with_zero_cycle_winding_are_not_assumed_zero():
    ids=np.arange(288001,dtype=np.int64);keys=np.arange(5,dtype=np.int64)
    ends=np.array([[0,1],[1,2],[2,0],[3,4],[3,4]],dtype=np.int64)
    sh=np.array([[1,0,0],[-1,0,0],[0,0,0],[0,0,0],[0,1,0]],dtype=np.int64)
    p=prepare_periodic_linear_transport_arrays(ids,keys,ends,sh,length_unit='m')
    out=p.solve(np.eye(3),np.ones(5),edge_ids=keys)
    np.testing.assert_allclose(out.conductivity_S_per_m,np.diag([0.,.5,0.]),rtol=1e-14,atol=1e-14)
    assert np.count_nonzero(out.edge_current_A_per_lattice_V[:3])==0 and out.winding_rank==1


def test_many_boundary_crossing_zero_winding_cycles_beyond_high_bound():
    L=110;N=288001;ids=2**54+np.arange(N,dtype=np.int64)
    t=np.arange(3*L,dtype=np.int64);ii=np.r_[0,0,2,2,4,4,6+t];jj=np.r_[1,1,3,3,5,5,6+3*(t//3)+(t+1)%3]
    sh=np.zeros((len(ii),3),dtype=np.int64);sh[1,0]=sh[3,1]=sh[5,2]=1
    sh[6::3,0]=1;sh[7::3,0]=-1
    keys=2**55+np.arange(len(ii),dtype=np.int64);ends=np.c_[ids[ii],ids[jj]]
    p=prepare_periodic_linear_transport_arrays(ids[::-1],keys,ends,sh,length_unit='m')
    for w,K in [(np.ones(len(ii)),np.eye(3)*.5),(np.r_[np.zeros(6),np.ones(3*L)],np.zeros((3,3))),(np.ones(len(ii)),np.eye(3)*.5)]:
        out=p.solve(np.eye(3),w,edge_ids=keys)
        np.testing.assert_allclose(out.conductivity_S_per_m,K,rtol=1e-14,atol=1e-14)
        assert np.count_nonzero(out.edge_current_A_per_lattice_V[6:])==0 and out.winding_rank==int(np.count_nonzero(K.diagonal()))
        assert out.edge_ids==tuple(keys)


def test_bounded_integer_gauge_retains_real_winding_with_large_shifts():
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from fibernet.sim._periodic_connected_components import potentially_winding
    from fibernet.sim._periodic_connected_tree import connected_tree
    rng=np.random.default_rng(123);sizes=rng.integers(3,65,size=100);offset=np.r_[0,np.cumsum(sizes)];N=int(offset[-1]);ij=[];shifts=[];owner=[];expect=[]
    for k,n in enumerate(sizes):
        n=int(n);lift=rng.integers(-2**29,2**29,size=(n,3));a=np.r_[np.arange(n-1),0,0];b=np.r_[np.arange(1,n),n-1,1];q=np.c_[a,b];s=lift[b]-lift[a];wind=k%7==0
        if wind:s[-2,0]+=1
        flip=rng.random(len(q))<.5;q[flip]=q[flip,::-1];s[flip]*=-1
        ij.append(q+offset[k]);shifts.append(s);owner.extend([k]*len(q));expect.append(wind)
    ij=np.concatenate(ij);shifts=np.concatenate(shifts).astype(np.int32);owner=np.asarray(owner);expect=np.asarray(expect)
    ij=rng.permutation(N)[ij];order=rng.permutation(len(ij));ij=ij[order].astype(np.int32);shifts=shifts[order];owner=owner[order]
    count,lab=connected_components(coo_matrix((np.ones(len(ij),bool),(ij[:,0],ij[:,1])),shape=(N,N)).tocsr(),directed=False)
    edge_lab=lab[ij[:,0]];nc=np.bincount(lab,minlength=count);cyclic=np.arange(count);expected=np.zeros(count,bool);expected[edge_lab]=expect[owner]
    got=potentially_winding(ij,shifts,lab,edge_lab,nc,cyclic);np.testing.assert_array_equal(got,np.flatnonzero(expected))
    direct=[]
    for k in cyclic:
        rows=np.flatnonzero(edge_lab==k);nodes=np.flatnonzero(lab==k);D,_=connected_tree(np.searchsorted(nodes,ij[rows]),shifts[rows],len(nodes));direct.append(bool(np.any(D)))
    np.testing.assert_array_equal(got,np.flatnonzero(direct))

def test_many_large_boundary_crossing_components_zero_winding():
    # More than the high-component cap, each wider than the small gauge cap.
    C,n=74,83;N=288001;ids=2**54+np.arange(N,dtype=np.int64)
    t=np.arange(C*n,dtype=np.int64);ii=np.r_[0,0,t+2];jj=np.r_[1,1,2+n*(t//n)+(t+1)%n]
    sh=np.zeros((len(ii),3),dtype=np.int64);sh[1,0]=1
    # Large shifts require exact cancellation; alternating orientation and
    # edge signs must not change either the original inventory or winding.
    lift=np.random.default_rng(140).integers(-2**29,2**29,size=(N,3),dtype=np.int64)
    sh[2:]=lift[jj[2:]]-lift[ii[2:]]
    flip=np.arange(len(ii))%3==0;ii[flip],jj[flip]=jj[flip].copy(),ii[flip].copy();sh[flip]*=-1
    keys=2**55+np.arange(len(ii),dtype=np.int64);ends=np.c_[ids[ii],ids[jj]]
    p=prepare_periodic_linear_transport_arrays(ids[::-1],keys,ends,sh,length_unit='m')
    for g,K in [(np.ones(len(ii)),np.diag([.5,0,0])),(np.r_[0.,0.,np.ones(C*n)],np.zeros((3,3))),(np.ones(len(ii)),np.diag([.5,0,0]))]:
        out=p.solve(np.eye(3),g,edge_ids=keys)
        np.testing.assert_allclose(out.conductivity_S_per_m,K,rtol=1e-14,atol=1e-14)
        assert out.winding_rank==int(bool(K[0,0])) and out.edge_ids==tuple(keys)
        assert not np.count_nonzero(out.edge_current_A_per_lattice_V[2:])

def test_large_component_exact_filter_retains_real_winding_and_guard():
    C,n=65,68;N=288001;ids=np.arange(N,dtype=np.int64)
    t=np.arange(C*n,dtype=np.int64);ends=np.c_[t,n*(t//n)+(t+1)%n]
    sh=np.zeros((len(t),3),dtype=np.int64);sh[::n,1]=1
    keys=np.arange(len(t),dtype=np.int64)
    p=prepare_periodic_linear_transport_arrays(ids,keys,ends,sh,length_unit='m')
    base=p.solve(np.eye(3),np.zeros(len(t)),edge_ids=keys);assert base.winding_rank==0
    with pytest.raises(ValueError,match='too many cyclic positive components'):
        p.solve(np.eye(3),np.ones(len(t)),edge_ids=keys)
    assert p._owner.plan_builds==1
    weights=np.ones(len(t));weights[-1]=0
    out=p.solve(np.eye(3),weights,edge_ids=keys);assert out.winding_rank==1
    np.testing.assert_allclose(out.conductivity_S_per_m,np.diag([0.,64/n,0.]),rtol=1e-10,atol=1e-12)
    assert not np.count_nonzero(out.edge_current_A_per_lattice_V[-n:])

def test_large_gauge_random_topology_and_parallel_rows():
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from fibernet.sim._periodic_connected_components import _large_winding
    rng=np.random.default_rng(983);sizes=rng.integers(65,151,size=101)
    offsets=np.r_[0,np.cumsum(sizes)];N=int(offsets[-1]);ijs=[];ss=[];owners=[]
    for k,n in enumerate(sizes):
        n=int(n);a=np.arange(1,n);b=rng.integers(0,a)
        # Connected random spanning tree plus diagonals and parallel edges.
        a=np.r_[a,1,1,rng.integers(1,n,size=n)];b=np.r_[b,0,0,rng.integers(0,n-1,size=n)]
        bad=a==b;b[bad]=(b[bad]+1)%n
        v=rng.integers(-2**29,2**29,size=(n,3),dtype=np.int64)
        shifts=v[b]-v[a]
        if k%11==0:shifts[n,2]+=1  # one parallel edge disagrees exactly
        edges=np.c_[a,b];flip=rng.random(len(edges))<.5;edges[flip]=edges[flip,::-1];shifts[flip]*=-1
        ijs.append(edges+offsets[k]);ss.append(shifts);owners.extend([k]*len(edges))
    ij=rng.permutation(N)[np.concatenate(ijs)];sh=np.concatenate(ss);owners=np.asarray(owners)
    order=rng.permutation(len(ij));ij=ij[order].astype(np.int32);sh=sh[order].astype(np.int32);owners=owners[order]
    count,labels=connected_components(coo_matrix((np.ones(len(ij),bool),(ij[:,0],ij[:,1])),shape=(N,N)).tocsr(),directed=False)
    lab=labels[ij[:,0]];nc=np.bincount(labels,minlength=count);expected=np.zeros(count,bool);expected[lab]=owners%11==0
    np.testing.assert_array_equal(_large_winding(ij,sh,labels,lab,nc,np.arange(count)),np.flatnonzero(expected))


def test_small_winding_batch_matches_generic_mixed_sizes_and_support():
    rng=np.random.default_rng(1435);sizes=np.r_[rng.integers(2,9,size=100),68];off=np.r_[0,np.cumsum(sizes)]
    N=int(off[-1]);ij=[];ss=[]
    for k,n in enumerate(sizes):
        n=int(n);a=np.r_[np.arange(1,n),1,1,rng.integers(1,n,size=n)]
        b=np.r_[rng.integers(0,np.arange(1,n)),0,0,rng.integers(0,n-1,size=n)]
        b[a==b]=(b[a==b]+1)%n
        lift=rng.integers(-2**28,2**28,size=(n,3),dtype=np.int64)
        sh=lift[b]-lift[a];sh[n,k%3]+=1
        flip=rng.random(len(a))<.5;edges=np.c_[a,b];edges[flip]=edges[flip,::-1];sh[flip]*=-1
        ij.append(edges+off[k]);ss.append(sh)
    ij=np.concatenate(ij);sh=np.concatenate(ss);order=rng.permutation(len(ij));ij=ij[order];sh=sh[order]
    ids=2**54+np.arange(288001,dtype=np.int64);keys=2**55+np.arange(len(ij),dtype=np.int64);ends=ids[ij]
    small=prepare_periodic_linear_transport_arrays(ids[:N],keys,ends,sh,length_unit='m')
    batch=prepare_periodic_linear_transport_arrays(ids[::-1],keys,ends,sh,length_unit='m')
    g=rng.uniform(.5,2.,size=len(keys));partial=g.copy();partial[rng.random(len(keys))<.15]=0
    for weights in (g,g*1.5,partial,g):
        a=small.solve(np.eye(3),weights,edge_ids=keys);b=batch.solve(np.eye(3),weights,edge_ids=keys)
        assert a.winding_rank==b.winding_rank and a.edge_ids==b.edge_ids==tuple(keys)
        np.testing.assert_allclose(a.conductivity_S_per_m,b.conductivity_S_per_m,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(a.edge_current_A_per_lattice_V,b.edge_current_A_per_lattice_V,rtol=1e-9,atol=1e-12)


def test_small_winding_batch_rejects_unresolved_contrast():
    ids=np.arange(288001,dtype=np.int64);ends=np.repeat(np.arange(130,dtype=np.int64).reshape(65,2),2,axis=0)
    keys=np.arange(len(ends),dtype=np.int64);sh=np.zeros((len(ends),3),dtype=np.int64);sh[1::2,0]=1
    p=prepare_periodic_linear_transport_arrays(ids,keys,ends,sh,length_unit='m')
    g=np.ones(len(keys));g[1]=1e-13
    with pytest.raises(ValueError,match='unresolved conducting contrast'):
        p.solve(np.eye(3),g,edge_ids=keys)
    recovered=p.solve(np.eye(3),np.ones(len(keys)),edge_ids=keys)
    np.testing.assert_allclose(recovered.conductivity_S_per_m,np.diag([65*.5,0,0]),rtol=1e-14,atol=1e-14)
