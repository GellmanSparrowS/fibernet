"""Detached topology and exact branch alignment for repeated physical solves."""
import numpy as np
import pytest
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.linear_transport import solve_periodic_linear_transport,prepare_periodic_linear_transport

def graph_fixture(n=4,grid=False):
    offs=np.array([(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,-1,0),(1,0,1),(1,0,-1),(0,1,1),(0,1,-1)] if grid else [(1,0,0),(0,1,0),(0,0,1)])
    xyz=np.indices((n,n,n)).reshape(3,-1).T;N=len(xyz);q=(xyz[None,:,:]+offs[:,None,:]).reshape(-1,3)
    i=np.tile(np.arange(N),len(offs));j=np.ravel_multi_index((q%n).T,(n,n,n));s=q//n
    ids=2**54+3*np.arange(N,dtype=np.int64);ei=2**55+5*np.arange(len(i),dtype=np.int64)
    graph=StructureGraph.from_numpy(xyz/n,np.c_[i,j],dimension=3,radii=.005,node_ids=ids,edge_ids=ei,tolerance=1e-12)
    sh={int(k):tuple(map(int,x)) for k,x in zip(ei,s) if np.any(x)}
    return graph,sh,ei,N

def assert_same(r,q):
    assert r.edge_ids==q.edge_ids and r.winding_rank==q.winding_rank
    np.testing.assert_allclose(r.conductivity_S_per_m,q.conductivity_S_per_m,rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(r.lattice_conductance_S,q.lattice_conductance_S,rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(r.edge_current_A_per_lattice_V,q.edge_current_A_per_lattice_V,rtol=1e-8,atol=1e-9)

def test_repeat_switch_support_cell_and_detachment():
    graph,sh,ei,N=graph_fixture()
    plan=prepare_periodic_linear_transport(graph,sh,length_unit='m')
    keys=np.asarray(plan.edge_ids,dtype=np.int64);assert np.array_equal(keys,ei)
    A=np.eye(3);g=np.linspace(.2,2.,len(keys))
    for idx,w in enumerate([g,2*g,g.copy(),g,g*0,g]):
        if idx==2:w[:N]=0
        cell=A+idx*np.diag([.01,.02,.03])
        r=plan.solve(cell,w,edge_ids=keys)
        q=solve_periodic_linear_transport(graph,cell,sh,dict(zip(map(int,keys),w)),length_unit='m')
        assert_same(r,q)
        if idx==0:assert plan._owner.plan_builds==1
        if idx==1:assert plan._owner.plan_builds==1
        if idx==2:assert plan._owner.plan_builds==2 and r.winding_rank==2
        if idx==4:assert plan._owner.plan_builds==4 and r.winding_rank==0
    assert plan._owner.plan_builds==5
    orig=plan.solve(A,g,edge_ids=keys)
    graph.nodes[next(iter(graph.nodes))].position[:]+=42.
    assert_same(orig,plan.solve(A,dict(zip(map(int,keys),g))))

def test_exact_ids_and_invalid_inputs():
    graph,sh,ei,_=graph_fixture();plan=prepare_periodic_linear_transport(graph,sh,length_unit='m')
    keys=np.array(plan.edge_ids,dtype=np.int64);w=np.ones(len(keys))
    assert_same(plan.solve(np.eye(3),w,edge_ids=keys),plan.solve(np.eye(3),w,edge_ids=keys.astype(np.uint64)))
    wrong=keys.copy();wrong[0]+=1
    for k in [wrong,keys.astype(float),np.full(len(keys),2**64-1,dtype=np.uint64)]:
        with pytest.raises(ValueError):plan.solve(np.eye(3),w,edge_ids=k)
    with pytest.raises(ValueError):plan.solve(np.eye(3),w)
    with pytest.raises(ValueError):plan.solve(np.eye(3),np.ma.array(w,mask=False),edge_ids=keys)
    with pytest.raises(ValueError):plan.solve(np.eye(3),w*np.nan,edge_ids=keys)

def test_actual_native_large_grid_plan_reused():
    graph,sh,ei,N=graph_fixture(16,True)
    plan=prepare_periodic_linear_transport(graph,sh,length_unit='m')
    keys=np.array(plan.edge_ids,dtype=np.int64);w=np.linspace(.2,2.,len(keys))
    for scale in [1.,1.1]:
        g=w*scale;A=np.eye(3)
        r=plan.solve(A,g,edge_ids=keys)
        q=solve_periodic_linear_transport(graph,A,sh,dict(zip(map(int,keys),g)),length_unit='m')
        assert_same(r,q)
    assert plan._owner.plan_builds==1

def test_prepared_grid_numeric_refusal_retains_generic_plan(monkeypatch):
    graph,sh,ei,N=graph_fixture(16,True)
    plan=prepare_periodic_linear_transport(graph,sh,length_unit='m')
    keys=np.array(plan.edge_ids,dtype=np.int64);w=np.linspace(.2,2.,len(keys))
    owner=plan._owner;original=owner._evaluate_plan;calls=[]
    def simulate_reference_refusal(p,r,g,An,span,vol):
        calls.append(p[0][0].size)
        if len(calls)==1:raise ValueError("test-only specialized numerical refusal")
        return original(p,r,g,An,span,vol)
    monkeypatch.setattr(owner,'_evaluate_plan',simulate_reference_refusal)
    a=plan.solve(np.eye(3),w,edge_ids=keys)
    assert len(calls)==2 and owner.plan_builds==2 and owner._plan[2] is False
    b=plan.solve(np.eye(3),w,edge_ids=keys)
    assert len(calls)==3 and owner.plan_builds==2
    assert_same(a,b)

def test_extreme_optional_coordinates_do_not_break_strict_numeric_owner():
    graph,sh,ei,N=graph_fixture(16,True)
    graph.nodes[next(iter(graph.nodes))].position=np.array([1e308,0.,0.])
    plan=prepare_periodic_linear_transport(graph,sh,length_unit='m')
    w=np.ones(len(ei));A=np.eye(3)*1e-12
    with np.errstate(over='raise',invalid='raise'):
        r=solve_periodic_linear_transport(graph,A,sh,dict(zip(map(int,ei),w)),length_unit='m')
        q=plan.solve(A,w,edge_ids=np.asarray(plan.edge_ids,dtype=np.int64))
    assert_same(r,q)
    assert plan._owner._plan[2] is False
