"""Optional finite-terminal iterative acceleration uses the same graph owner."""
import numpy as np
import pytest
from fibernet import StructureGraph
from fibernet.sim import linear_transport as transport
from fibernet.sim import _finite_transport_amg as amg


def fixture():
    # Full 3D irregular conductance graph. Parallel members and zero members
    # preserve IDs; a separate constant-potential component and singleton
    # must remain exact. IDs exceed the binary64 integer precision limit.
    shape=(8,5,4); xyz=np.indices(shape).reshape(3,-1).T
    rng=np.random.default_rng(783); n=len(xyz)
    ids=np.arange(n+3,dtype=np.int64)+2**54
    points=np.vstack((xyz+rng.uniform(-.1,.1,xyz.shape),[[9.,0.,0.],[9.,1.,0.],[9.,2.,0.]]))
    ends=[]
    for d in [[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,0,-1]]:
        q=xyz+d; valid=np.all((q>=0)&(q<np.array(shape)),axis=1)
        ends.extend(zip(np.flatnonzero(valid),np.ravel_multi_index(q[valid].T,shape)))
    ends.extend([(0,1),(0,1),(n,n+1)])
    edges=np.arange(len(ends),dtype=np.int64)+2**55
    graph=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=int(i),position=p) for i,p in zip(ids,points)],
      edges=[dict(id=int(e),node_i=int(ids[a]),node_j=int(ids[b])) for e,(a,b) in zip(edges,ends)]))
    conductance=dict(zip(map(int,edges),rng.uniform(.1,4.,len(ends))))
    conductance[int(edges[-2])]=0.
    fixed={**dict.fromkeys(map(int,ids[:n][xyz[:,0]==0]),0.),
           **dict.fromkeys(map(int,ids[:n][xyz[:,0]==7]),1.),int(ids[n]):.25,int(ids[n+2]):7.}
    return graph,conductance,fixed


def test_compare_direct_and_component_dual():
    pytest.importorskip('pyamg')
    graph,g,fixed=fixture()
    direct=transport.solve_linear_transport(graph,g,fixed,length_unit='mm')
    out=transport.solve_linear_transport(graph,g,fixed,length_unit='mm',solver='amg-cg')
    for name in ('node_ids','edge_ids','endpoints_by_id','conductance_S'):
        np.testing.assert_array_equal(getattr(out,name),getattr(direct,name))
    for name in ('voltage_V','current_A','node_injection_A','edge_power_W'):
        np.testing.assert_allclose(getattr(out,name),getattr(direct,name),rtol=2e-9,atol=2e-12)
    np.testing.assert_allclose(out.voltage_V[-3:],[.25,.25,7.],atol=0.,rtol=0.)
    np.testing.assert_allclose(out.dissipated_power_W,direct.dissipated_power_W,rtol=1e-12)
    diag=out.provenance['iterative_diagnostics']
    assert diag['dual']['max_component_gap_relative']<1e-10
    assert diag['dual']['max_component_energy_identity_relative']<1e-10
    assert len(diag['components'])==1 and diag['components'][0]['iterations']>0
    assert diag['components'][0]['component_representative_id']==2**54
    assert diag['components'][0]['method']=='amg-cg'
    assert diag['exact_constant_components']==1 and diag['all_fixed_components']==1
    assert 'iterative_diagnostics' not in direct.provenance


def test_iterative_admission_before_provider(monkeypatch):
    graph,g,fixed=fixture()
    monkeypatch.setattr(amg,'require_amg',lambda: pytest.fail('provider should not be invoked'))
    for arg in [None,True,'cg',1]:
        with pytest.raises(ValueError,match='solver'):
            transport.solve_linear_transport(graph,g,fixed,length_unit='mm',solver=arg)
    key=next(iter(g))
    for bad in [1e-120,1e120,1e-8]:
        with pytest.raises(ValueError,match='scale or contrast'):
            transport.solve_linear_transport(graph,g|{key:bad},fixed,length_unit='mm',solver='amg-cg')
    with pytest.raises(transport.FloatingComponentError):
        transport.solve_linear_transport(graph,g,{next(iter(fixed)):0.},length_unit='mm',solver='amg-cg')
    monkeypatch.setattr(amg,'MAX_EDGES',1)
    with pytest.raises(ValueError,match='resource limit'):
        transport.solve_linear_transport(graph,g,fixed,length_unit='mm',solver='amg-cg')


def test_iterative_zero_energy_and_parallel_links():
    pytest.importorskip('pyamg')
    graph=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=i,position=[float(i),0.,0.]) for i in range(4)],
       edges=[dict(id=i,node_i=a,node_j=b) for i,(a,b) in enumerate([(0,1),(1,0),(1,2)])]))
    g={0:1.,1:6.,2:3.}
    out=transport.solve_linear_transport(graph,g,{0:0.,2:1.,3:4.},length_unit='mm',solver='amg-cg')
    np.testing.assert_allclose(out.voltage_V,[0.,.3,1.,4.],rtol=1e-13,atol=0.)
    out=transport.solve_linear_transport(graph,g,{0:4.,2:4.,3:6.},length_unit='mm',solver='amg-cg')
    np.testing.assert_array_equal(out.current_A,0.)
    assert out.dissipated_power_W==0.
    assert out.provenance['iterative_diagnostics']['dual']['max_component_gap_relative']==0.
    assert out.provenance['iterative_diagnostics']['components']==[]
    assert out.provenance['iterative_diagnostics']['exact_constant_components']==1
    assert out.provenance['iterative_diagnostics']['all_fixed_components']==1


def test_dirichlet_blocks_have_independent_scales():
    pytest.importorskip('pyamg')
    # Five electrically joined arms are disconnected in the free Dirichlet
    # system. Scaling the entire RHS by the largest arm loses tiny drives.
    rng=np.random.default_rng(71); n=80; arms=5
    nodes=[dict(id=i,position=[float(i),0.,0.]) for i in range(n*arms+1)]
    ends=[]; fixed={0:0.}
    for k,voltage in enumerate([1.,1e-4,1e-8,1e-12,1e-16]):
        ids=list(range(1+k*n,1+(k+1)*n)); ends.extend(zip([0]+ids[:-1],ids));fixed[ids[-1]]=voltage
    graph=StructureGraph.from_dict(dict(dimension=3,nodes=nodes,edges=[dict(id=e,node_i=a,node_j=b) for e,(a,b) in enumerate(ends)]))
    g=dict(enumerate(10.**rng.uniform(-2,2,len(ends))))
    direct=transport.solve_linear_transport(graph,g,fixed,length_unit='mm')
    out=transport.solve_linear_transport(graph,g,fixed,length_unit='mm',solver='amg-cg')
    for k in range(arms):
        sl=slice(k*n,(k+1)*n)
        np.testing.assert_allclose(out.current_A[sl],direct.current_A[sl],rtol=2e-8,atol=0.)
    diag=out.provenance['iterative_diagnostics']['components'][0]
    assert diag['free_blocks']==arms and diag['method']=='blockwise' and diag['amg_blocks']==arms
