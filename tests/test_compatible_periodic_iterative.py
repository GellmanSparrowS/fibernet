"""Batched assembly and iterative compatible Newton direction share the energy owner."""
import importlib.util
import numpy as np
import pytest
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.material import Material

pytestmark=pytest.mark.skipif(not importlib.util.find_spec("torch") or not importlib.util.find_spec("pyamg"),
                             reason="optional compatible CPU/AMG providers")

def _data():
    from fibernet.sim._ge_periodic_input import prepare
    n=3;N=n**3;xyz=np.array(list(np.ndindex(n,n,n)));idx=np.arange(N).reshape(n,n,n)
    rng=np.random.default_rng(52);p=xyz+rng.uniform(-.08,.08,xyz.shape)
    edges=[];shift={};materials={};base=2**54+100
    for k,a in enumerate(xyz):
        for d in np.eye(3,dtype=int):
            b=a+d;e=base+N+len(edges);j=int(idx[tuple(b%n)])
            edges.append(dict(id=e,node_i=base+k,node_j=base+j,radius=.06))
            shift[e]=tuple(map(int,b//n));materials[e]=Material(youngs_modulus=rng.uniform(.8,1.2)*1e6,poissons_ratio=.3)
    graph=StructureGraph.from_dict(dict(dimension=3,nodes=(dict(id=base+k,position=v) for k,v in enumerate(p)),edges=edges))
    return prepare(graph,n*np.eye(3),shift,length_unit="mm",macro_strain=[.003,-.001,.001,.001,0.,0.],
        material_override=materials,subdivisions=1,load_steps=4)

def test_batched_assembly_and_amg_full_path():
    from fibernet.sim._compatible_periodic_geometrically_exact import _Cell,_tensor
    d=_data();a=_Cell(d);b=_Cell(d,chunk_size=16,iterative=True)
    q=np.random.default_rng(3).normal(size=a.n)*1e-4;M=_tensor(d.macro_gradient)
    x=a.evaluate(q,M,True);y=b.evaluate(q,M,True)
    np.testing.assert_allclose(x[0],y[0],rtol=1e-13)
    np.testing.assert_allclose(x[1],y[1],rtol=1e-10,atol=1e-14)
    np.testing.assert_allclose(x[3].toarray(),y[3].toarray(),rtol=1e-10,atol=1e-12)
    # Known nonzero spatially varying displacement direction.
    exact=np.random.default_rng(48).normal(size=a.n)*1e-4
    g=-x[3]@exact
    np.testing.assert_allclose(b._newton_direction(y[3],g),exact,rtol=1e-6,atol=1e-10)
    rd=a.run(False);ri=b.run(False)
    np.testing.assert_allclose(rd["macro_stress_Pa"],ri["macro_stress_Pa"],rtol=1e-9,atol=1e-8)
    np.testing.assert_allclose(rd["strain_energy_J"],ri["strain_energy_J"],rtol=1e-10)
    assert ri["equilibrium_force_relative"]<1e-6 and ri["equilibrium_moment_relative"]<1e-6
    assert ri["work_relative_error"]<5e-3
    assert set(rd["edge_geometry"])==set(ri["edge_geometry"])
    for k in rd["edge_geometry"]:
        for direct,batched in zip(rd["edge_geometry"][k],ri["edge_geometry"][k]):
            np.testing.assert_allclose(direct,batched,rtol=1e-9,atol=1e-12)

def test_iterative_unresolved_linear_direction_fails_closed(monkeypatch):
    from fibernet.sim import _compatible_periodic_geometrically_exact as mod
    d=_data();c=mod._Cell(d,chunk_size=64,iterative=True)
    _,g,_,H=c.evaluate(np.zeros(c.n),mod._tensor(d.macro_gradient),True)
    def fail(A,b,**kw):
        return np.zeros_like(b),1
    monkeypatch.setattr(mod,"cg",fail)
    with pytest.raises(ValueError,match="unresolved"):
        c._newton_direction(H,g)


def test_large_dispatch_stable_public_result_and_reject_tangent():
    from fibernet.sim.geometrically_exact import solve_periodic_geometrically_exact_frame_3d
    # a 4^3 full torus has 192 fibers, above the original native edge bound
    n=4;N=n**3;xyz=np.array(list(np.ndindex(n,n,n)));idx=np.arange(N).reshape(n,n,n)
    graph=StructureGraph(dimension=3)
    for p in xyz: graph.add_node(p,merge=False)
    shifts={}
    for k,a in enumerate(xyz):
        for d in np.eye(3,dtype=int):
            b=a+d;eid=graph.add_edge(k,int(idx[tuple(b%n)]),radius=.06)
            shifts[eid]=tuple(map(int,b//n))
    kw=dict(length_unit="mm",macro_strain=[.003,0,0,0,0,0],material_override=Material(youngs_modulus=1e6,poissons_ratio=.3),
            subdivisions=1,load_steps=4,backend="compatible")
    r=solve_periodic_geometrically_exact_frame_3d(graph,n*np.eye(3),shifts,**kw)
    assert len(r.edge_geometry)==192 and r.backend=="compatible"
    assert r.work_relative_error<5e-3 and not r.stability_checked
    with pytest.raises(ValueError,match="condensed tangent"):
        solve_periodic_geometrically_exact_frame_3d(graph,n*np.eye(3),shifts,**kw,tangent_diagnostic=True)
    ref=solve_periodic_geometrically_exact_frame_3d(graph,n*np.eye(3),shifts,**dict(kw,macro_strain=[0]*6))
    assert ref.reference_only and ref.strain_energy_J==0 and len(ref.edge_geometry)==192


def test_periodic_and_finite_resource_domains_are_distinct():
    from fibernet.sim import _compatible_periodic_geometrically_exact as periodic
    from fibernet.sim import _compatible_finite_geometrically_exact as finite
    assert periodic._LARGE_COMPATIBLE_MAX_SEGMENTS==165000
    assert periodic._LINE_SEARCH_EXTENDED_SEGMENT_THRESHOLD==100000
    assert periodic._LARGE_COMPATIBLE_MAX_COORDINATES==180000
    assert periodic._LARGE_TRUST_MAX_COORDINATES==560000
    assert finite._FINITE_COMPATIBLE_MAX_SEGMENTS==46000
    assert finite._FINITE_COMPATIBLE_MAX_COORDINATES==83000


@pytest.mark.parametrize("mapped",[False,True])
def test_larger_coordinate_budget_only_for_periodic_trust(monkeypatch,mapped):
    from fibernet.sim import _compatible_periodic_geometrically_exact as m
    # Exercise both input paths with lower synthetic limits, without allocating
    # hundreds of thousands of native coordinates in ordinary CI.
    n=4;xyz=np.array(list(np.ndindex(n,n,n)));idx=np.arange(len(xyz)).reshape(n,n,n)
    graph=StructureGraph(dimension=3)
    for p in xyz:graph.add_node(p,merge=False)
    shifts={}
    for k,a in enumerate(xyz):
        for d in np.eye(3,dtype=int):
            b=a+d;eid=graph.add_edge(k,int(idx[tuple(b%n)]),radius=.06)
            shifts[eid]=tuple(map(int,b//n))
    subdivisions={k:2 for k in graph.edges} if mapped else 2
    coords=6*(len(graph.nodes)+len(graph.edges))-3
    monkeypatch.setattr(m,"_LARGE_COMPATIBLE_MAX_COORDINATES",coords-1)
    monkeypatch.setattr(m,"_LARGE_TRUST_MAX_COORDINATES",coords)
    kw=dict(length_unit="mm",macro_strain=[0.]*6,
            material_override=Material(youngs_modulus=1e6,poissons_ratio=.3),
            subdivisions=subdivisions,load_steps=4)
    with pytest.raises(ValueError,match="segment/coordinate bounds"):
        m.solve(graph,n*np.eye(3),shifts,globalization="line-search",**kw)
    r=m.solve(graph,n*np.eye(3),shifts,globalization="trust-region",**kw)
    assert r["reference_only"] and len(r["edge_geometry"])==len(graph.edges)
    with pytest.raises(ValueError,match="condensed tangent"):
        m.solve(graph,n*np.eye(3),shifts,globalization="trust-region",tangent_diagnostic=True,**kw)
    monkeypatch.setattr(m,"_LARGE_TRUST_MAX_COORDINATES",coords-1)
    with pytest.raises(ValueError,match="segment/coordinate bounds"):
        m.solve(graph,n*np.eye(3),shifts,globalization="trust-region",**kw)


@pytest.mark.parametrize("formulation",["screw","timoshenko_consistent"])
def test_fused_elastic_batched_tangent_at_rotated_state(formulation):
    from fibernet.sim import _compatible_periodic_geometrically_exact as m
    data=_data()
    cell=m._Cell(data,chunk_size=16,iterative=True,shear_formulation=formulation)
    rng=np.random.default_rng(146)
    q=rng.normal(size=cell.n)*.02
    q[3::6]=rng.uniform(-.6,.6,len(q[3::6]))
    M=m._tensor(data.macro_gradient)
    loc=cell.local(q)
    for b in cell._batches():
        args=(loc[b],cell.DT[b],cell.RT[b],cell.KT[b],M)
        H,(g,e)=m._ELASTIC_EGH(*args)
        np.testing.assert_allclose(H.detach().numpy(),m._HESS(*args).detach().numpy(),
                                   rtol=2e-10,atol=2e-12)
        np.testing.assert_allclose(g.detach().numpy(),m._GRAD(*args).detach().numpy(),
                                   rtol=2e-12,atol=2e-13)
        np.testing.assert_allclose(e.detach().numpy(),m._ENERGY(*args).detach().numpy(),
                                   rtol=2e-12,atol=2e-13)
    # Also check the assembled directional derivative independently.
    E,g,_,H=cell.evaluate(q,M,True)
    v=rng.normal(size=cell.n);v/=np.linalg.norm(v)
    h=1e-6
    fd=(cell.evaluate(q+h*v,M)[1]-cell.evaluate(q-h*v,M)[1])/(2*h)
    assert np.linalg.norm(fd-H@v)/np.linalg.norm(fd)<2e-7


def test_periodic_block_workspace_duplicate_pairs_and_anchor():
    from types import SimpleNamespace
    from scipy.sparse import coo_matrix
    from fibernet.sim._compatible_periodic_geometrically_exact import _PeriodicBlockWorkspace
    # Repeated incidence, both orientations, self image, anchor and an
    # independent internal station. Compare against scalar scatter, not
    # another block representation.
    ends=np.array([[0,1],[1,0],[1,1],[0,1],[1,2],[2,0],[0,0]])
    pairs=np.arange(2*len(ends)).reshape(-1,2)
    idx=(6*ends[:,:,None]+np.arange(6)).reshape(-1,12)-3
    cell=SimpleNamespace(groups=3,n=15,owner=ends.ravel(),pairs=pairs,indices=idx)
    w=_PeriodicBlockWorkspace(cell);values=w.values()
    rng=np.random.default_rng(223);H=rng.normal(size=(len(ends),12,12))
    H=H+H.transpose(0,2,1)
    for b in (slice(0,2),slice(2,5),slice(5,None)):
        w.add(values,b,H[b])
    ii=np.broadcast_to(idx[:,:,None],H.shape);jj=np.broadcast_to(idx[:,None,:],H.shape)
    valid=(ii>=0)&(jj>=0)
    expected=coo_matrix((H[valid],(ii[valid],jj[valid])),shape=(15,15)).toarray()
    np.testing.assert_allclose(w.finish(values).toarray(),expected,rtol=1e-13,atol=1e-14)
    # Workspace structure is reusable, numeric arrays are fresh.
    np.testing.assert_array_equal(w.finish(w.values()).toarray(),np.zeros((15,15)))
    cell.indices=idx.copy();cell.indices[0,0]=0
    with pytest.raises(ValueError,match="coordinate mapping"):_PeriodicBlockWorkspace(cell)


def test_periodic_block_full_assembly_and_path(monkeypatch):
    from fibernet.sim import _compatible_periodic_geometrically_exact as m
    data=_data()
    a=m._Cell(data,chunk_size=16,iterative=True,shear_formulation="timoshenko_consistent")
    b=m._Cell(data,chunk_size=16,iterative=True,shear_formulation="timoshenko_consistent")
    q=np.random.default_rng(11).normal(size=a.n)*.002;M=m._tensor(data.macro_gradient)
    old=a.evaluate(q,M,True);old_result=a.run(False)
    monkeypatch.setattr(m,"_PERIODIC_BLOCK_MIN_SEGMENTS",1)
    new=b.evaluate(q,M,True);new_result=b.run(False)
    np.testing.assert_allclose(old[0],new[0],rtol=1e-13)
    np.testing.assert_allclose(old[1],new[1],rtol=1e-12)
    np.testing.assert_allclose(old[3].toarray(),new[3].toarray(),rtol=1e-11,atol=1e-13)
    np.testing.assert_allclose(old_result["macro_stress_Pa"],new_result["macro_stress_Pa"],rtol=1e-9,atol=1e-9)
    np.testing.assert_allclose(old_result["strain_energy_J"],new_result["strain_energy_J"],rtol=1e-10)
    assert new_result["work_relative_error"]<5e-3
    assert hasattr(b,"_periodic_blocks") and not hasattr(a,"_periodic_blocks")


def test_periodic_per_edge_subdivision_public_contract():
    from fibernet.sim.geometrically_exact import solve_periodic_geometrically_exact_frame_3d
    from test_compatible_periodic_geometrically_exact import _fixture,MAT
    g,C,sh,_=_fixture(irregular=True)
    kw=dict(length_unit="m",macro_strain=[.001,.0002,0.,.0004,0.,0.],
            material_override=MAT,load_steps=4,backend="compatible",
            shear_formulation="timoshenko_consistent",globalization="trust-region")
    ids=tuple(sorted(g.edges));mapping={k:2 for k in reversed(ids)}
    a=solve_periodic_geometrically_exact_frame_3d(g,C,sh,subdivisions=2,**kw)
    b=solve_periodic_geometrically_exact_frame_3d(g,C,sh,subdivisions=mapping,**kw)
    np.testing.assert_allclose(a.macro_stress_Pa,b.macro_stress_Pa,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(a.strain_energy_J,b.strain_energy_J,rtol=1e-10)
    assert tuple(b.edge_geometry)==ids
    for k in ids:
        np.testing.assert_allclose(a.edge_geometry[k].deformed_segment_arc_lengths_m,
                                   b.edge_geometry[k].deformed_segment_arc_lengths_m,rtol=1e-11)
    varied={k:1+(i%4) for i,k in enumerate(ids)}
    c=solve_periodic_geometrically_exact_frame_3d(g,C,sh,subdivisions=varied,**kw)
    z=solve_periodic_geometrically_exact_frame_3d(g,C,sh,subdivisions=varied,
            **dict(kw,macro_strain=[0]*6))
    for k,n in varied.items():
        assert len(c.edge_geometry[k].deformed_segment_arc_lengths_m)==n
        assert len(z.edge_geometry[k].initial_segment_arc_lengths_m)==n
        assert z.edge_strain_energy[k].total_J==0
    np.testing.assert_allclose(sum(v.total_J for v in c.edge_strain_energy.values()),c.strain_energy_J,rtol=1e-10)
    assert c.equilibrium_force_relative<1e-7 and c.equilibrium_moment_relative<1e-7
    for invalid in ({k:1 for k in ids[:-1]},{k:True for k in ids}):
        with pytest.raises(ValueError,match="subdivisions"):
            solve_periodic_geometrically_exact_frame_3d(g,C,sh,subdivisions=invalid,**kw)
    from collections.abc import Mapping
    class RepeatedMapping(Mapping):
        def __len__(self):return len(ids)
        def __iter__(self):return iter(ids)
        def __getitem__(self,k):return varied[k]
        def items(self):return [(ids[0],1)]*len(ids)
    with pytest.raises(ValueError,match="subdivisions"):
        solve_periodic_geometrically_exact_frame_3d(g,C,sh,subdivisions=RepeatedMapping(),**kw)
    invalid=dict(varied);invalid[ids[0]]=9
    with pytest.raises(ValueError,match="subdivisions"):
        solve_periodic_geometrically_exact_frame_3d(g,C,sh,subdivisions=invalid,**kw)
    with pytest.raises(ValueError,match="compatible"):
        solve_periodic_geometrically_exact_frame_3d(g,C,sh,subdivisions=varied,
                                                    **dict(kw,backend="exudyn",globalization="line-search"))


@pytest.mark.parametrize("mapped",[False,True])
def test_batched_zero_reference_matches_per_edge_log(mapped):
    from dataclasses import replace
    from fibernet.sim import _ge_periodic_reference as r
    from fibernet.sim._ge_compatible_tangent import _xi
    data=replace(_data(),strain=np.zeros(6),macro_gradient=np.zeros((3,3)),subdivisions=3)
    counts=np.resize(np.array([1,3,2],dtype=np.int32),len(data.edge_ids)) if mapped else None
    c=r._ReferenceCell(data,_segment_counts=counts)
    out=r.reference_result(data,False,_segment_counts=counts)
    assert out["reference_only"] and out["strain_energy_J"]==0.
    assert tuple(out["edge_geometry"])==tuple(data.edge_ids)
    for eid,chain in zip(c.edge_ids,c.chains):
        pairs=np.stack((chain[:-1],chain[1:]),axis=1)
        expected=np.linalg.norm(_xi(c.refp[pairs],c.refR[pairs])[:,:3],axis=1)*c.ls
        positions,initial,arc,_,_=out["edge_geometry"][eid]
        np.testing.assert_array_equal(positions,c.refp[chain]*c.ls)
        np.testing.assert_allclose(initial,expected,rtol=1e-14,atol=0)
        np.testing.assert_array_equal(arc,initial)


@pytest.mark.parametrize("mapped",[False,True])
@pytest.mark.parametrize("regular",[False,True])
@pytest.mark.parametrize("subdivisions",[1,3])
def test_vector_reference_matches_scalar_and_tangent(monkeypatch,mapped,regular,subdivisions):
    from fibernet.sim import _ge_periodic_reference as ref
    from fibernet.sim._compatible_periodic_geometrically_exact import _Cell,_tensor
    if regular:
        from test_compatible_periodic_geometrically_exact import _fixture
        from fibernet.sim._ge_periodic_input import prepare
        g,C,sh,_=_fixture(shape=(3,3,3))
        d=prepare(g,C,sh,length_unit="mm",macro_strain=[.002,0,0,0,0,0],
            material_override=Material(youngs_modulus=1e6,poissons_ratio=.3),subdivisions=1,load_steps=4)
    else:d=_data()
    from dataclasses import replace
    d=replace(d,subdivisions=subdivisions)
    counts=(np.resize(np.array([1,3,2],dtype=np.int32),len(d.edge_ids))
             if subdivisions>1 else np.ones(len(d.edge_ids),dtype=np.int32)) if mapped else None
    if mapped:d=replace(d,subdivisions=1)
    def cell():return _Cell(d,chunk_size=16,iterative=True,
                shear_formulation="timoshenko_consistent",_segment_counts=counts)
    monkeypatch.setattr(ref,"_VECTORIZED_REFERENCE_MIN_EDGES",len(d.edge_ids)+1)
    a=cell()
    monkeypatch.setattr(ref,"_VECTORIZED_REFERENCE_MIN_EDGES",1)
    b=cell()
    for key in ("pairs","owner","representatives","start","end","indices","mask"):
        np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
    for ac,bc in zip(a.chains,b.chains):
        np.testing.assert_array_equal(ac,bc)
    if mapped:np.testing.assert_array_equal(a._segment_offsets,b._segment_offsets)
    for key in ("d","R","K","refp","refR"):
        np.testing.assert_allclose(getattr(a,key),getattr(b,key),rtol=1e-12,atol=1e-14)
    q=np.random.default_rng(57).normal(size=a.n)*1e-4;M=_tensor(d.macro_gradient)
    x=a.evaluate(q,M,True);y=b.evaluate(q,M,True)
    np.testing.assert_allclose(x[0],y[0],rtol=1e-12)
    np.testing.assert_allclose(x[1],y[1],rtol=1e-11,atol=1e-13)
    np.testing.assert_allclose(x[3].toarray(),y[3].toarray(),rtol=1e-11,atol=1e-12)


def test_large_globalizations_share_segment_budget(monkeypatch):
    from test_compatible_periodic_geometrically_exact import _fixture
    from fibernet.sim import _compatible_periodic_geometrically_exact as periodic
    from fibernet.sim.geometrically_exact import solve_periodic_geometrically_exact_frame_3d
    g,C,sh,_=_fixture(shape=(4,4,4),irregular=True)
    n=len(g.edges)
    kwargs=dict(length_unit="mm",macro_strain=np.zeros(6),load_steps=4,backend="compatible")
    for globalization in ("line-search","trust-region"):
        for sub in (1,dict.fromkeys(g.edges,1)):
            monkeypatch.setattr(periodic,"_LARGE_COMPATIBLE_MAX_SEGMENTS",n-1)
            with pytest.raises(ValueError,match="segment/coordinate bounds"):
                solve_periodic_geometrically_exact_frame_3d(g,C,sh,subdivisions=sub,
                    globalization=globalization,**kwargs)
            monkeypatch.setattr(periodic,"_LARGE_COMPATIBLE_MAX_SEGMENTS",n)
            r=solve_periodic_geometrically_exact_frame_3d(g,C,sh,subdivisions=sub,
                globalization=globalization,**kwargs)
            assert r.reference_only and len(r.edge_geometry)==n


def test_extended_line_search_hierarchy_rejects_before_preconditioning(monkeypatch):
    from types import SimpleNamespace
    import pyamg
    from fibernet.sim import _compatible_periodic_geometrically_exact as periodic
    d=_data();c=periodic._Cell(d,chunk_size=16,iterative=True)
    _,g,_,H=c.evaluate(np.zeros(c.n),periodic._tensor(d.macro_gradient),True)
    monkeypatch.setattr(periodic,"_LINE_SEARCH_EXTENDED_SEGMENT_THRESHOLD",0)
    fake=SimpleNamespace(operator_complexity=lambda:1.1,
        levels=[SimpleNamespace(A=SimpleNamespace(nnz=28_000_001))],
        aspreconditioner=lambda **kw:pytest.fail("reject before preconditioning"))
    monkeypatch.setattr(pyamg,"smoothed_aggregation_solver",lambda *a,**kw:fake)
    with pytest.raises(ValueError,match="line-search hierarchy exceeds resource limit"):
        c._newton_direction(H,g)


@pytest.mark.parametrize("scale",[0.,1e-9,.03,.3])
def test_relative_translation_ad_exact_full_coordinate_reconstruction(scale):
    from fibernet.sim import _compatible_periodic_geometrically_exact as m
    cell=m._Cell(_data(),chunk_size=16,iterative=True)
    rng=np.random.default_rng(57);n=min(32,len(cell.pairs))
    local=m._tensor(rng.normal(scale=scale,size=(n,12)))
    # Include a common translation to exercise the exact relative gauge.
    shift=m._tensor(rng.normal(scale=.04,size=(n,3)))
    local[:,:3]+=shift;local[:,6:9]+=shift
    M=m._tensor(np.array([[.004,.001,0],[.001,-.001,.0003],[0,.0003,.002]]))
    args=(local,cell.DT[:n],cell.RT[:n],cell.KT[:n],M)
    H,(g,e)=m._ELASTIC_EGH(*args);H0,(g0,e0)=m._ELASTIC_EGH_REFERENCE(*args)
    for actual,expected in ((H,H0),(g,g0),(e,e0)):
        np.testing.assert_allclose(actual.detach().numpy(),expected.detach().numpy(),rtol=2e-12,atol=2e-13)
    np.testing.assert_array_equal(g[:,:3].detach().numpy()+g[:,6:9].detach().numpy(),np.zeros((n,3)))
