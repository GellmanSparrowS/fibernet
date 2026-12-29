"""Synthetic trust subproblem and actual compatible equilibrium tests."""
import importlib.util
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from fibernet.sim._ge_trust_region import _steihaug,_boundary
from fibernet.sim.geometrically_exact import solve_periodic_geometrically_exact_frame_3d
from fibernet.core.material import Material
from test_compatible_periodic_geometrically_exact import _fixture

def test_positive_and_negative_curvature_subproblems():
    A=csr_matrix([[2.,0.],[0.,3.]])
    b=np.array([1.,-2.])
    y,kind,_=_steihaug(A,b,lambda x:x,2.,1e-12)
    assert kind=="interior"
    np.testing.assert_allclose(y,[-.5,2/3],rtol=1e-12)
    y,kind,_=_steihaug(A,b,lambda x:x,.1,1e-12)
    assert kind=="boundary"
    np.testing.assert_allclose(np.linalg.norm(y),.1,rtol=1e-12)
    H=csr_matrix([[-2.,0.],[0.,1.]])
    y,kind,_=_steihaug(H,np.array([1.,0.]),lambda x:x,.4,1e-12)
    assert kind=="negative"
    np.testing.assert_allclose(y,[-.4,0.],rtol=1e-12)
    with pytest.raises(ValueError):_boundary(np.array([2.,0.]),np.array([1.,0.]),1.)

def test_invalid_globalization_before_provider():
    g,c,s,_=_fixture()
    kw=dict(length_unit="m",macro_strain=[.001,0,0,0,0,0],subdivisions=1,load_steps=4)
    with pytest.raises(ValueError,match="globalization"):
        solve_periodic_geometrically_exact_frame_3d(g,c,s,globalization="bad",**kw)
    with pytest.raises(ValueError,match="compatible"):
        solve_periodic_geometrically_exact_frame_3d(g,c,s,globalization="trust-region",backend="exudyn",**kw)

@pytest.mark.skipif(not importlib.util.find_spec("torch") or not importlib.util.find_spec("pyamg"),
                    reason="optional compatible CPU and iterative providers")
def test_actual_same_equilibrium_and_zero_reference():
    import torch
    if torch.__version__.split("+")[0]!="2.7.1":pytest.skip("supported Torch version")
    g,c,s,_=_fixture(irregular=True)
    kw=dict(length_unit="m",macro_strain=[.001,-.0002,.0001,.0001,0,0],
        material_override=Material(youngs_modulus=1e6,poissons_ratio=.3),subdivisions=1,load_steps=4,backend="compatible")
    a=solve_periodic_geometrically_exact_frame_3d(g,c,s,**kw)
    b=solve_periodic_geometrically_exact_frame_3d(g,c,s,globalization="trust-region",**kw)
    assert a.globalization=="line-search" and b.globalization=="trust-region"
    assert not b.stability_checked and b.work_relative_error<5e-3
    np.testing.assert_allclose(a.macro_stress_Pa,b.macro_stress_Pa,rtol=1e-7,atol=1e-8)
    np.testing.assert_allclose(a.strain_energy_J,b.strain_energy_J,rtol=1e-8)
    zero=solve_periodic_geometrically_exact_frame_3d(g,c,s,globalization="trust-region",**dict(kw,macro_strain=[0]*6))
    assert zero.reference_only and zero.trust_region_trial_negative_curvature_count==0
    assert zero.globalization=="trust-region" and zero.strain_energy_J==0.


@pytest.mark.skipif(not importlib.util.find_spec("pyamg"),reason="optional AMG provider")
@pytest.mark.parametrize("n,entries,accepted",[
    (180000,28_000_000,True),(180000,28_000_001,False),
    (180001,42_000_000,True),(180001,42_000_001,False)])
def test_reference_trust_hierarchy_resource_scope(monkeypatch,n,entries,accepted):
    # Instrument resource admission, not AMG numerical behavior.
    import pyamg
    from types import SimpleNamespace
    from scipy.sparse import eye
    from scipy.sparse.linalg import LinearOperator
    from fibernet.sim._ge_trust_region import _reference_preconditioner
    cell=SimpleNamespace(n=n,
        evaluate=lambda *args:(None,None,None,eye(n,format="csr")),
        _amg_modes=lambda D:None,
        _uses_periodic_block_coordinates=lambda:False,
        _uses_compatible_block_coordinates=lambda:False)
    ml=SimpleNamespace(levels=[SimpleNamespace(A=SimpleNamespace(nnz=entries))],
        operator_complexity=lambda:2.,
        aspreconditioner=lambda **kw:LinearOperator((n,n),matvec=lambda x:x))
    monkeypatch.setattr(pyamg,"smoothed_aggregation_solver",lambda *a,**kw:ml)
    if accepted:
        D,P=_reference_preconditioner(cell,np.asarray)
        assert len(D)==n and np.all(D==1)
        np.testing.assert_array_equal(P@D,D)
    else:
        with pytest.raises(ValueError,match="resource limit"):
            _reference_preconditioner(cell,np.asarray)


def test_adaptive_load_requires_compatible_trust_before_provider():
    g,c,s,_=_fixture()
    kw=dict(length_unit="m",macro_strain=[.001,0,0,0,0,0],subdivisions=1,load_steps=4)
    for backend,globalization,value in (("exudyn","line-search",True),("compatible","line-search",True),
                                         ("compatible","trust-region",1)):
        with pytest.raises(ValueError,match="adaptive load"):
            solve_periodic_geometrically_exact_frame_3d(g,c,s,backend=backend,globalization=globalization,
                                                       adaptive_load=value,**kw)


@pytest.mark.skipif(not importlib.util.find_spec("torch") or not importlib.util.find_spec("pyamg"),
                    reason="optional compatible CPU and iterative providers")
def test_adaptive_load_refines_actual_heterogeneous_work_path():
    import torch
    if torch.__version__.split("+")[0]!="2.7.1":pytest.skip("supported Torch version")
    from fibernet.core.structure_graph import StructureGraph
    n=4;rng=np.random.default_rng(318);grid=np.indices((n,n,n)).reshape(3,-1).T
    p=(grid+rng.uniform(-.1,.1,grid.shape))*1e-3;c=np.eye(3)*n*1e-3;idx=np.arange(len(p)).reshape((n,)*3)
    ends=[];radius=[];shifts={};materials={};counts={}
    hard=Material(youngs_modulus=20e6,poissons_ratio=.3);soft=Material(youngs_modulus=1e6,poissons_ratio=.3)
    for d in ((1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1)):
        for i,x in enumerate(grid):
            q=x+d;j=int(idx[tuple(q%n)]);s=q//n;eid=2**55+len(ends)
            ends.append((i,j));radius.append(np.sqrt(5e-12/np.linalg.norm(p[j]+c@s-p[i])/np.pi))
            shifts[eid]=tuple(map(int,s));materials[eid]=hard if x[2]<n//2 else soft
            counts[eid]=1 if materials[eid] is hard else 2
    g=StructureGraph.from_numpy(p,np.array(ends),np.array(radius),dimension=3,
            node_ids=np.arange(len(p),dtype=np.int64)+2**54,edge_ids=np.arange(len(ends),dtype=np.int64)+2**55)
    kw=dict(length_unit="m",macro_strain=[.01,0,0,0,0,0],subdivisions=counts,
            load_steps=4,material_override=materials,backend="compatible",
            shear_formulation="timoshenko_consistent",globalization="trust-region")
    with pytest.raises(ValueError,match="work not resolved"):
        solve_periodic_geometrically_exact_frame_3d(g,c,shifts,**kw)
    a=solve_periodic_geometrically_exact_frame_3d(g,c,shifts,adaptive_load=True,**kw)
    assert 4<len(a.accepted_load_fractions)<=20
    assert a.accepted_load_fractions[-1]==1 and np.all(np.diff(a.accepted_load_fractions)>0)
    assert set((.25,.5,.75,1.)).issubset(a.accepted_load_fractions)
    assert a.work_relative_error<.002 and a.equilibrium_relative<1e-9
    assert not a.stability_checked and tuple(a.edge_geometry)==tuple(sorted(g.edges))
    np.testing.assert_allclose(a.macro_stress_Pa[0],461.034023367,rtol=1e-7)
    zero=solve_periodic_geometrically_exact_frame_3d(g,c,shifts,adaptive_load=True,**dict(kw,macro_strain=[0]*6))
    assert zero.reference_only and zero.accepted_load_fractions==()


def test_adaptive_path_does_not_hide_invalid_physics_or_refine_forever():
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from fibernet.sim._compatible_periodic_geometrically_exact import _Cell
    for message,expected_calls in (("unresolved reference trust preconditioner",1),("trust equilibrium iteration limit",7)):
        calls=[]
        def fail(*args):
            calls.append(1)
            raise ValueError(message)
        fake=SimpleNamespace(steps=4,path_errors=lambda *args:(0.,0.,0.),equilibrium=fail)
        with pytest.raises(ValueError,match=message):
            _Cell._solve_adaptive_equilibrium_path(fake,np.zeros(3),np.eye(3),[(0.,0.)])
        assert len(calls)==expected_calls


def test_adaptive_path_rollback_and_work_quadrature_exact_oracle():
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from fibernet.sim._compatible_periodic_geometrically_exact import _Cell
    calls=[]
    def equilibrium(q,macro):
        t=float(macro[0,0])
        calls.append((float(q[0]),t))
        if t-q[0]>.15:raise ValueError("trust equilibrium iteration limit")
        return np.array([t]),.5*t*t,np.array([t,0,0,0,0,0]),None,0.,0.,0.
    fake=SimpleNamespace(steps=4,eps=np.array([1.,0,0,0,0,0]),volume=1.,energy_ref=1.,
        path_errors=lambda *args:(0.,0.,0.),equilibrium=equilibrium,
        q_full=lambda q:np.zeros((1,6)),evaluate=lambda *args:(0.,None,1.))
    path=[(0.,0.)]
    result=_Cell._solve_adaptive_equilibrium_path(fake,np.zeros(1),np.eye(3),path)
    assert fake._accepted_load_fractions==tuple(np.arange(1,9)/8)
    # Each intentionally failed nominal trial is followed by a retry
    # from the previous accepted state, not from a failed trial.
    for (q0,t),(q1,t1) in zip(calls[:-1],calls[1:]):
        if t-q0>.15:
            assert q1==q0 and t1==(q0+t)/2
    work=sum(.5*(a[1]+b[1])*(b[0]-a[0]) for a,b in zip(path[:-1],path[1:]))
    assert work==result[1]==.5
