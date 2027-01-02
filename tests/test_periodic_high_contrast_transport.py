"""High-contrast winding components retain physical and directional checks."""
import importlib.util
import sys
from unittest.mock import patch
import numpy as np
import pytest
from fibernet import StructureGraph
from fibernet.sim import linear_transport as owner


def grid(n, contrast, *, perturb=False):
    xyz=np.indices((n,n,n)).reshape(3,-1).T
    N=len(xyz)
    ends=[];shifts=[];g=[]
    coeff=np.array([1.,1./contrast,1./np.sqrt(contrast)])
    for k in range(3):
        d=np.eye(3,dtype=np.int64)[k]
        dest=xyz+d
        j=np.ravel_multi_index((dest%n).T,(n,n,n))
        ends.extend(zip(np.arange(N),j))
        shifts.extend(dest//n)
        g.extend(np.full(N,coeff[k]))
    pos=xyz/n
    if perturb:
        pos=np.random.default_rng(7).normal(size=pos.shape)
    node_ids=2**54+3*np.arange(N,dtype=np.int64)
    edge_ids=2**55+5*np.arange(len(ends),dtype=np.int64)
    graph=StructureGraph.from_numpy(pos,np.asarray(ends),radii=np.full(len(ends),.001),
                                   dimension=3,node_ids=node_ids,edge_ids=edge_ids)
    return graph,np.eye(3),dict(zip(map(int,edge_ids),map(tuple,shifts))),dict(zip(map(int,edge_ids),map(float,g))),np.diag(n*coeff)


def solve(case):
    return owner.solve_periodic_linear_transport(*case[:4],length_unit="m")


@pytest.mark.skipif(importlib.util.find_spec("pyamg") is None,reason="optional AMG unavailable")
def test_sparse_high_contrast_analytic_and_coordinate_independence():
    n=8
    case=grid(n,9e4)
    rng_before=np.random.get_state()
    got=solve(case)
    rng_after=np.random.get_state()
    assert rng_before[0]==rng_after[0] and rng_before[2:]==rng_after[2:]
    np.testing.assert_array_equal(rng_before[1],rng_after[1])
    np.testing.assert_allclose(got.lattice_conductance_S,case[-1],rtol=1e-8,atol=1e-14)
    other=solve(grid(n,9e4,perturb=True))
    np.testing.assert_array_equal(got.lattice_conductance_S,other.lattice_conductance_S)
    np.testing.assert_array_equal(got.edge_current_A_per_lattice_V,other.edge_current_A_per_lattice_V)
    assert got.winding_rank==3



def test_sparse_high_contrast_direct_without_optional_dependency():
    # A resolved direct CG component remains available in a core-only install.
    case=grid(6,2e4)
    with patch.dict(sys.modules,{"pyamg":None}):
        got=solve(case)
    np.testing.assert_allclose(got.lattice_conductance_S,case[-1],rtol=1e-8,atol=1e-14)
    assert got.winding_rank==3


def test_extended_cap_still_refuses_larger_range():
    with pytest.raises(ValueError,match="contrast"):
        solve(grid(8,100001.))


@pytest.mark.skipif(importlib.util.find_spec("pyamg") is None,reason="optional AMG unavailable")
def test_high_contrast_optional_amg_native_guarded_fallback():
    case=grid(8,9e4)
    rng_before=np.random.get_state()
    with patch.object(owner,"_periodic_sparse_component",
                      side_effect=owner._PeriodicCGUnresolved("unresolved sparse periodic CG")):
        got=solve(case)
    rng_after=np.random.get_state()
    assert rng_before[0]==rng_after[0] and rng_before[2:]==rng_after[2:]
    np.testing.assert_array_equal(rng_before[1],rng_after[1])
    np.testing.assert_allclose(got.lattice_conductance_S,case[-1],rtol=1e-8,atol=1e-14)
    got_c=got.lattice_conductance_S
    assert np.linalg.eigvalsh(got_c).min()>0


def test_old_range_cg_failure_is_not_changed_to_fallback():
    case=grid(8,9e3)
    with patch.object(owner,"_periodic_sparse_component",
                      side_effect=owner._PeriodicCGUnresolved("unresolved sparse periodic CG")):
        with pytest.raises(ValueError,match="sparse periodic CG"):
            solve(case)


def test_high_contrast_optional_dependency_missing_still_fails_closed():
    case=grid(8,9e4)
    with patch.object(owner,"_periodic_sparse_component",
                      side_effect=owner._PeriodicCGUnresolved("unresolved sparse periodic CG")):
        with patch.dict(sys.modules,{"pyamg":None}):
            with pytest.raises(ValueError,match="optional pyamg fallback"):
                solve(case)


@pytest.mark.skipif(importlib.util.find_spec("pyamg") is None,reason="optional AMG unavailable")
def test_high_contrast_rank_deficient_nonaxis_against_dense():
    from test_periodic_sparse_transport import irregular, compare
    case=irregular(4,6,rank=2)
    shifts={e:np.array([d[0],d[1],d[0]+2*d[1]]) for e,d in case[2].items()}
    logs=np.random.default_rng(16).uniform(0,1,len(case[-1]))
    logs=(logs-logs.min())/(logs.max()-logs.min())
    g=dict(zip(case[-1],np.exp(logs*np.log(9e4))))
    modified=(case[0],case[1],shifts,g)+case[4:]
    ref=solve(modified)
    with patch.object(owner,"_PERIODIC_DENSE_NODES",0):
        got=solve(modified)
    assert got.winding_rank==2
    compare(got,ref)
    # Normalize the exact rank-null direction by the actual current scale;
    # this high-conductance case is many orders larger than the unit test.
    I=got.edge_current_A_per_lattice_V; null=np.array([-1.,-2.,1.])
    assert np.linalg.norm(I@null)/(np.linalg.norm(I)*np.linalg.norm(null)) < 1e-12


@pytest.mark.skipif(importlib.util.find_spec("pyamg") is None,reason="optional AMG unavailable")
def test_high_contrast_current_subspace_under_mixed_winding_basis():
    # Individual energy-normalized current columns can be nearly parallel.
    # Check every Euclidean current direction, independently of the owner gate.
    from scipy.sparse import coo_matrix
    n=7; N=n**3; contrast=250**2
    graph,cell,shifts,g,_=grid(n,contrast)
    T=np.array([[1,1,0],[250,-250,0],[0,0,1]],dtype=np.int64)
    transformed={eid:np.asarray(d)@T for eid,d in shifts.items()}
    got=owner.solve_periodic_linear_transport(graph,cell,transformed,g,length_unit="m")
    xyz=np.indices((n,n,n)).reshape(3,-1).T; rows=np.arange(N).reshape(n,n,n)
    ends=np.c_[np.tile(np.arange(N),3),np.concatenate([np.roll(rows,-1,axis=k).ravel() for k in range(3)])]
    B=coo_matrix((np.tile([-1.,1.],len(ends)),(np.repeat(np.arange(len(ends)),2),ends.ravel())),shape=(len(ends),N)).tocsr()
    directions,_,_=np.linalg.svd(got.edge_current_A_per_lattice_V,full_matrices=False)
    assert np.linalg.norm(B.T@directions,ord=2)<=2e-9
    axis=np.array([1.,1./contrast,1./250])
    expected=T.T@np.diag(n*axis)@T
    assert np.linalg.norm(got.lattice_conductance_S-expected)/np.linalg.norm(expected)<1e-8
