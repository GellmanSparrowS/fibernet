"""Explicit sparse beam compatibility entry uses safe shared row admission."""
import numpy as np
import pytest

from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.ml.beam_frame_fem_sparse import SparseBeamFrameFEM
from fibernet.core._fem_row_identity import BoundFEMForces

E = .001  # N/µm²
R = 500.  # µm
EA = E * np.pi * R**2


def bar(dim, dtype=np.float64):
    pos = np.zeros((2, dim), dtype=dtype)
    pos[:, 0] = (10000, 20000)
    forces = np.zeros((2, dim))
    forces[1, 0] = 1.
    return np.array([[0], [1]]), pos, np.array([R]), forces


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('dtype', [np.float64, np.float32, np.uint16, np.int16, np.int64])
@pytest.mark.parametrize('reverse', [False, True])
def test_sparse_bar_matches_analytic_value(dim, dtype, reverse):
    edges, pos, rad, f = bar(dim, dtype)
    if reverse:
        edges = edges[::-1]
    solve = getattr(SparseBeamFrameFEM(E=E), f'solve_{dim}d')
    out = solve(edges, pos, rad, f, [0], damping=0)
    assert isinstance(out, tuple) and len(out) == 4
    u, sigma, moments, kept = out
    np.testing.assert_allclose(u[:, 0], [0,10000/EA], rtol=1e-13)
    np.testing.assert_array_equal(u[:, 1:], 0.)
    np.testing.assert_allclose(sigma, [1/(np.pi*R**2)], rtol=1e-13)
    np.testing.assert_array_equal(kept, [0])
    if dim == 3:
        assert moments is None
    else:
        np.testing.assert_array_equal(moments, 0.)


@pytest.mark.parametrize('dim',[2,3])
@pytest.mark.parametrize('orientation',['forward','reverse','random'])
def test_sparse_grid_matches_analytic_nodewise_solution(dim, orientation):
    x = np.array([(i*10000, j*10000, 0)[:dim]
                  for i in range(6) for j in range(5)], dtype=np.uint16)
    e = np.array([(i*5+j,(i+1)*5+j) for i in range(5) for j in range(5)] +
                 [(i*5+j,i*5+j+1) for i in range(6) for j in range(4)]).T
    if orientation == 'reverse':
        e = e[::-1]
    if orientation == 'random':
        rev = np.random.default_rng(42).random(e.shape[1]) < .5
        e[:,rev] = e[::-1,rev]
    f = np.zeros(x.shape)
    f[-5:,0] = 1.
    solve = getattr(SparseBeamFrameFEM(E=E),f'solve_{dim}d')
    u, sigma, moments, kept = solve(e,x,np.full(e.shape[1],R),f,list(range(5)),damping=0)
    np.testing.assert_allclose(u[:,0], x[:,0]/EA, atol=1e-10, rtol=1e-12)
    np.testing.assert_allclose(u[:,1:], 0, atol=1e-10)
    np.testing.assert_allclose(sigma[:25]*np.pi*R**2,1.,atol=1e-12)
    np.testing.assert_allclose(sigma[25:]*np.pi*R**2,0.,atol=1e-12)
    np.testing.assert_array_equal(kept,np.arange(e.shape[1]))


@pytest.mark.parametrize('dim',[2,3])
@pytest.mark.parametrize('which', ['masked_pos','bad_pos_shape','inexact_pos',
    'inf_pos','masked_force_pos','masked_force_neg','inf_force','force_shape',
    'masked_edges','fractional_edges','negative_edges','outside_edges',
    'masked_radius','fixed_fractional','fixed_outside','fixed_masked','prepared_wrong_order'])
def test_invalid_sparse_rows_are_rejected_before_assembly(dim, which, monkeypatch):
    e,x,r,f=bar(dim)
    fixed=[0]
    if which=='masked_pos':
        x=np.ma.array(x,mask=False);x.mask[1,0]=True
    if which=='bad_pos_shape':
        x=np.zeros((2,dim+1))
    if which=='inexact_pos':
        x=x.astype(np.uint64);x[:,0]=[2**53,2**53+1]
    if which=='inf_pos':
        x[1,0]=np.inf
    if which.startswith('masked_force'):
        f[1,0]=1. if which.endswith('pos') else -1.
        f=np.ma.array(f,mask=False);f.mask[1,0]=True
    if which=='inf_force':
        f[1,0]=np.inf
    if which=='force_shape':
        f=np.zeros((2,dim+1))
    if which=='masked_edges':
        e=np.ma.array(e,mask=[[False],[True]])
    if which=='fractional_edges':
        e=np.array([[.2],[1.9]])
    if which=='negative_edges':
        e=np.array([[-1],[1]])
    if which=='outside_edges':
        e=np.array([[0],[2]])
    if which=='masked_radius':
        r=np.ma.array(r,mask=[True])
    if which=='fixed_fractional':
        fixed=[.2]
    if which=='fixed_outside':
        fixed=[2]
    if which=='fixed_masked':
        fixed=np.ma.array([0],mask=[True])
    if which=='prepared_wrong_order':
        f=BoundFEMForces(f,x);x=x[::-1]
    fem=SparseBeamFrameFEM(E=E)
    def forbidden(*args,**kwargs):
        pytest.fail('Invalid raw input reached assembly')
    monkeypatch.setattr(fem,'section_properties',forbidden)
    monkeypatch.setattr(fem,'build_sparse_stiffness_2d',forbidden)
    with pytest.raises(ValueError):
        getattr(fem,f'solve_{dim}d')(e,x,r,f,fixed,damping=0)


def test_direct_sparse_builder_safe_and_rejects_fractional_edges():
    e,x,r,_=bar(2,np.uint16)
    fem=SparseBeamFrameFEM(E=E)
    K,kept=fem.build_sparse_stiffness_2d(e[::-1],x,r)
    ref,ref_kept=fem.build_sparse_stiffness_2d(e,x.astype(float),r)
    np.testing.assert_array_equal(K.toarray(),ref.toarray())
    np.testing.assert_array_equal(kept,ref_kept)
    with pytest.raises(ValueError,match='edge_index'):
        fem.build_sparse_stiffness_2d(np.array([[.2],[1.9]]),x,r)


@pytest.mark.parametrize('dim',[2,3])
def test_sparse_cpu_torch_uint16_reversed(dim):
    torch=pytest.importorskip('torch')
    e,x,r,f=bar(dim,np.uint16)
    solve=getattr(SparseBeamFrameFEM(E=E),f'solve_{dim}d')
    u,sigma,_,_=solve(*(torch.from_numpy(a.copy()) for a in [e[::-1],x,r,f]),
                     torch.tensor([0]),damping=0)
    assert u[1,0]==pytest.approx(10000/EA)
    assert sigma[0]==pytest.approx(1/(np.pi*R**2))


@pytest.mark.parametrize('dim',[2,3])
def test_valid_integer_radius_and_zero_load(dim):
    e,x,r,f=bar(dim,np.uint16)
    r=r.astype(np.uint16)
    fem=SparseBeamFrameFEM(E=E)
    assert fem.section_properties(r[0])=={k:v for k,v in BeamFrameFEM.section_properties(r[0]).items() if k!='r'}
    solve=getattr(fem,f'solve_{dim}d')
    raw=solve(e,x,r,f,[0],damping=0)
    assert raw[0][1,0]==pytest.approx(10000/EA)
    for zero in (None,np.zeros_like(f)):
        u,sigma,_,_=solve(e,x,r,zero,[0],damping=0)
        np.testing.assert_array_equal(u,0)
        np.testing.assert_array_equal(sigma,0)


@pytest.mark.parametrize('dim',[2,3])
def test_parallel_and_deduplicated_tuple_contract(dim):
    e,x,r,f=bar(dim)
    e=np.concatenate([e,e[::-1]],axis=1); r=np.repeat(r,2)
    solve=getattr(SparseBeamFrameFEM(E=E),f'solve_{dim}d')
    both=solve(e,x,r,f,[0],damping=0)
    one=solve(e,x,r,f,[0],damping=0,deduplicate=True)
    np.testing.assert_allclose(both[0]*2,one[0],rtol=1e-13)
    np.testing.assert_array_equal(both[3],[0,1])
    np.testing.assert_array_equal(one[3],[0])
