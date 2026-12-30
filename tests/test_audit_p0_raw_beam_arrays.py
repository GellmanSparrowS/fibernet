"""Raw BeamFrameFEM physical input admission and orientation invariance."""
import numpy as np
import pytest

from fibernet.sim.fem import BeamFrameFEM

E = .001  # N / µm²
R = 500.  # µm
EA = E * np.pi * R**2


def bar(dim, dtype=np.float64):
    x = np.zeros((2, dim), dtype=dtype)
    x[:, 0] = [10000, 20000]
    forces = np.zeros((2, dim))
    forces[1, 0] = 1.
    return np.array([[0], [1]]), x, np.array([R]), forces


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('reversed_edge', [False, True])
@pytest.mark.parametrize('dtype', [np.float64, np.float32, np.uint16, np.int16, np.int64])
def test_raw_integer_bar_matches_analytic_solution(dim, reversed_edge, dtype):
    edges, pos, radii, forces = bar(dim, dtype)
    if reversed_edge:
        edges = edges[::-1]
    solve = getattr(BeamFrameFEM(E=E), f'solve_{dim}d')
    raw = solve(edges, pos, radii, forces=forces, fixed_nodes=[0], damping=0)
    np.testing.assert_allclose(raw['u'][:, 0], [0, 10000/EA], rtol=1e-13, atol=0)
    np.testing.assert_allclose(raw['u'][:, 1:], 0, atol=1e-13)
    np.testing.assert_allclose(raw['sigma_axial'], [1/(np.pi*R**2)], rtol=1e-13, atol=0)
    np.testing.assert_allclose(raw['edge_forces'][:, 0], [1.], rtol=1e-13, atol=0)
    np.testing.assert_allclose(raw['reactions'][:, 0], [-1., 0], atol=1e-13)
    np.testing.assert_array_equal(pos[:, 0], [10000, 20000])


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('orientation', ['forward', 'reverse', 'random'])
def test_6x5_grid_node_displacements_and_every_bar_force(dim, orientation):
    x = np.array([(i*10000, j*10000, 0)[:dim] for i in range(6)
                  for j in range(5)], dtype=np.uint16)
    edges = np.array([(i*5+j, (i+1)*5+j) for i in range(5) for j in range(5)] +
                     [(i*5+j, i*5+j+1) for i in range(6) for j in range(4)]).T
    if orientation == 'reverse':
        edges = edges[::-1]
    if orientation == 'random':
        reversed_edges = np.random.default_rng(42).random(edges.shape[1]) < .5
        edges[:, reversed_edges] = edges[::-1, reversed_edges]
    forces = np.zeros(x.shape)
    forces[-5:, 0] = 1
    radii = np.full(edges.shape[1], R)
    raw = getattr(BeamFrameFEM(E=E), f'solve_{dim}d')(
        edges, x, radii, forces=forces, fixed_nodes=list(range(5)), damping=0)
    np.testing.assert_allclose(raw['u'][:, 0], x[:, 0]/EA, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(raw['u'][:, 1:], 0, atol=1e-10)
    np.testing.assert_allclose(raw['edge_forces'][:25, 0], 1, atol=1e-12)
    np.testing.assert_allclose(raw['edge_forces'][25:, :], 0, atol=1e-10)
    np.testing.assert_allclose(raw['reactions'][:5, 0], -1, atol=1e-12)
    np.testing.assert_allclose(raw['reactions'][5:, :dim], 0, atol=1e-12)
    # Moments have units N·µm; 1e−8 N·µm = 1e−12 of F×L.
    np.testing.assert_allclose(raw['reactions'][5:, dim:], 0, atol=1e-8)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('which', ['masked_pos', 'bad_pos_shape', 'inf_pos',
    'inexact_pos', 'masked_force_pos', 'masked_force_neg', 'inf_force',
    'masked_prescribed', 'masked_scalar_prescribed', 'nan_prescribed',
    'masked_edges', 'fractional_edges', 'negative_edges', 'outside_edges',
    'float_inf_edges', 'bool_edges'])
def test_invalid_raw_arrays_rejected_before_assembly(dim, which, monkeypatch):
    edges, pos, radii, forces = bar(dim)
    prescribed = {}
    if which == 'masked_pos':
        pos = np.ma.array(pos, mask=False)
        pos.mask[1, 0] = True
    if which == 'bad_pos_shape':
        pos = np.zeros((2, dim+1))
    if which == 'inf_pos':
        pos[1, 0] = np.inf
    if which == 'inexact_pos':
        pos = pos.astype(np.uint64)
        pos[:, 0] = [2**53, 2**53+1]
    if which.startswith('masked_force'):
        forces[1, 0] = 1 if which.endswith('pos') else -1
        forces = np.ma.array(forces, mask=False)
        forces.mask[1, 0] = True
    if which == 'inf_force':
        forces[1, 0] = np.inf
    if which == 'masked_prescribed':
        prescribed = {1: np.ma.array([1.,0.], mask=[True,False])}
    if which == 'masked_scalar_prescribed':
        prescribed = {1: [np.ma.masked, 0.]}
    if which == 'nan_prescribed':
        prescribed = {1: [float('nan'), 0.]}
    if which == 'masked_edges':
        edges = np.ma.array(edges, mask=[[False],[True]])
    if which == 'fractional_edges':
        edges = np.array([[.2], [1.9]])
    if which == 'negative_edges':
        edges = np.array([[-1],[1]])
    if which == 'outside_edges':
        edges = np.array([[0],[2]])
    if which == 'float_inf_edges':
        edges = np.array([[0.],[np.inf]])
    if which == 'bool_edges':
        edges = np.array([[False],[True]])
    fem = BeamFrameFEM(E=E)
    def forbidden(*args, **kwargs):
        pytest.fail('invalid input reached stiffness assembly')
    monkeypatch.setattr(fem, '_snapshot_edge_materials', forbidden)
    with pytest.raises(ValueError):
        getattr(fem, f'solve_{dim}d')(edges, pos, radii, forces=forces,
            fixed_nodes=[0], prescribed_disp=prescribed, damping=0)


@pytest.mark.parametrize('dim', [2, 3])
def test_exact_large_integer_coordinates_and_empty_force(dim):
    edges, pos, radii, forces = bar(dim, np.uint64)
    pos[:, 0] += 2**54  # Both integers exactly representable; no blanket 2**53 limit.
    solve = getattr(BeamFrameFEM(E=E), f'solve_{dim}d')
    raw = solve(edges, pos, radii, forces=forces, fixed_nodes=[0], damping=0)
    assert raw['u'][1, 0] == pytest.approx(10000/EA)
    empty = solve(edges, pos, radii, fixed_nodes=[0], damping=0)
    np.testing.assert_array_equal(empty['u'], 0)
    np.testing.assert_array_equal(empty['reactions'], 0)


@pytest.mark.parametrize('dim', [2, 3])
def test_cpu_torch_uint16_raw_reversal(dim):
    torch = pytest.importorskip('torch')
    edges, pos, radii, forces = bar(dim, np.uint16)
    args = [torch.from_numpy(v.copy()) for v in (edges[::-1], pos, radii)]
    raw = getattr(BeamFrameFEM(E=E), f'solve_{dim}d')(
        *args, forces=torch.from_numpy(forces), fixed_nodes=[0], damping=0)
    assert raw['u'][1, 0] == pytest.approx(10000/EA)
    assert raw['sigma_axial'][0] == pytest.approx(1/(np.pi*R**2))


def test_integer_2d_builder_and_incremental_positions_use_safe_float():
    edges, pos, radii, _ = bar(2, np.uint16)
    fem = BeamFrameFEM(E=E)
    K, _ = fem.build_stiffness_2d(edges[::-1], pos, radii)
    expected, _ = fem.build_stiffness_2d(edges, pos.astype(float), radii)
    np.testing.assert_allclose(K.toarray(), expected.toarray(), rtol=1e-14, atol=1e-14)
    kw = dict(prescribed_disp={1: (1., 0.)}, fixed_nodes=[0],
              n_steps=1, max_iter=1, damping=0, allow_unverified=True)
    raw = fem.solve_2d_nonlinear(edges[::-1], pos, radii, **kw)
    ref = fem.solve_2d_nonlinear(edges, pos.astype(float), radii, **kw)
    np.testing.assert_allclose(raw['u'], ref['u'], atol=1e-14)
    np.testing.assert_allclose(raw['sigma_axial'], ref['sigma_axial'], atol=1e-14)


@pytest.mark.parametrize('dim', [2, 3])
def test_mixed_integer_float_coordinates_cannot_hide_precision_loss(dim):
    edges, pos, radii, forces = bar(dim)
    solve = getattr(BeamFrameFEM(E=E), f'solve_{dim}d')
    x = [[2**54+1] + [0.]*(dim-1), [float(2**54+4)] + [0.]*(dim-1)]
    with pytest.raises(ValueError, match='exactly in float64'):
        solve(edges, x, radii, forces=forces, fixed_nodes=[0], damping=0)
    x[0][0] = 2**54
    raw = solve(edges, x, radii, forces=forces, fixed_nodes=[0], damping=0)
    assert raw['u'][1, 0] == pytest.approx(4/EA)
