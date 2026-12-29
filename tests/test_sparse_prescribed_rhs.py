"""Preserve nonzero displacement lifting while avoiding repeated densification."""
import numpy as np
import pytest
from scipy import sparse
import fibernet.ml.beam_frame_fem as frame


def legacy(K, force, prescribed):
    rhs = force.copy()
    for dof, value in prescribed.items():
        if value != 0.0:
            rhs -= K[:, dof].toarray().flatten() * value
    return rhs


def fixture(n=100):
    rng = np.random.default_rng(893)
    A = sparse.random(n, n, density=.08, format="csr", random_state=rng,
                      data_rvs=lambda m: rng.normal(size=m))
    A = (A + A.T + sparse.eye(n)).tocsr()
    # SciPy sparse addition need not preserve sorted/canonical CSR across
    # versions. The fast-path fixture must explicitly satisfy its contract.
    A.sum_duplicates()
    A.sort_indices()
    force = rng.normal(size=n)
    prescribed = {int(i): float(rng.normal()) for i in rng.permutation(n)}
    return A, force, prescribed


def test_ordered_sparse_lifting_without_dense_columns(monkeypatch):
    A, force, prescribed = fixture()
    expected = legacy(A, force, prescribed)
    assert A.has_canonical_format and A.dtype == force.dtype == np.dtype(np.float64)
    one = np.float64(1.0)
    eps = np.float64(np.finfo(np.float64).eps)
    assert np.add(one, eps / 2) == one and np.subtract(one, eps / 4) == one

    def forbidden(*args, **kwargs):
        raise AssertionError("large canonical prescribed RHS must not densify columns")

    with monkeypatch.context() as patch:
        patch.setattr(type(A), "toarray", forbidden)
        actual = frame._ordered_prescribed_rhs(A, force, prescribed)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))


def test_lifting_in_no_gradual_underflow_mode(monkeypatch):
    A, force, prescribed = fixture()
    expected = legacy(A, force, prescribed)
    from fibernet.sim import _roundoff

    def no_gradual():
        raise ArithmeticError("simulated FTZ/DAZ mode")

    def forbidden(*args, **kwargs):
        raise AssertionError("normal finite lifting must remain sparse in FTZ/DAZ")

    with monkeypatch.context() as patch:
        patch.setattr(_roundoff, "_require_gradual_underflow", no_gradual)
        patch.setattr(type(A), "toarray", forbidden)
        actual = frame._ordered_prescribed_rhs(A, force, prescribed)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_no_gradual_exception_restarts_original_dense_lifting(monkeypatch):
    A, force, prescribed = fixture()
    from fibernet.sim import _roundoff

    def no_gradual():
        raise ArithmeticError("simulated FTZ/DAZ mode")

    # First sparse update would generate a negative subnormal in gradual
    # arithmetic, or a negative zero when FTZ is enabled. Later implicit
    # zeros must retain the original dense sign behavior.
    A = sparse.eye(100, format="csr", dtype=np.float64)
    prescribed = {int(i): 1. for i in range(100)}
    prescribed[0] = 1.0
    prescribed[1] = -1.0
    force = np.ones(100)
    # Two adjacent *normal* numbers just above DBL_MIN differ by MIN_SUBNORMAL.
    tiny = np.finfo(np.float64).tiny
    A.data[0] = np.nextafter(tiny, np.inf)
    force[0] = tiny
    expected = legacy(A, force, prescribed)
    original_toarray = type(A).toarray
    calls = []

    def observed(self, *args, **kwargs):
        calls.append(self.shape)
        return original_toarray(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_roundoff, "_require_gradual_underflow", no_gradual)
        patch.setattr(type(A), "toarray", observed)
        actual = frame._ordered_prescribed_rhs(A, force, prescribed)
    assert len(calls) == len(prescribed)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_no_gradual_stored_subnormal_coefficient_retains_dense_conversion(monkeypatch):
    from fibernet.sim import _roundoff
    A = sparse.eye(20, format="csr", dtype=np.float64)
    # Construct stored subnormal via bits, unaffected by DAZ comparisons.
    A.data.view(np.uint64)[0] = np.uint64(0x000fffffffffffff)
    force = np.ones(20)
    prescribed = {i: 1. for i in range(20)}
    prescribed[0] = 1e308
    expected = legacy(A, force, prescribed)
    original = type(A).toarray
    calls = []

    def no_gradual():
        raise ArithmeticError("simulated FTZ/DAZ mode")

    def observed(self, *args, **kwargs):
        calls.append(self.shape)
        return original(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_roundoff, "_require_gradual_underflow", no_gradual)
        patch.setattr(type(A), "toarray", observed)
        actual = frame._ordered_prescribed_rhs(A, force, prescribed)
    assert len(calls) == len(prescribed)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("kind", ["small", "zero", "negative_zero", "noncanonical", "unsorted", "subnormal"])
def test_prescribed_rhs_retains_order_and_legacy_special_cases(kind):
    A, force, prescribed = fixture()
    if kind == "small":
        prescribed = dict(list(prescribed.items())[:4])
    elif kind == "zero":
        prescribed = dict.fromkeys(prescribed, 0.0)
    elif kind == "negative_zero":
        force[::3] = -0.0
    elif kind == "subnormal":
        force[::2] = 0.0
        prescribed = {k: np.nextafter(0., 1.) * (-1 if k % 2 else 1) for k in prescribed}
    elif kind == "unsorted":
        A = A.copy()
        for start, stop in zip(A.indptr[:-1], A.indptr[1:]):
            A.data[start:stop] = A.data[start:stop][::-1]
            A.indices[start:stop] = A.indices[start:stop][::-1]
        A.has_sorted_indices = False
        A.has_canonical_format = False
    elif kind == "noncanonical":
        A = sparse.csr_matrix((np.array([1., -1., 2.]), np.array([0, 0, 1]),
                              np.r_[0, 3, np.full(A.shape[0]-1, 3)]), shape=A.shape)
    expected = legacy(A, force, prescribed)
    actual = frame._ordered_prescribed_rhs(A, force, prescribed)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))


@pytest.mark.parametrize("dim,n", [(2, 8), (3, 4)])
def test_whole_network_raw_beam_result_parity(monkeypatch, dim, n):
    rng = np.random.default_rng(76)
    xyz = np.indices((n,) * dim).reshape(dim, -1).T
    points = (xyz + rng.uniform(-.03, .03, xyz.shape)) * 20e-6
    indices = np.arange(len(xyz)).reshape((n,) * dim)
    directions = [(1,0),(0,1),(1,1),(1,-1)] if dim == 2 else [
        (1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1)]
    edges = []
    for direction in directions:
        dest = xyz + direction
        valid = np.all((dest >= 0) & (dest < n), axis=1)
        edges.extend(zip(np.flatnonzero(valid), indices[tuple(dest[valid].T)]))
    edge = np.asarray(edges, dtype=np.int64).T
    radii = 1e-6 * rng.uniform(.9, 1.1, edge.shape[1])
    fixed = list(map(int, np.flatnonzero(xyz[:,0] == 0)))
    loads = list(map(int, np.flatnonzero(xyz[:,0] == n-1)))
    displacement = [2e-8,-3e-8] if dim == 2 else [2e-8,-3e-8,1e-8,.001,-.001,.002]
    prescribed = {i: displacement for i in loads}
    kw = dict(forces=rng.normal(size=(len(points),dim))*1e-11,
              fixed_nodes=fixed,prescribed_disp=prescribed,damping=0.)
    if dim == 3:
        kw['moments'] = rng.normal(size=(len(points),3))*1e-16
    solver = frame.BeamFrameFEM(2e6,.3)
    solve = solver.solve_2d if dim == 2 else solver.solve_3d
    with monkeypatch.context() as patch:
        patch.setattr(frame, "_ordered_prescribed_rhs", legacy)
        expected = solve(edge, points, radii, **kw)
    actual = solve(edge, points, radii, **kw)
    for key in ('u','reactions','sigma_axial','sigma_bending','sigma_total','edge_forces','node_stress','edge_list'):
        np.testing.assert_array_equal(actual[key], expected[key])
    assert actual['beam_energy'] == expected['beam_energy']
