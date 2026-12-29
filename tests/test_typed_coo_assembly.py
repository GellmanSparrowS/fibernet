"""Exercise 3-D sparse assembly with zero, repeated and unordered edge rows."""
import numpy as np
import pytest
from scipy import sparse
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.core.material import Material


def _matrix(model, points, edges, radii, retained, materials=None):
    return model._assemble_3d_physical_stiffness(
        edges, points, radii, materials, retained, 6 * len(points))


def test_3d_assembly_retains_parallel_edges_and_caller_row_order(monkeypatch):
    rng = np.random.default_rng(177)
    points = rng.uniform(-1., 1., size=(9, 3))
    # Reversed parallel rows, a duplicate retained row, a self-edge and
    # arbitrary ordering; distinct material and radius values per input row.
    edges = np.array([[0, 2, 1, 5, 6, 2, 4, 7], [2, 0, 5, 6, 0, 2, 7, 4]])
    radii = np.linspace(.02, .05, edges.shape[1])
    materials = [Material(youngs_modulus=2.e5 + 1.e4*k, poissons_ratio=.2 + .01*k)
                 for k in range(edges.shape[1])]
    retained = np.array([7, 0, 1, 3, 3, 5, 6, 2, 4])
    model = BeamFrameFEM(2.e5, .3)
    # Capture input COO triplets before sparse sorting changes the summation
    # order. This test checks the storage/assembly contract, not sparse sort
    # equivalence for independently canonicalized element matrices.
    original_coo = sparse.coo_matrix
    captured = []
    def capture(arg, *args, **kwargs):
        value, (row, col) = arg
        captured.append(tuple(np.asarray(v).copy() for v in (row, col, value)))
        return original_coo(arg, *args, **kwargs)
    monkeypatch.setattr(sparse, "coo_matrix", capture)
    assembled = _matrix(model, points, edges, radii, retained, materials)
    actual = captured.pop()
    for e in retained:
        _matrix(model, points, edges, radii, [e], materials)
    expected_rows, expected_cols, expected_values = (np.concatenate(parts) for parts in zip(*captured))
    for got, expected in zip(actual, (expected_rows, expected_cols, expected_values)):
        np.testing.assert_array_equal(got, expected)
    expected = original_coo((expected_values, (expected_rows, expected_cols)), shape=assembled.shape).tocsr()
    np.testing.assert_array_equal(assembled.indptr, expected.indptr)
    np.testing.assert_array_equal(assembled.indices, expected.indices)
    np.testing.assert_array_equal(assembled.data, expected.data)
    assert assembled.has_canonical_format


def test_3d_assembly_empty_and_degenerate_rows():
    p = np.array([[0., 0., 0.], [0., 0., 0.], [1.e-14, 0., 0.]])
    m = BeamFrameFEM(2.e5, .3)
    e = np.array([[0, 1], [1, 2]])
    r = np.array([.02, .03])
    for selected in ([], [0], [1, 0, 1]):
        K = _matrix(m, p, e, r, selected)
        assert K.shape == (18, 18) and K.nnz == 0
        assert K.has_canonical_format


def test_3d_single_axial_beam_stiffness_and_force_conservation():
    m = BeamFrameFEM(2.e5, .3)
    L, r = .7, .025
    p = np.array([[0., 0., 0.], [L, 0., 0.]])
    e = np.array([[0], [1]])
    K = _matrix(m, p, e, np.array([r]), [0])
    ka = m.E * np.pi * r*r / L
    u = np.zeros(12); u[6] = 1.e-3
    f = K @ u
    expected = np.zeros(12); expected[[0, 6]] = [-ka * u[6], ka * u[6]]
    np.testing.assert_allclose(f, expected, rtol=1.e-14, atol=1.e-15)
    assert float(u @ f) == pytest.approx(ka * u[6]**2, rel=1.e-14)
