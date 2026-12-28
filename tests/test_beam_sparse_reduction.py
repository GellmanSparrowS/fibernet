"""Physical and allocation regressions for sparse principal submatrices."""
import numpy as np
import pytest
from scipy import sparse

from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.ml.beam_frame_fem_sparse import SparseBeamFrameFEM


@pytest.mark.parametrize('dimension', [2, 3])
@pytest.mark.parametrize('solver_class', [BeamFrameFEM, SparseBeamFrameFEM])
def test_beam_constraints_do_not_construct_cartesian_indices(dimension, solver_class, monkeypatch):
    # 6x5 uniform grid; every horizontal beam carries 1 N, vertical beams 0.
    nx, ny = 6, 5
    x = np.zeros((nx * ny, dimension))
    x[:, 0] = np.repeat(np.arange(nx), ny)
    x[:, 1] = np.tile(np.arange(ny), nx)
    ids = np.arange(nx * ny).reshape(nx, ny)
    horizontal = np.stack([ids[:-1].ravel(), ids[1:].ravel()])
    vertical = np.stack([ids[:, :-1].ravel(), ids[:, 1:].ravel()])
    edges = np.concatenate([horizontal, vertical], axis=1)
    flip = np.random.default_rng(17).random(edges.shape[1]) < .5
    edges[:, flip] = edges[::-1, flip]
    forces = np.zeros_like(x)
    forces[-ny:, 0] = 1.
    original_getitem = sparse.csr_matrix.__getitem__

    def no_cartesian_broadcast(matrix, key):
        if (isinstance(key, tuple) and len(key) == 2
                and all(isinstance(v, np.ndarray) and v.ndim > 1 for v in key)):
            pytest.fail('Cartesian advanced indexing allocates quadratic dense indices')
        return original_getitem(matrix, key)

    monkeypatch.setattr(sparse.csr_matrix, '__getitem__', no_cartesian_broadcast)
    E, radius = 100., .1
    area = np.pi * radius**2
    raw = getattr(solver_class(E=E), f'solve_{dimension}d')(
        edges, x, np.full(edges.shape[1], radius), forces=forces,
        fixed_nodes=list(range(ny)), damping=0.)
    if isinstance(raw, dict):
        u, stress = raw['u'], raw['sigma_axial']
        np.testing.assert_allclose(raw['reactions'][:ny, 0], -1., atol=1e-10)
    else:
        u, stress, _, _ = raw
    np.testing.assert_allclose(u[:, 0], x[:, 0] / (E * area), atol=1e-10)
    np.testing.assert_allclose(u[:, 1:], 0., atol=1e-10)
    np.testing.assert_allclose(stress[:horizontal.shape[1]], 1. / area, atol=1e-10)
    np.testing.assert_allclose(stress[horizontal.shape[1]:], 0., atol=1e-10)
