"""Independent direct sparse frame controls for physical default and support."""
import numpy as np
import pytest
from fibernet.ml.beam_frame_fem_sparse import SparseBeamFrameFEM

@pytest.mark.parametrize('dim', [2, 3])
def test_default_cantilever_without_artificial_stiffness(dim):
    x = np.zeros((2,dim))
    x[1,0] = .01
    r = 3e-5
    E = 1e6
    f = np.zeros_like(x)
    f[1,1] = 1e-9
    solve = getattr(SparseBeamFrameFEM(E=E), f'solve_{dim}d')
    result = solve(np.array([[0],[1]]), x, [r], f, [0])
    I = np.pi*r**4/4
    assert result[0][1,1] == pytest.approx(f[1,1]*.01**3/(3*E*I), rel=1e-10)
    with pytest.raises(ValueError, match='damping=0'):
        solve(np.array([[0],[1]]), x, [r], f, [0], damping=1e-6)

@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('load', [0., 1e-6])
def test_floating_component_rejected_even_without_load(dim, load):
    x = np.zeros((4,dim))
    x[:,0] = [0, .01, .02, .03]
    f = np.zeros_like(x)
    f[3,0] = load
    solve = getattr(SparseBeamFrameFEM(E=1e6), f'solve_{dim}d')
    with pytest.raises(ValueError, match='rigid-body'):
        solve(np.array([[0,2],[1,3]]), x, [3e-5]*2, f, [0])

@pytest.mark.parametrize('dim', [2,3])
def test_all_fixed_and_bad_material(dim):
    x = np.zeros((2,dim))
    x[1,0] = .01
    f = np.ones_like(x)
    solve = getattr(SparseBeamFrameFEM(E=1e6), f'solve_{dim}d')
    result = solve(np.array([[0],[1]]),x,[3e-5],f,[0,1])
    assert np.all(result[0] == 0)
    with pytest.raises(ValueError, match='E must'):
        SparseBeamFrameFEM(E=-1)
