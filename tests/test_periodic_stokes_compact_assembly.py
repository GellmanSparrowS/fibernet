"""Keep optional AMG assembly compact without changing the direct or wall path."""
from dataclasses import replace
import numpy as np
import pytest
from fibernet.examples.tet4_periodic_pore import bundle
from fibernet.sim import tet4_pore as pore
KW = dict(viscosity_Pa_s=.001, pressure_gradient_Pa_per_m=-500.)
AMG = dict(solver="amg-minres", workspace_limit_bytes=1024**3)

@pytest.mark.parametrize("reordered", [False, True])
def test_amg_reduces_before_triplication_and_matches_direct(monkeypatch, reordered):
    pytest.importorskip("skfem"); pytest.importorskip("pyamg")
    b = bundle()
    if reordered:
        rng = np.random.default_rng(82)
        p = rng.permutation(len(b.node_ids))
        inv = np.empty_like(p); inv[p] = np.arange(len(p))
        c = rng.permutation(len(b.cell_ids))
        b = replace(b, points=b.points[p], node_ids=b.node_ids[p],
                    tetrahedra=inv[b.tetrahedra[c]], cell_ids=b.cell_ids[c],
                    material_ids=b.material_ids[c])
    shapes=[]
    real=pore.bmat
    def capture(*args, **kwargs):
        matrix=real(*args, **kwargs)
        shapes.append(matrix.shape)
        return matrix
    monkeypatch.setattr(pore, "bmat", capture)
    d=pore.solve_x_periodic_stokes(b, **KW)
    assert any(x[0] == d.velocity_dofs + len(b.node_ids) for x in shapes)
    shapes.clear()
    z=pore.solve_x_periodic_stokes(b, **KW, **AMG)
    # No full velocity/pressure saddle matrix in the compact AMG route.
    assert shapes and all(x[0] < z.velocity_dofs + len(b.node_ids) for x in shapes)
    assert z.axial_flow_m3_s < 0
    np.testing.assert_allclose(z.axial_flow_m3_s, d.axial_flow_m3_s, rtol=1e-9)
    np.testing.assert_allclose(z.cap_flow_m3_s, d.cap_flow_m3_s, rtol=1e-9)
    assert z.original_relative_residual < 1e-8
    assert z.continuity_relative_error < 1e-8
    assert abs(z.power_relative_error) < 1e-8

def test_amg_wall_callback_retains_full_unreduced_matrix():
    pytest.importorskip("skfem"); pytest.importorskip("pyamg")
    b=bundle()
    def capture(result, context):
        full=result.velocity_dofs + len(b.node_ids)
        M=context["M"]; rhs=context["rhs"]; reconstructed=context["reconstructed"]
        assert M.shape == (full, full) and rhs.shape == reconstructed.shape == (full,)
        assert np.all(np.isfinite(M.data)) and np.all(np.isfinite(M@reconstructed-rhs))
        return result
    a=pore.solve_x_periodic_stokes(b, **KW, **AMG)
    z=pore._solve_x_periodic_stokes(b, **KW, **AMG, _wall_load_callback=capture)
    np.testing.assert_allclose(z.axial_flow_m3_s, a.axial_flow_m3_s, rtol=1e-9)
    np.testing.assert_allclose(z.cap_flow_m3_s, a.cap_flow_m3_s, rtol=1e-9)
    assert z.original_relative_residual < 1e-8 and z.continuity_relative_error < 1e-8
