from dataclasses import replace

import numpy as np
import pytest

from fibernet.examples.tet4_solid_to_pore_flow import _grip_case, _scaffold_voxels, _voxel_bundle, bundle
from fibernet.sim import tet4_open_stokes as flow
from fibernet.sim.tet4_pore_interface import prepare_conforming_pore_wall


@pytest.mark.parametrize("path", ["matched", "renumbered", "failed_guess"])
def test_open_pressure_matched_solve_is_checked_and_falls_back(path, monkeypatch):
    pytest.importorskip("ngsolve")
    pytest.importorskip("pyamg")
    s = _voxel_bundle(_scaffold_voxels(), elastic_modulus=1e9)
    p = bundle()
    w = prepare_conforming_pore_wall(s, p, solver="cg")
    motion = s.points * np.array([2e-7,-1e-7,1e-7])
    q = w.deform(motion, node_ids=s.node_ids)
    if path == "renumbered":
        q = replace(q, node_ids=q.node_ids+2**30)
    calls = []
    original = flow._minres_with_continuity_retry
    def checked(*args, x0=None, **kwargs):
        calls.append(x0 is not None)
        if x0 is not None and path == "failed_guess":
            raise ValueError("simulated local warm guess failure")
        return original(*args, x0=x0, **kwargs)
    monkeypatch.setattr(flow, "_minres_with_continuity_retry", checked)
    opts = dict(viscosity_Pa_s=.001, pressure_drop_Pa=.0035, include_quadratic_velocity=True)
    baseline, after = flow.solve_matched_open_pressure_stokes(p, q, **opts)
    assert calls == {"matched":[False,True],"renumbered":[False,False],
                     "failed_guess":[False,True,False]}[path]
    standalone = flow.solve_open_pressure_stokes(q, **opts)
    assert after.axial_flow_m3_s == pytest.approx(standalone.axial_flow_m3_s, rel=1e-8, abs=0.)
    assert baseline.cap_mass_relative_error<1e-8 and after.cap_mass_relative_error<1e-8
    assert after.dissipation_relative_error<1e-8
    np.testing.assert_array_equal(after.node_ids,q.node_ids)
    np.testing.assert_array_equal(after.quadratic_velocity.source_node_ids,
                                  standalone.quadratic_velocity.source_node_ids)
    v=standalone.velocity_at_vertices_m_s
    np.testing.assert_allclose(after.velocity_at_vertices_m_s,v,rtol=0,atol=1e-6*np.max(abs(v)))


def test_native_open_pressure_flow_scales_after_actual_solid_deformation():
    pytest.importorskip("ngsolve")
    solid = _voxel_bundle(_scaffold_voxels(), elastic_modulus=1e9)
    pore = bundle()
    drop = .0035

    def measure(size, unit, from_mm):
        s, p = (
            replace(mesh, points=mesh.points * size * from_mm, length_unit=unit)
            for mesh in (solid, pore)
        )
        wall = prepare_conforming_pore_wall(s, p)
        _, _, fixed, imposed = _grip_case(s, 2e-6 * size)
        _, moved = wall.solve_static_and_deform(
            s, forces_by_id={}, fixed_dofs_by_id=fixed,
            prescribed_displacements_m_by_id=imposed,
        )
        out = []
        for mesh in (p, moved):
            result = flow.solve_open_pressure_stokes(
                mesh, viscosity_Pa_s=.001, pressure_drop_Pa=drop, solver="direct",
            )
            np.testing.assert_array_equal(result.node_ids, pore.node_ids)
            assert result.cap_mass_relative_error < 1e-8
            assert result.dissipation_relative_error < 1e-8
            out.append([result.axial_flow_m3_s, *result.outward_cap_flow_m3_s,
                        result.dissipated_power_W])
        return np.asarray(out)

    base = measure(1., "mm", 1.)
    assert 0. < base[1, 0] < base[0, 0]
    assert base[0, 1] < 0. < base[0, 2]
    np.testing.assert_allclose(measure(1., "m", 1e-3), base, rtol=3e-8, atol=0.)
    size = 1.55
    # At fixed pressure drop, both cap flux and dissipation scale as length cubed.
    np.testing.assert_allclose(measure(size, "mm", 1.) / base, size**3, rtol=3e-8)


@pytest.mark.parametrize("shape,max_coarse", [((3, 3), 12), ((24, 24), 12)])
def test_single_velocity_vcycle_matches_public_pyamg(shape, max_coarse):
    pyamg = pytest.importorskip("pyamg")
    A = pyamg.gallery.poisson(shape, format="csr")
    hierarchy = pyamg.smoothed_aggregation_solver(
        A, symmetry="symmetric", max_coarse=max_coarse
    )
    assert (len(hierarchy.levels) == 1) == (A.shape[0] <= max_coarse)
    apply = flow._velocity_vcycle(hierarchy, pyamg.__version__)
    reference = hierarchy.aspreconditioner(cycle="V")
    grid = np.arange(A.shape[0], dtype=float)
    a, b = np.sin(grid / 3), np.cos(grid / 2)
    a0, b0 = a.copy(), b.copy()
    u, v = apply(a), apply(b)
    np.testing.assert_allclose(u, reference @ a, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(v, reference @ b, rtol=1e-12, atol=1e-13)
    np.testing.assert_array_equal(a, a0)
    np.testing.assert_array_equal(b, b0)
    np.testing.assert_array_equal(apply(np.zeros_like(a)), np.zeros_like(a))
    np.testing.assert_allclose(apply(.3 * a - 2 * b), .3 * u - 2 * v, rtol=1e-12, atol=1e-13)
    assert a @ u > 0. and b @ v > 0.
    assert a @ v == pytest.approx(b @ u, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("version", ["other", "5.3.0"])
def test_velocity_vcycle_uses_public_action_for_unverified_hierarchies(version):
    class Provider:
        symmetric_smoothing = False

        def aspreconditioner(self, *, cycle):
            assert cycle == "V"
            return self

        def matvec(self, value):
            return value * 2

    np.testing.assert_array_equal(flow._velocity_vcycle(Provider(), version)(np.array([2.])), [4.])
