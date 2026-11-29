from dataclasses import replace

import numpy as np
import pytest

from fibernet.examples.tet4_solid_to_pore_flow import _scaffold_voxels, _voxel_bundle, bundle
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
