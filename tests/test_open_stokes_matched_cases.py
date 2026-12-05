from dataclasses import replace

import numpy as np
import pytest

from fibernet.examples.tet4_solid_to_pore_flow import _scaffold_voxels, _voxel_bundle, bundle
from fibernet.sim import tet4_open_stokes as flow
from fibernet.sim.tet4_pore_interface import prepare_conforming_pore_wall


@pytest.mark.parametrize("cases,error", [
    ((), ValueError),
    ((None,) * 9, ValueError),
    (iter(()), ValueError),
    ((object(),), TypeError),
])
def test_batch_rejects_bad_case_container_without_solving(monkeypatch, cases, error):
    monkeypatch.setattr(flow, "_solve_open_pressure_stokes", lambda *_a, **_kw: pytest.fail("native solve called"))
    with pytest.raises(error):
        flow.solve_matched_open_pressure_stokes_cases(
            object(), cases, viscosity_Pa_s=.001, pressure_drop_Pa=.0035
        )


def test_batch_preserves_case_order_and_recovers_after_an_incompatible_and_failed_case(monkeypatch):
    pytest.importorskip("ngsolve")
    pytest.importorskip("pyamg")
    solid = _voxel_bundle(_scaffold_voxels(), elastic_modulus=1e9)
    pore = bundle()
    wall = prepare_conforming_pore_wall(solid, pore, solver="cg")
    u = solid.points * np.array([2e-7, -1e-7, 1e-7])
    deformed = [wall.deform(i*u, node_ids=solid.node_ids) for i in (1., -1., .5, 2.)]
    deformed[1] = replace(deformed[1], node_ids=deformed[1].node_ids+2**30)
    opts = dict(viscosity_Pa_s=.001, pressure_drop_Pa=.0035)
    expected = [flow.solve_open_pressure_stokes(q, **opts) for q in (pore, *deformed)]
    original = flow._minres_with_continuity_retry
    calls = []
    first_guess = None
    guess_values = None

    def checked(*args, x0=None, **kwargs):
        nonlocal first_guess, guess_values
        calls.append(x0 is not None)
        if x0 is not None:
            if first_guess is None:
                first_guess = x0
                guess_values = x0.copy()
            else:
                assert x0 is first_guess
                np.testing.assert_array_equal(x0, guess_values)
            if len(calls) == 4:
                raise ValueError("simulated later warm guess failure")
        return original(*args, x0=x0, **kwargs)

    monkeypatch.setattr(flow, "_minres_with_continuity_retry", checked)
    reference, results = flow.solve_matched_open_pressure_stokes_cases(pore, deformed, **opts)
    assert calls == [False, True, False, True, False, True]
    assert isinstance(results, tuple)
    assert len(results) == len(deformed)
    for observed, direct in zip((reference, *results), expected):
        np.testing.assert_array_equal(observed.node_ids, direct.node_ids)
        assert observed.axial_flow_m3_s == pytest.approx(direct.axial_flow_m3_s, rel=1e-8, abs=0)
        assert observed.cap_mass_relative_error < 1e-8
        assert observed.dissipation_relative_error < 1e-8
        assert observed.quadratic_velocity is None
