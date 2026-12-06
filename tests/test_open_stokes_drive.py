from types import SimpleNamespace

import numpy as np
import pytest

from fibernet.sim import tet4_open_stokes as flow


def test_pressure_viscosity_sweep_keeps_case_order_and_solves_once(monkeypatch):
    calls = []

    def native(bundle, **options):
        calls.append((bundle, options))
        return SimpleNamespace(axial_flow_m3_s=-2., outward_cap_flow_m3_s=(2., -2.),
                               dissipated_power_W=8.)

    monkeypatch.setattr(flow, "solve_open_pressure_stokes", native)
    pore = object()
    drives = [(-4., 2.), (2., 0.5), (-4., 2.)]
    cases = flow.sweep_open_pressure_stokes(pore, drives, solver="direct")
    assert calls == [(pore, dict(pressure_drop_Pa=-4., viscosity_Pa_s=2., solver="direct"))]
    assert cases == (
        flow.OpenStokesDriveSummary(-4., 2., -2., (2., -2.), 8.),
        flow.OpenStokesDriveSummary(2., 0.5, 4., (-4., 4.), 8.),
        flow.OpenStokesDriveSummary(-4., 2., -2., (2., -2.), 8.),
    )


@pytest.mark.parametrize("cases", [
    [], [(1., 1.)] * 33, ((1., 1.), (0., 1.)), [(1., 1.), (1., float("nan"))],
    [(1., 1.), (1., -1.)], [(1.,)], "not pairs",
])
def test_pressure_viscosity_sweep_checks_all_drives_before_solving(cases, monkeypatch):
    def never(*args, **kwargs):
        pytest.fail("must validate every case before calling the native solver")

    monkeypatch.setattr(flow, "solve_open_pressure_stokes", never)
    with pytest.raises(ValueError):
        flow.sweep_open_pressure_stokes(object(), cases)


def test_pressure_viscosity_sweep_native_signed_reference():
    pytest.importorskip("ngsolve")
    pytest.importorskip("pyamg")
    from fibernet.examples.tet4_solid_to_pore_flow import bundle

    pore = bundle()
    cases = ((-.0035, .001), (.007, .0035))
    swept = flow.sweep_open_pressure_stokes(pore, cases)
    for (dp, mu), result in zip(cases, swept):
        native = flow.solve_open_pressure_stokes(pore, pressure_drop_Pa=dp, viscosity_Pa_s=mu)
        np.testing.assert_allclose(
            (result.axial_flow_m3_s, *result.outward_cap_flow_m3_s, result.dissipated_power_W),
            (native.axial_flow_m3_s, *native.outward_cap_flow_m3_s, native.dissipated_power_W),
            rtol=1e-8, atol=0.,
        )
        assert result.dissipated_power_W > 0 and result.axial_flow_m3_s * dp > 0
