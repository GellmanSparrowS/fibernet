"""Long-hold and tiny-step periodic Maxwell energy balance regressions."""
import numpy as np
import pytest

from fibernet.core.material import Material
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from fibernet.sim import _section_history_ramp as ramp
from fibernet.sim.homogenization import (
    homogenize_periodic_frame,
    homogenize_periodic_frame_history,
)
from test_compatible_periodic_geometrically_exact import _fixture


def test_tiny_hold_increment_matches_analytic_relaxation():
    law = LinearViscoelasticMaterial(.5, ((.5, 1.),))
    d0 = np.logspace(-7, 2, 1000)[None, :]
    s = 10 * d0[0]
    dt = 1.01e-8
    out = ramp._ramp_trial(law, s, s, d0, dt,
                           ramp._ramp_coefficients(law, dt))
    delta = out["stored_energy_increment_density"]
    expected = .25 * d0[0] ** 2 * np.expm1(-2 * dt)
    np.testing.assert_allclose(delta, expected, rtol=1e-10, atol=0.)
    assert np.all(out["physical_dissipation_density"] >= 0)
    np.testing.assert_allclose(delta + out["physical_dissipation_density"],
                               np.zeros_like(delta), rtol=0.,
                               atol=2e-15 * np.max(abs(expected)))


def test_periodic_long_hold_tiny_steps_and_scale_invariance():
    pytest.importorskip("pyamg")
    law = LinearViscoelasticMaterial(.5e6, ((.35e6, .02), (.15e6, .12)))
    t = np.r_[np.linspace(0., .02, 5), .02 + 1.3e-9 * np.arange(1, 17),
              .025, .05, .12, .3, .6, 1.2]
    strain = np.zeros((len(t), 6))
    strain[:, 0] = .01 * np.minimum(t / .02, 1.)
    reference_history = []
    branches = np.zeros(2)
    for i, eps in enumerate(strain[:, 0]):
        if i:
            x = (t[i] - t[i - 1]) / np.array([.02, .12])
            branches = np.exp(-x) * branches + np.array([.35, .15]) * (
                -np.expm1(-x) / x) * (eps - strain[i - 1, 0])
        reference_history.append(.5 * eps + branches.sum())
    baseline = None
    for scale in (1., 100., 1000.):
        graph, cell, shifts, _ = _fixture(irregular=True, unit=scale)
        result = homogenize_periodic_frame_history(
            graph, cell, shifts, length_unit="mm", times_s=t,
            macro_strain_history=strain, viscoelastic_material=law)
        elastic = homogenize_periodic_frame(
            graph, cell, shifts, length_unit="mm",
            material_override=Material(youngs_modulus=1e6, poissons_ratio=.3))
        expected = np.asarray(reference_history)[:, None] * elastic.stiffness[:, 0]
        np.testing.assert_allclose(result.macro_stress_Pa, expected,
                                   rtol=1e-8, atol=1e-8)
        assert max(result.local_identity_relative) < 1e-9
        assert max(result.equilibrium_relative) < 1e-8
        assert np.all(np.diff(result.physical_dissipation_J) >= 0)
        np.testing.assert_allclose(
            result.material_work_J,
            result.stored_energy_J + result.physical_dissipation_J,
            rtol=1e-8, atol=1e-20)
        if baseline is None:
            baseline = result
        else:
            np.testing.assert_allclose(result.macro_stress_Pa,
                                       baseline.macro_stress_Pa,
                                       rtol=1e-8, atol=1e-8)
            np.testing.assert_allclose(result.stored_energy_J / scale**3,
                                       baseline.stored_energy_J, rtol=1e-8)
            np.testing.assert_allclose(result.physical_dissipation_J / scale**3,
                                       baseline.physical_dissipation_J, rtol=1e-8)
