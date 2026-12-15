# SPDX-License-Identifier: MIT
from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import quad

from examples.charge_conditioned_pull_off import _pull
from fibernet.sim._cohesive_junction import BilinearPointJunction


def test_formed_fraction_scales_weak_junction_without_moving_damage_thresholds():
    stiffness, onset, failure = .55, 6e-9, 19e-9
    work = .5 * stiffness * onset * failure
    law = BilinearPointJunction(stiffness, stiffness * onset, work)

    for fraction in (0., 1e-9, 1e-4, .4, 1.):
        effective_work = work * fraction
        g = .61 * failure
        _, secant, stored, dissipated = law.trial(g, 0., formation_fraction=fraction)
        ratio = (g - onset) / (failure - onset)
        expected_force = fraction * stiffness * onset * (1. - ratio)
        np.testing.assert_allclose(secant * g, expected_force, rtol=2e-14, atol=0.)
        np.testing.assert_allclose(stored, .5 * g * expected_force, rtol=2e-14, atol=0.)
        np.testing.assert_allclose(dissipated, effective_work * ratio, rtol=2e-14, atol=0.)

        mx, sk, elastic, spent = law.trial(.3 * g, g, formation_fraction=fraction)
        assert mx == g and sk == secant and spent == dissipated
        np.testing.assert_allclose(elastic, .09 * stored, rtol=2e-14, atol=0.)

        _, secant, stored, spent = law.trial(.3 * g, law.failure_m, formation_fraction=fraction)
        assert secant == stored == 0.
        np.testing.assert_allclose(spent, effective_work, rtol=2e-14, atol=0.)

        def force(u):
            _, k, _, _ = law.trial(u * failure, 0., formation_fraction=fraction)
            return k * u * failure
        integral = failure * quad(force, 0., 1., points=[onset / failure], epsabs=1e-30)[0]
        np.testing.assert_allclose(integral, effective_work, rtol=2e-14, atol=0.)


def test_formed_fraction_rejects_nonphysical_or_unrepresentable_inputs():
    law = BilinearPointJunction(.55, 3.3e-9, 3.135e-17)
    tiny_real = Fraction(1, 10**400)
    invalid_fractions = (-1e-12, 1.00001, np.nan, np.inf, True, np.bool_(False),
                         "0.1", -tiny_real, Fraction(1) + Fraction(1, 10**40))
    for invalid in invalid_fractions:
        with pytest.raises(ValueError, match="formation_fraction"):
            law.trial(0., 0., formation_fraction=invalid)
    for unrepresentable in (1e-300, tiny_real):
        with pytest.raises(ValueError, match="numerical range"):
            law.trial(0., 0., formation_fraction=unrepresentable)


def test_pull_distinguishes_absent_from_weak_formed_junction():
    compliance = np.array([[.033, -.007], [-.007, .05]])
    weak = _pull(compliance, np.array([1e-6, 0.]), 320)
    assert weak["failure_order"] == ["fiber_collector"]
    assert weak["peak_nN"]["fiber_collector"] > 0.
    assert weak["peak_nN"]["fiber_fiber"] == weak["fracture_fJ"]["fiber_fiber"] == 0.
    np.testing.assert_allclose(weak["fracture_fJ"]["fiber_collector"], .03135e-6,
                               atol=0., rtol=2e-14)
    assert abs(weak["pull_work_error_fJ"]) < 1e-9 * .03135


def test_pull_handles_stable_compliance_outside_the_original_iteration_bound():
    compliance = np.array([[.052, -.146], [-.146, 1.578]])
    fractions = np.array([1., 1.])
    assert np.linalg.norm(compliance, np.inf) * .65 > 1.
    coarse = _pull(compliance, fractions, 120)
    fine = _pull(compliance, fractions, 480)
    assert fine["failure_order"] == ["fiber_collector", "fiber_fiber"]
    np.testing.assert_allclose(list(fine["fracture_fJ"].values()), [.03135, .0806],
                               rtol=2e-14)
    assert abs(fine["pull_work_error_fJ"]) < abs(coarse["pull_work_error_fJ"])
    assert abs(fine["pull_work_error_fJ"]) < 1e-6


def test_pull_rejects_compliance_without_a_positive_tangent_certificate():
    with pytest.raises(ValueError, match="cannot certify positive tangent stiffness"):
        _pull(5. * np.eye(2), np.ones(2), 120)
