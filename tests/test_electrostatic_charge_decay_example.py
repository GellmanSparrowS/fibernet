"""Analytical and mechanical controls for the prescribed leakage example."""

import numpy as np

from examples.electrostatic_charge_decay import _interaction_matrix, run_example


def test_energy_polarization_recovers_a_fixed_interaction_quadratic():
    a = np.array([[-3., .2, -.3], [.2, -.4, .8], [-.3, .8, -.4]]) * 1e14
    np.testing.assert_allclose(
        _interaction_matrix(lambda q: .5e-26 * q @ a @ q), a, rtol=2e-15
    )


def test_prescribed_leak_matches_single_branch_analytical_charge_and_heat():
    outcome = run_example()
    a = np.asarray(outcome["inverse_capacitance_V_per_C"])
    isolated = outcome["isolated"]
    leaked = outcome["leakage"]
    q0 = np.asarray(isolated["charge_C"])
    q = np.asarray(leaked["charge_C"])
    conductance = outcome["leakage_S"][0]
    elapsed = outcome["elapsed_after_switch_s"]
    q_eq = -a[0, 1:] @ q0[1:] / a[0, 0]
    rate = conductance * a[0, 0]
    q_expected = q_eq + (q0[0] - q_eq) * np.exp(-rate * elapsed)
    expected_heat = .5 * a[0, 0] * (q0[0] - q_eq)**2 * -np.expm1(-2 * rate * elapsed)
    np.testing.assert_array_equal(q0, 1e-13 * np.array([1.6, -1.2, .9]))
    np.testing.assert_array_equal(q[1:], q0[1:])
    np.testing.assert_allclose(q[0], q_expected, rtol=5e-13, atol=0.0)
    np.testing.assert_allclose(leaked["heat_J"], expected_heat, rtol=5e-13, atol=0.0)
    assert expected_heat > 0.0 and isolated["heat_J"] == 0.0
    assert isolated["stop_reactions_N"][0] > 1e-9
    assert leaked["stop_reactions_N"][0] == 0.0
    assert leaked["stop_gaps_m"][0] > 1e-9
    assert isolated["stop_gaps_m"][1] > 1e-9
    assert leaked["stop_reactions_N"][1] > 1e-9
    for key in ("isolated", "leakage", "discharged_control"):
        reaction = np.array(outcome[key]["stop_reactions_N"])
        gap = np.array(outcome[key]["stop_gaps_m"])
        assert np.min(reaction) >= 0.0
        assert np.min(gap) > -1e-18
        np.testing.assert_allclose(reaction * gap, 0.0, rtol=0, atol=1e-25)
    zero = outcome["discharged_control"]
    np.testing.assert_array_equal(zero["charge_C"], 0.0)
    np.testing.assert_array_equal(zero["stop_reactions_N"], 0.0)
    assert zero["total_vertical_field_force_N"] == zero["heat_J"] == 0.0

