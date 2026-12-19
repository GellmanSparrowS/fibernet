# SPDX-License-Identifier: MIT
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from examples.contact_gated_charge_relaxation import _model, run_example


def test_stiff_contact_gate_preserves_real_release_but_not_spurious_switches():
    model = _model(24)
    _, _, _, _, extra, signed_gap, _ = model

    def rhs(t, q):
        return -np.array([extra(t, q), 1.25])*q

    reference = solve_ivp(rhs, (0., 1.), (1., 1.), method="DOP853",
                          rtol=3.e-11, atol=2.e-13, max_step=.0015, dense_output=True)
    assert reference.success
    output = run_example()
    old = output["explicit"]
    new = output["event_aligned_implicit"]
    assert len(old["event_brackets_ms"]["collector"]) > 2
    assert abs(old["electrical_balance_error_J"]) < 1e-28
    assert abs(new["electrical_balance_error_J"]) < 1e-28
    np.testing.assert_allclose(new["final_charge_C"],
                               np.array([2.e-15, -2.e-15])*reference.y[:, -1],
                               rtol=0., atol=1.e-19)

    for i, label in enumerate(("collector", "fiber_pair")):
        times = np.linspace(0., 1., 1025)

        def indicator(t):
            return signed_gap(t, reference.sol(t), i)

        values = np.array([indicator(t) for t in times])
        changed = np.flatnonzero((values[:-1] < 0.) != (values[1:] < 0.))
        expected = [brentq(indicator, *times[k:k+2]) for k in changed]
        actual = new["event_brackets_ms"][label]
        assert len(actual) == len(expected) == 2
        assert all(a-3e-5 <= t <= b+3e-5 for t, (a, b) in zip(expected, actual))
