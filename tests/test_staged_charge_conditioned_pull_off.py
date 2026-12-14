# SPDX-License-Identifier: MIT
import numpy as np
from scipy.optimize import nnls

from examples.staged_charge_conditioned_pull_off import _reactions, _stages, run_example


def test_stage_transitions_agree_with_independent_contact_solve():
    C = np.array([[.04, -.023], [-.023, .19]])
    speed = np.array([.30, .40])
    factor = np.linalg.cholesky(C).T
    for gaps in ([.08, .18], [.18, .08], [.15, .20], .084 * speed):
        for t0, t1, active in _stages(C, gaps, speed):
            for t in np.linspace(t0, t1, 13):
                fresh = gaps - speed * t
                actual = _reactions(C, fresh, active)
                expected, _ = nnls(factor, np.linalg.solve(factor.T, -fresh))
                np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=2e-12)
                np.testing.assert_allclose(actual * (fresh + C @ actual), 0., atol=1e-13)


def test_mathematical_tie_has_no_fictitious_single_contact_interval():
    C = np.array([[.04, -.023], [-.023, .19]])
    speed = np.array([.30, .40])
    stages = _stages(C, .084 * speed, speed)
    assert [active for start, end, active in stages if end > start] == [(), (0, 1)]


def test_staged_conditioning_and_discharged_pull_off():
    cases = run_example()
    for key, case in cases.items():
        history = case["stages"]
        assert history[0]["contacts"] == []
        assert history[1]["contacts"] == ["fiber_collector" if key.startswith("collector") else "fiber_fiber"]
        assert history[2]["contacts"] == ["fiber_collector", "fiber_fiber"]
        for interval in history:
            for interface, dose in interval["formation_dose"].items():
                assert dose >= 0.
                if interface not in interval["contacts"]:
                    assert dose == 0.
        assert abs(case["thermal_balance_error_nJ"]) < 1e-8
        assert abs(case["pull_work_error_fJ"]) < 1e-6
    warm, cool = cases["fiber_first_warm"], cases["fiber_first_cool"]
    assert warm["formed_fraction"]["fiber_fiber"] > 0.
    assert cool["formed_fraction"]["fiber_fiber"] == cool["peak_nN"]["fiber_fiber"] == 0.
    assert warm["stages"][1]["start_ms"] == cool["stages"][1]["start_ms"]
    assert cases["collector_first_charged"]["stages"][1]["start_ms"] < cases["collector_first_neutral"]["stages"][1]["start_ms"]
