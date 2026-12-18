# SPDX-License-Identifier: MIT
from itertools import groupby

import numpy as np
import pytest
from scipy.optimize import nnls

from examples.staged_charge_conditioned_pull_off import (
    _piecewise_stops, _reactions, _stages, run_example, run_recontact_example,
)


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


def test_piecewise_contacts_cover_release_and_reentry():
    C = np.array([[.04, -.023], [-.023, .19]])
    times = np.array([0., .2, .6, 1.])
    gaps = np.array([[.2, .1], [-.2, -.2], [.25, -.15], [-.2, -.25]])
    factor = np.linalg.cholesky(C).T
    stage = _piecewise_stops(C, times, gaps)
    np.testing.assert_allclose([a for a, _, _ in stage][1:],
                               [b for _, b, _ in stage][:-1], rtol=0, atol=2e-15)
    assert [stage[0][0], stage[-1][1]] == [0., 1.]
    for a, b, active in stage:
        for t in np.linspace(a, b, 9):
            free = np.array([np.interp(t, times, g) for g in gaps.T])
            expected, _ = nnls(factor, np.linalg.solve(factor.T, -free))
            np.testing.assert_allclose(_reactions(C, free, active), expected,
                                       atol=2e-11, rtol=1e-11)
    masks = [active for active, _ in groupby(row[2] for row in stage)]
    assert any(masks[i:i+3] == [(0, 1), (1,), (0, 1)] for i in range(len(masks)-2))


def test_recontact_does_not_implicitly_restore_failed_bond():
    out = run_recontact_example()
    stages = out["stages"]
    collector, other = "fiber_collector", "fiber_fiber"
    assert stages[-1]["contacts"] == [collector, other]
    off = max(i for i, stage in enumerate(stages) if collector not in stage["contacts"])
    active = [stage for stage in stages if collector in stage["contacts"]]
    assert 0 < off < len(stages)-1
    assert active[0]["start_ms"] < stages[off]["end_ms"]
    assert stages[off]["formation_dose"][collector] == 0.
    expected_reset = -np.expm1(-2. * sum(row["formation_dose"][collector]
                                         for row in stages[off+1:]))
    expected_retained = -np.expm1(-2. * sum(row["formation_dose"][collector] for row in stages))
    assert 0 < expected_reset < expected_retained < 1
    np.testing.assert_allclose(out["reset"]["formed_fraction"][collector],
                               expected_reset, rtol=0, atol=1e-14)
    np.testing.assert_allclose(out["retain"]["formed_fraction"][collector],
                               expected_retained, rtol=0, atol=1e-14)
    assert out["retain"]["peak_nN"][collector] > 2. * out["reset"]["peak_nN"][collector]
    assert out["retain"]["formed_fraction"][other] == out["reset"]["formed_fraction"][other]
    assert abs(out["thermal_balance_error_nJ"]) < 1e-10
    for key in ("reset", "retain"):
        assert abs(out[key]["pull_work_error_fJ"]) < 1e-6


def test_weak_inactive_gap_requires_exact_sign_not_force_tolerance():
    C = np.array([[1., .5], [.5, 1.]])
    free = [[-1e-12, -2.1e-12]] * 2
    assert _piecewise_stops(C, [0., 1.], free) == [(0., 1., (1,))]
    assert _piecewise_stops(C, [0., 1.], [list(reversed(row)) for row in free]) == [
        (0., 1., (0,))
    ]
    # At exactly zero first reaction, only the second stop bears load.
    assert _piecewise_stops(C, [0., 1.], [[-1., -2.]] * 2) == [(0., 1., (1,))]
    assert _piecewise_stops(C, [0., 1.], [[0., 0.]] * 2) == [(0., 1., ())]


def test_tiny_but_representable_release_is_not_dropped():
    lo = .5
    mid = np.nextafter(lo, 1.)
    hi = np.nextafter(mid, 1.)
    stage = _piecewise_stops(np.eye(2), [0., lo, mid, hi, 1.],
                             [[-1., -1.], [0., -1.], [1., -1.], [0., -1.], [-1., -1.]])
    assert stage == [(0., lo, (0, 1)), (lo, mid, (1,)),
                     (mid, hi, (1,)), (hi, 1., (0, 1))]
    # An instantaneous zero at a path vertex does not make a release stage.
    assert all(mask == (0, 1) for _, _, mask in _piecewise_stops(
        np.eye(2), [0., .5, 1.], [[-1., -1.], [0., -1.], [-1., -1.]]
    ))


def test_unrepresentably_close_event_fails_rather_than_dropping_contact():
    with pytest.raises(ValueError, match="time resolution"):
        _piecewise_stops(np.eye(2), [1., np.nextafter(1., 2.)],
                         [[-1., -1.], [1., -1.]])
