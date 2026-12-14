# SPDX-License-Identifier: MIT
"""Drive two candidate fiber contacts, then compare their cooled pull-off.

Run from the source checkout with python -m examples.staged_charge_conditioned_pull_off.
This synthetic benchmark uses two nominated contact points on a 3D beam
fixture, linear quasi-static response and electrostatic loads frozen at
the reference geometry. The displacement ramp and thermal parameters
are prescribed; contact activation and normal forces are solved. The
pull-off is a separate, fully discharged and unloaded comparison.
"""
import json

import numpy as np
from scipy.integrate import solve_ivp

from examples.charge_conditioned_pull_off import INTERFACES, _fixture, _pull


def _stages(compliance, gaps, speed):
    """Return the exact intervals for this monotonic two-contact ramp."""
    free_contact = gaps / speed
    first = int(np.argmin(free_contact))
    other = 1 - first
    t1 = free_contact[first]
    coupling = compliance[other, first] / compliance[first, first]
    approach_speed = speed[other] - coupling * speed[first]
    if approach_speed <= 0:
        raise ValueError("second candidate does not approach during the first contact")
    t2 = (gaps[other] - coupling * gaps[first]) / approach_speed
    if not 0 < t1 <= t2 + 1e-14 or not t2 < 1:
        raise ValueError("fixture requires both contacts within the 1 ms ramp")
    # A rounded mathematical tie must not create a spuriously ordered interval.
    if t2 - t1 <= 1e-14:
        t2 = t1
    return ((0., t1, ()), (t1, t2, (first,)), (t2, 1., (0, 1)))


def _reactions(compliance, free_gap, active):
    block = np.ix_(active, active)
    traction = np.zeros(2)
    if active:
        traction[list(active)] = np.linalg.solve(compliance[block], -free_gap[list(active)])
    gap = free_gap + compliance @ traction
    if np.min(gap) < -2e-12 or np.min(traction) < -2e-11:
        raise ValueError("invalid contact state in monotonic ramp")
    return np.maximum(traction, 0.)


def _condition_ramp(compliance, gaps, speed, receiving_C):
    """Continue temperatures and doses across solved contact activations."""
    capacity = np.array([.6, .14, .14, .16, .6, .36])  # nJ/K
    state = np.array([95., 89., 89., receiving_C - 2, receiving_C, 26.,
                      0., 0., 0., 0.])
    # Six temperatures, two cumulative bath transfers, two formation doses.
    heat0 = capacity @ state[:6]
    timeline = []
    for start, end, active in _stages(compliance, gaps, speed):
        if end == start:
            continue
        touching = np.isin(np.arange(2), active)
        for t in (start, end):
            _reactions(compliance, gaps - speed * t, active)

        def rhs(t, x):
            load = _reactions(compliance, gaps - speed * t, active)
            area = np.sqrt(load / [4., 9.])
            gp, gf = touching * (np.array([.22, .12]) + np.array([.4, .25]) * area)
            d = np.zeros(10)
            # Conductances in nJ/(ms K); touching, not zero force, gates heat transfer.
            for i, j, k in ((0, 1, .8), (0, 2, .55), (3, 4, .75), (1, 5, gp), (2, 3, gf)):
                flow = k * (x[i] - x[j])
                d[i] -= flow / capacity[i]
                d[j] += flow / capacity[j]
            for i, k, bath, sink in ((0, .05, 23., 6), (4, .05, 23., 6), (5, 1.2, 26., 7)):
                flow = k * (x[i] - bath)
                d[i] -= flow / capacity[i]
                d[sink] += flow
            temp = [x[1], min(x[2], x[3])]
            d[8:] = touching * area * np.maximum((np.asarray(temp) - 55.) / 30., 0.)
            return d

        solution = solve_ivp(rhs, (start, end), state, method="DOP853",
                             rtol=2e-8, atol=2e-10, max_step=.009)
        if not solution.success:
            raise RuntimeError(solution.message)
        new = solution.y[:, -1]
        timeline.append({
            "start_ms": start,
            "end_ms": end,
            "contacts": [INTERFACES[i] for i in active],
            "formation_dose": dict(zip(INTERFACES, (new[8:] - state[8:]).tolist())),
        })
        state = new
    fraction = -np.expm1(-2 * state[8:])
    return fraction, timeline, float(capacity @ state[:6] + state[6] + state[7] - heat0)


def run_example():
    """Compare neutral and fixed charged conditioning for both contact orders."""
    compliance, electric_displacement_nm = _fixture(12)
    speed = np.array([.30, .40])  # imposed normal approach rates, nm/ms
    out = {}
    for name, free_times, charged, receiver in (
        ("collector_first_neutral", [.31, .68], False, 95.),
        ("collector_first_charged", [.31, .68], True, 95.),
        ("fiber_first_warm", [.68, .31], True, 95.),
        ("fiber_first_cool", [.68, .31], True, 36.),
    ):
        gaps = speed * free_times + (electric_displacement_nm if charged else 0.)
        fraction, timeline, heat_defect = _condition_ramp(compliance, gaps, speed, receiver)
        out[name] = {
            "stages": timeline,
            "formed_fraction": dict(zip(INTERFACES, fraction.tolist())),
            "thermal_balance_error_nJ": heat_defect,
            **_pull(compliance, fraction, 1280),
        }
    return out


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
