# SPDX-License-Identifier: MIT
"""Drive two candidate fiber contacts, then compare their cooled pull-off.

Run from the source checkout with python -m examples.staged_charge_conditioned_pull_off.
This synthetic benchmark uses two nominated contact points on a 3D beam
fixture, linear quasi-static response and electrostatic loads frozen at
the reference geometry. The displacement ramp and thermal parameters
are prescribed; contact activation and normal forces are solved. The
pull-off is a separate, fully discharged and unloaded comparison.

Call run_recontact_example() for a lift-and-reapply comparison. Its
reset and retain cases bracket assumed survival in this fixture, not
a material law for healing or a coupled adhesion simulation.
"""
import json
from fractions import Fraction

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
    return _condition_history(compliance, lambda t: gaps - speed * t,
                              _stages(compliance, gaps, speed), receiving_C)


def _condition_history(compliance, free_gap_at, stages, receiving_C):
    capacity = np.array([.6, .14, .14, .16, .6, .36])  # nJ/K
    state = np.array([95., 89., 89., receiving_C - 2, receiving_C, 26.,
                      0., 0., 0., 0.])
    # Six temperatures, two cumulative bath transfers, two formation doses.
    heat0 = capacity @ state[:6]
    timeline = []
    for start, end, active in stages:
        if end == start:
            continue
        touching = np.isin(np.arange(2), active)
        for t in (start, end):
            _reactions(compliance, free_gap_at(t), active)

        def rhs(t, x):
            load = _reactions(compliance, free_gap_at(t), active)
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



def _retained_formation(stages, retention):
    """Compare assumed survival after unloading, without changing temperatures."""
    fraction = np.zeros(len(INTERFACES))
    previous = set()
    for stage in stages:
        touching = set(stage["contacts"])
        for i, interface in enumerate(INTERFACES):
            if interface in previous and interface not in touching:
                fraction[i] *= retention
            if interface in touching:
                dose = stage["formation_dose"][interface]
                fraction[i] += (1. - fraction[i]) * -np.expm1(-2. * dose)
        previous = touching
    return fraction


def _piecewise_stops(compliance, times, gaps):
    """Certify positive-load intervals for the two-stop affine fixture.

    A lone zero-reaction instant is not a release interval. A stop at zero
    reaction throughout an interval is inactive under this example's convention.
    """
    def exact(xs):
        return tuple(Fraction(float(x)) for x in xs)

    (a, b), (c, d) = (exact(row) for row in compliance)
    det = a * d - b * c
    if min(a, d, det) <= 0:
        raise ValueError("two-stop compliance must have positive principal minors")

    def signs(x, y):
        # Rows contain active reactions and inactive gaps in stop order.
        return ((x, y), (-x / a, y - c * x / a),
                (x - b * y / d, -y / d),
                ((b * y - d * x) / det, (c * x - a * y) / det))

    knots = exact(times)
    if any(v <= u for u, v in zip(knots, knots[1:])):
        raise ValueError("contact path times must increase strictly")
    out = []
    for start, end, p, q in zip(knots, knots[1:], gaps, gaps[1:]):
        pieces = []
        for active, left, right in zip(((), (0,), (1,), (0, 1)),
                                       signs(*exact(p)), signs(*exact(q))):
            lo, hi = Fraction(0), Fraction(1)
            for k, (u, v) in enumerate(zip(left, right)):
                if (u < 0 and v <= 0) or (v < 0 and u <= 0) or (u == v == 0 and k in active):
                    break
                if u < 0:
                    lo = max(lo, u / (u - v))
                if v < 0:
                    hi = min(hi, u / (u - v))
            else:
                if lo < hi:
                    pieces.append((lo, hi, active))
        previous = Fraction(0)
        for lo, hi, active in sorted(pieces):
            if lo != previous:
                raise ValueError("contact intervals do not partition the drive segment")
            left = float(start + lo * (end - start))
            right = float(start + hi * (end - start))
            if left >= right:
                raise ValueError("contact interval is below floating-point time resolution")
            out.append((left, right, active))
            previous = hi
        if previous != 1:
            raise ValueError("contact intervals do not cover the drive segment")
    return out


def run_recontact_example():
    """Compare assumed survival in a separate discharged pull after recontact."""
    compliance, _ = _fixture(12)
    times = np.array([0., .26, .52, .76, .89])
    gaps = np.array([[.18, .20], [-.16, -.14], [.07, -.16],
                     [-.16, -.14], [-.0408333333333333, -.0208333333333333]])
    # End before releasing the second simultaneous contact episode.
    def free_gap_at(t):
        return np.array([np.interp(t, times, gaps[:, i]) for i in range(gaps.shape[1])])

    stages = _piecewise_stops(compliance, times, gaps)
    _, timeline, heat_defect = _condition_history(compliance, free_gap_at, stages, 95.)
    versions = {}
    for name, retention in (("reset", 0.), ("retain", 1.)):
        fraction = _retained_formation(timeline, retention)
        versions[name] = {
            "formed_fraction": dict(zip(INTERFACES, fraction.tolist())),
            **_pull(compliance, fraction, 1280),
        }
    return {"stages": timeline, "thermal_balance_error_nJ": heat_defect, **versions}


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
