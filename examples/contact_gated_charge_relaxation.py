# SPDX-License-Identifier: MIT
"""Compare charge integration at a stiff contact onset.

Run from the source checkout: python -m examples.contact_gated_charge_relaxation.
This synthetic reference has two nominated stops on a linear 3D beam fixture,
fixed electrostatic geometry, and a prescribed approach and retraction. The
contact force changes a collector shunt, not the material's adhesion. Reported
switches are bracketed on the sampled histories, not a discovery of all possible
contacts on a moving fiber.
"""

import json

import numpy as np
from scipy.optimize import brentq, nnls

from examples.charge_conditioned_pull_off import _fixture
from fibernet.sim._charge_relaxation import advance_passive_charge


def _model(segments):
    compliance, pair = _fixture(segments)
    _, lower = _fixture(segments, charge_scale=(1., 0.))
    _, upper = _fixture(segments, charge_scale=(0., 1.))
    compliance = (compliance + compliance.T) * .5
    cholesky = np.linalg.cholesky(compliance).T
    start = np.array([.135, .208])
    speed = np.array([.30, .40])
    cross = pair - lower - upper

    def gap(t, q):
        a, b = q
        return (start - speed*t + max(t-.7, 0.)*1.6
                + lower*a*a + upper*b*b + cross*a*b)

    def force(t, q):
        return nnls(cholesky, -np.linalg.solve(cholesky.T, gap(t, q)))[0]

    def extra(t, q):
        p = force(t, q)[0]
        return 12.*p/(p+.02)  # ms^-1; synthetic saturation force in nN

    def pre_gap(t):
        return gap(t, (1., np.exp(-1.25*t)))

    # No stop is loaded before this bracketed first event. For stop 0 bound
    # the derivative; for stop 1 bound the variation between midpoint probes.
    limit = .6
    bound = speed + 2.5*np.abs(upper) + 1.25*np.abs(cross)
    if pre_gap(0.)[0] <= 0 or pre_gap(limit)[0] >= 0 or bound[0] >= 2*speed[0]:
        raise ValueError("fixture does not have a single bracketed first plate contact")
    touch = brentq(lambda t: pre_gap(t)[0], 0., limit, xtol=6e-15)
    probe = (np.arange(32) + .5)*(touch/32)
    if min(pre_gap(t)[1] for t in probe) <= bound[1]*touch/64:
        raise ValueError("first plate contact is not isolated from the other stop")

    def signed_gap(t, q, i):
        candidate = gap(t, q)
        j = 1-i
        return candidate[i] + compliance[i, j]*max(-candidate[j]/compliance[j, j], 0.)

    return compliance, lower, cross, force, extra, signed_gap, touch


def _advance(model, steps, implicit, split):
    compliance, own, cross, _, extra, active_gap, touch = model
    initial = np.array([2.e-15, -2.e-15])
    capacitance_inverse = np.eye(2)*1.e15
    empty = np.zeros((2, 2))
    edge = np.unique(np.concatenate((np.linspace(0., 1., steps+1), [.7, touch] if split else [.7])))
    rows = np.array([[-1./compliance[0, 0], 0.], -np.linalg.inv(compliance)[0]])
    times = [0.]
    state = [np.ones(2)]
    dissipation = 0.

    def electrical(charge, rate, h):
        return advance_passive_charge(charge, capacitance_inverse, empty,
                                      np.array([rate, 1.25])*1.e-12, h*1.e-3)

    def step(a, b, charge, depth=0):
        nonlocal dissipation
        h = b-a
        t = a + h*.5
        if implicit:
            x, y = charge/initial
            y *= np.exp(-1.25*h*.5)
            lo = x*np.exp(-12.*h*.5)
            bound = min(np.min(rows @ (2.*own*u + cross*y)) for u in (lo, x))
            # Derivative lower bound for a - extra(t, q(a)), including either
            # plausible active mask for the collector reaction.
            if 1. - .5*h*12./.02*x*max(-bound, 0.) <= .1:
                if depth == 16:
                    raise RuntimeError("uncertified scalar contact-rate bracket")
                return step(t, b, step(a, t, charge, depth+1), depth+1)

            def residual(rate):
                return rate - extra(t, (x*np.exp(-rate*h*.5), y))

            rate = brentq(residual, 0., 12., xtol=2.e-14) if residual(0.) < 0. else 0.
        else:
            q, _ = electrical(charge, extra(a, charge/initial), h*.5)
            rate = extra(t, q/initial)
        new, loss = electrical(charge, rate, h)
        dissipation += loss
        # Keep the exact frozen-rate exponential inside each accepted step.
        for s in np.linspace(0., h, 9)[1:]:
            times.append(a+s)
            state.append(charge/initial*np.exp(-s*np.array([rate, 1.25])))
        return new

    charge = initial.copy()
    for a, b in zip(edge[:-1], edge[1:]):
        charge = step(a, b, charge)
    sample = np.asarray(times)
    q = np.asarray(state)

    def events(i):
        value = np.array([active_gap(t, v, i) for t, v in zip(sample, q)])
        ix = np.flatnonzero((value[:-1] < 0.) != (value[1:] < 0.))
        return [[float(sample[k]), float(sample[k+1])] for k in ix]

    loss = .5*(initial @ capacitance_inverse @ initial - charge @ capacitance_inverse @ charge)
    return {
        "event_brackets_ms": {"collector": events(0), "fiber_pair": events(1)},
        "final_charge_C": charge.tolist(),
        "electrical_dissipation_J": float(dissipation),
        "electrical_balance_error_J": float(dissipation-loss),
    }


def run_example(steps=512, segments=24):
    """Report a before/after synthetic load history with identical physics."""
    if type(steps) is not int or not 128 <= steps <= 4096:
        raise ValueError("steps must be an integer in 128..4096")
    if type(segments) is not int or not 8 <= segments <= 24:
        raise ValueError("segments must be an integer in 8..24")
    model = _model(segments)
    return {
        "first_collector_ms": model[-1],
        "explicit": _advance(model, steps, implicit=False, split=False),
        "event_aligned_implicit": _advance(model, steps, implicit=True, split=True),
    }


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
