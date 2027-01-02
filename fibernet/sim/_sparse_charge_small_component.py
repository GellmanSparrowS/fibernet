"""Bounded, decimal uniformization of small diagonal-capacitance RC components.

This fallback uses only the standard library and the existing NumPy quadrature.
It is not a general arbitrary precision sparse solver.
"""
from decimal import (Context, Decimal, DecimalException, DivisionByZero,
                     InvalidOperation, Overflow, ROUND_HALF_EVEN, localcontext)

import numpy as np

_MAX_ROWS = 32
_MAX_COMPONENTS = 32
_MAX_COMPONENT_WORK = 4096  # sum of squared row counts over fallback components
_MIN_NORMAL = np.finfo(float).tiny


def _d(x):
    return Decimal.from_float(float(x))


def _advance_component(q, inverse, branches, ground, duration, precision):
    """One constant interval with an absorbing ground charge inventory."""
    n = len(q)
    if not 0 < n <= _MAX_ROWS or not duration > 0:
        raise ValueError("unresolved small component inventory")
    settings = Context(prec=precision, rounding=ROUND_HALF_EVEN,
                       Emin=-999999, Emax=999999, clamp=0,
                       flags=[], traps=[InvalidOperation, DivisionByZero, Overflow])
    with localcontext(settings):
        zero, one = Decimal(0), Decimal(1)
        dt = _d(duration)
        q0, a, sink_g = ([_d(x) for x in values] for values in (q, inverse, ground))
        links = [[(j, _d(branches[i, j])) for j in range(n) if branches[i, j] != 0]
                 for i in range(n)]
        diagonal_rates = [(sink_g[i] + sum((g for _, g in links[i]), zero)) * a[i]
                          for i in range(n)]
        sqrt_a = [v.sqrt() for v in a]
        row_bound = max(dt * (diagonal_rates[i] + sum(
            (g * sqrt_a[i] * sqrt_a[j] for j, g in links[i]), zero)) for i in range(n))
        rate = max(diagonal_rates)
        lam = rate * dt
        if not Decimal("1e-50") <= lam or row_bound > 50:
            raise ValueError("unresolved small component interval")

        # Exact binary64 operands are transformed into a nonnegative
        # column-stochastic transition, including the grounded sink.
        p_diag = [one - r / rate for r in diagonal_rates]
        incoming = [[(j, g * a[j] / rate) for j, g in nbr] for nbr in links]
        sink = [g * ai / rate for g, ai in zip(sink_g, a)]

        def step(x):
            y = [p_diag[i] * x[i] + sum((w * x[j] for j, w in incoming[i]), zero)
                 for i in range(n)]
            return y + [x[-1] + sum((sink[i] * x[i] for i in range(n)), zero)]

        def evolve(t):
            l = lam * t
            weight = (-l).exp()
            x = q0 + [zero]
            out = [weight * v for v in x]
            for m in range(1, 512):
                x = step(x)
                weight *= l / Decimal(m)
                for i in range(n + 1):
                    out[i] += weight * x[i]
                if Decimal(m) > l and weight < Decimal(10) ** (-(precision - 15)):
                    return out
            raise ValueError("unresolved small component Poisson tail")

        def power(x):
            voltage = [ai * qi for ai, qi in zip(a, x)]
            ground_power = sum((sink_g[i] * voltage[i] ** 2 for i in range(n)), zero)
            branch_power = sum((g * (voltage[i] - voltage[j]) ** 2
                                for i, nbr in enumerate(links) for j, g in nbr if i < j), zero)
            return ground_power + branch_power

        if power(q0) == 0:
            return q.copy(), 0., dict(energy_rel=0., charge_rel=0., quadrature_rel=0.)

        end = evolve(one)
        # Direct, high-precision energy difference; independently integrate
        # power at two Gaussian orders to close the passive energy ledger.
        e0 = sum((ai * v * v for ai, v in zip(a, q0)), zero) / 2
        e1 = sum((ai * v * v for ai, v in zip(a, end)), zero) / 2
        heat = e0 - e1
        if not heat > 0:
            raise ValueError("unresolved positive small component heat")
        checks = []
        for order in (16, 32):
            nodes, weights = np.polynomial.legendre.leggauss(order)
            acc = zero
            for t, w in zip((nodes + 1) * .5, weights * .5):
                acc += _d(w) * dt * power(evolve(_d(t)))
            checks.append(acc)
        energy_error = abs(checks[-1] - heat) / heat
        quadrature_error = abs(checks[0] - checks[-1]) / heat
        scale = max(sum((abs(v) for v in q0), zero), abs(end[-1]), Decimal("1e-300"))
        charge_error = abs(sum(end, zero) - sum(q0, zero)) / scale
        if (energy_error > Decimal("1e-10") or quadrature_error > Decimal("1e-10")
                or charge_error > Decimal("1e-70")):
            raise ValueError("unresolved small component energy or charge balance")
        result = np.array([float(v) for v in end[:-1]])
        heat_float = float(heat)
        if (not np.isfinite(result).all() or not np.isfinite(heat_float)
                or heat_float < _MIN_NORMAL
                or any(v != 0 and abs(x) < _MIN_NORMAL for v, x in zip(end, result))):
            raise ValueError("unrepresentable small component output")
        return result, heat_float, dict(energy_rel=float(energy_error),
                                       charge_rel=float(charge_error),
                                       quadrature_rel=float(quadrature_error))


def advance_component(q, inverse, branches, ground, duration):
    """Check observable output representation at two calculation precisions."""
    try:
        x, h, _ = _advance_component(q, inverse, branches, ground, duration, 96)
        y, k, diagnostics = _advance_component(q, inverse, branches, ground, duration, 128)
    except (DecimalException, OverflowError) as error:
        raise ValueError("unresolved small component arithmetic") from error
    if not np.array_equal(x, y) or abs(h - k) > 1e-12 * max(h, k, _MIN_NORMAL):
        raise ValueError("unresolved small component precision refinement")
    return y, k, diagnostics
