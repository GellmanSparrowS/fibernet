"""Bounded vector acceleration of finite-transport binary64 budget checks."""

import math

import numpy as np


def _ordinary(*arrays):
    for z in arrays:
        if np.ma.isMaskedArray(z):
            return False
        z = np.asarray(z)
        if z.dtype != np.float64 or not np.isfinite(z).all():
            return False
        # Inspect stored bits before zero decisions (including DAZ).
        magnitude = z.view(np.uint64) & np.uint64(0x7fffffffffffffff)
        a = np.abs(z)
        if np.any((magnitude != 0) & ((a < 1e-80) | (a > 1e80))):
            return False
    return True


def _up(x):
    out = np.array(x, dtype=np.float64, copy=True)
    positive = out > 0
    out[positive] = np.nextafter(out[positive], np.inf)
    if not np.isfinite(out).all():
        raise ArithmeticError("normal roundoff overflow")
    return out


def _product(x, y):
    x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
    out = np.zeros(x.shape)
    keep = (x > 0) & (y > 0)
    # upper_product rounds both the initial 1*x and the following *y upward.
    z = np.nextafter(x[keep], np.inf) * y[keep]
    if np.any((z < np.finfo(float).tiny) | ~np.isfinite(z)):
        raise ArithmeticError("unadmitted dependent product")
    out[keep] = np.nextafter(z, np.inf)
    return out


def _sum2(x, y):
    return _up(x + y)


def _grouped_fsum(values, edge_order, starts):
    values = values[edge_order]
    # Retain the scalar owner's exact input order and math.fsum accumulation.
    return _up(np.fromiter(
        (math.fsum(values[a:b]) for a, b in zip(starts[:-1], starts[1:])),
        dtype=np.float64, count=len(starts) - 1,
    ))


def finite_roundoff_budgets(conn, g, v, dv, q, rtol, atol):
    """Return the same three budgets, or None for the original scalar path.

    Only validated, bounded ordinary binary64 arrays are accelerated. Input
    magnitudes, edge count and derived operations stay far from under/overflow.
    Extreme values and resources remain subject to the existing scalar checks.
    """
    n, e = len(v), len(g)
    if (not n or n > 200000 or e > 1200000 or
            v.shape != (n,) or g.shape != (e,) or conn.shape != (e, 2) or
            dv.shape != (e,) or q.shape != (e,) or conn.dtype != np.int64 or
            np.any(conn < 0) or np.any(conn >= n) or np.any(conn[:, 0] == conn[:, 1])):
        return None
    if not _ordinary(g, v, dv, q, np.float64(rtol), np.float64(atol)):
        return None
    if np.any(g < 0) or rtol < 0 or atol < 0:
        return None

    a, b = conn.T
    order = np.argsort(conn.ravel(), kind="stable")
    edge_order = np.repeat(np.arange(e, dtype=np.int64), 2)[order]
    degree = np.bincount(conn.ravel(), minlength=n)
    starts = np.r_[0, np.cumsum(degree)]

    def ulp(z):
        out = np.zeros_like(z)
        keep = z != 0
        out[keep] = np.spacing(np.abs(z[keep]))
        if np.any(out[keep] < np.finfo(float).tiny):
            raise ArithmeticError("unadmitted ulp")
        return out

    edge_evaluation = np.where(g > 0, _sum2(_product(g, ulp(dv)), ulp(q)), 0.)
    edge_scale = _product(g, _sum2(abs(v[a]), abs(v[b])))
    local_scale = _grouped_fsum(edge_scale, edge_order, starts)
    solve = _product(32 * np.finfo(float).eps, local_scale)
    ku = _product(degree.astype(np.float64), np.finfo(float).eps / 2)
    if np.any(ku >= 1):
        raise ArithmeticError("nodal accumulation budget is not representable")
    gamma = np.zeros(n)
    keep = ku > 0
    gamma[keep] = np.nextafter(ku[keep] / np.nextafter(1 - ku[keep], -np.inf), np.inf)
    current = _grouped_fsum(abs(q), edge_order, starts)
    evaluation = _sum2(_grouped_fsum(edge_evaluation, edge_order, starts),
                       _product(gamma, current))
    final = np.fromiter(
        (math.fsum(z) for z in zip(np.full(n, atol), _product(rtol, current), solve, evaluation)),
        dtype=np.float64, count=n,
    )
    return np.stack((_up(final), solve, evaluation))
