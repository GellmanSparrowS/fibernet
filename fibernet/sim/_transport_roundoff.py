"""Bounded vector acceleration of finite-transport binary64 budget checks."""

import math

import numpy as np

_VECTOR_EDGE_LIMIT = 1_200_000
_NODE_BLOCK_EDGE_LIMIT = 1_600_000
_NODE_BLOCK_SIZE = 4096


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


def _fsum_groups(values, starts):
    # Retain the scalar owner's exact input order and math.fsum accumulation.
    return _up(np.fromiter(
        (math.fsum(values[a:b]) for a, b in zip(starts[:-1], starts[1:])),
        dtype=np.float64, count=len(starts) - 1,
    ))


def _grouped_fsum(values, edge_order, starts):
    return _fsum_groups(values[edge_order], starts)


def _ulp(z):
    out = np.zeros_like(z)
    keep = z != 0
    out[keep] = np.spacing(np.abs(z[keep]))
    if np.any(out[keep] < np.finfo(float).tiny):
        raise ArithmeticError("unadmitted ulp")
    return out


def finite_roundoff_budgets(conn, g, v, dv, q, rtol, atol):
    """Return the same three budgets, or None for the original scalar path.

    Only validated, bounded ordinary binary64 arrays are accelerated. Input
    magnitudes, edge count and derived operations stay far from under/overflow.
    Extreme values and resources remain subject to the existing scalar checks.
    """
    n, e = len(v), len(g)
    if (not n or n > 200000 or e > _NODE_BLOCK_EDGE_LIMIT or
            v.shape != (n,) or g.shape != (e,) or conn.shape != (e, 2) or
            dv.shape != (e,) or q.shape != (e,) or conn.dtype != np.int64 or
            np.any(conn < 0) or np.any(conn >= n) or np.any(conn[:, 0] == conn[:, 1])):
        return None
    if not _ordinary(g, v, dv, q, np.float64(rtol), np.float64(atol)):
        return None
    if np.any(g < 0) or rtol < 0 or atol < 0:
        return None
    # Preserve the faster existing vector path in its verified range.
    # At larger ordinary sizes, accumulate all incident edges per node
    # in bounded blocks, rather than allocating per-edge temporary arrays.
    if e > _VECTOR_EDGE_LIMIT:
        return _node_block_budgets(conn, g, v, dv, q, rtol, atol)

    a, b = conn.T
    order = np.argsort(conn.ravel(), kind="stable")
    edge_order = np.repeat(np.arange(e, dtype=np.int64), 2)[order]
    degree = np.bincount(conn.ravel(), minlength=n)
    starts = np.r_[0, np.cumsum(degree)]

    edge_evaluation = np.where(g > 0, _sum2(_product(g, _ulp(dv)), _ulp(q)), 0.)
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


def _node_block_budgets(conn, g, v, dv, q, rtol, atol):
    """Evaluate the same budgets in node blocks, keeping incident order."""
    n = len(v)
    # Flattened endpoint rows sort stably by node. Integer division
    # recovers original edge indices without an extra repeated array.
    edge_order = np.argsort(conn.ravel(), kind="stable") // 2
    degree = np.bincount(conn.ravel(), minlength=n)
    starts = np.r_[0, np.cumsum(degree)]
    result = np.empty((3, n), dtype=np.float64)

    for low in range(0, n, _NODE_BLOCK_SIZE):
        high = min(n, low + _NODE_BLOCK_SIZE)
        incident = edge_order[starts[low]:starts[high]]
        offsets = starts[low:high + 1] - starts[low]
        a, b = conn[incident].T
        local_g = g[incident]
        local_q = q[incident]
        local_dv = dv[incident]
        edge_evaluation = np.where(
            local_g > 0, _sum2(_product(local_g, _ulp(local_dv)), _ulp(local_q)), 0.)
        edge_scale = _product(local_g, _sum2(abs(v[a]), abs(v[b])))
        local_scale = _fsum_groups(edge_scale, offsets)
        solve = _product(32 * np.finfo(float).eps, local_scale)
        ku = _product(degree[low:high].astype(np.float64), np.finfo(float).eps / 2)
        if np.any(ku >= 1):
            raise ArithmeticError("nodal accumulation budget is not representable")
        gamma = np.zeros(high - low)
        keep = ku > 0
        gamma[keep] = np.nextafter(ku[keep] / np.nextafter(1 - ku[keep], -np.inf), np.inf)
        current = _fsum_groups(abs(local_q), offsets)
        evaluation = _sum2(_fsum_groups(edge_evaluation, offsets), _product(gamma, current))
        final = np.fromiter(
            (math.fsum(z) for z in zip(np.full(high - low, atol), _product(rtol, current), solve, evaluation)),
            dtype=np.float64, count=high - low,
        )
        result[:, low:high] = np.stack((_up(final), solve, evaluation))
    return result
