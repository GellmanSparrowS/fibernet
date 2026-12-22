# SPDX-License-Identifier: MIT
"""Binary64 fast path for the linear transport roundoff budget."""

import math
import sys

import numpy as np


_F64 = np.finfo(np.float64)
_EPS = float(_F64.eps)
_PY_FLOAT = sys.float_info
_MASK = np.uint64(0x7fffffffffffffff)
_NORMAL = np.uint64(0x0010000000000000)
_INF = np.uint64(0x7ff0000000000000)
_BINARY64 = (
    (_F64.nmant, _F64.minexp, _F64.maxexp) == (52, -1022, 1024)
    and (_PY_FLOAT.radix, _PY_FLOAT.mant_dig,
         _PY_FLOAT.min_exp, _PY_FLOAT.max_exp) == (2, 53, -1021, 1024)
    and np.dtype(np.float64).itemsize == np.dtype(np.uint64).itemsize == 8
    and np.float64(1.0).view(np.uint64) == 0x3ff0000000000000
)


class _ScalarFallback(Exception):
    """The established scalar path owns this input or arithmetic mode."""


def _nearest_arithmetic():
    # Check both sides of 1: the opposite half-way ties reject each of the
    # three IEEE directed rounding modes. Check Python and NumPy separately.
    return (_BINARY64
            and 1. + _EPS/2 == 1. and 1. - _EPS/4 == 1.
            and np.add(1., _EPS/2) == 1. and np.subtract(1., _EPS/4) == 1.)


def _normal(x):
    # Bits, not numerical comparisons, identify DAZ-sensitive magnitudes.
    x = np.asarray(x)
    if x.dtype != np.float64:
        raise _ScalarFallback
    bits = x.view(np.uint64) & _MASK
    if np.any((bits >= _INF) | ((bits > 0) & (bits < _NORMAL))):
        raise _ScalarFallback
    return x


def _up(x):
    x = _normal(x)
    return _normal(np.where(x != 0, np.nextafter(x, np.inf), 0.))


def _product(*values):
    terms = [_normal(np.asarray(v, dtype=float)) for v in values]
    active = np.logical_and.reduce(np.broadcast_arrays(*(v != 0 for v in terms)))
    bound = np.ones_like(active, dtype=float)
    for value in terms:
        rounded = bound * np.where(active, value, 1.)
        # Positive operands yielding zero or subnormal must use the scalar
        # path, which is responsible for checking gradual underflow.
        if np.any((rounded == 0) & active):
            raise _ScalarFallback
        bound = _up(rounded)
    return np.where(active, bound, 0.)


def _fsum_rows(rows):
    return _up(np.array([math.fsum(row) for row in rows], dtype=float))


def _vector_roundoff_budget(conn, g, v, dv, q, rtol, current_atol_A):
    """Use the same per-operation rounding and incident-edge order as scalar."""
    if not _nearest_arithmetic() or any(np.ndim(a) != 1 for a in (g, v, dv, q)):
        raise _ScalarFallback
    n, e = len(v), len(g)
    if (conn.shape != (e, 2) or conn.dtype != np.int64
            or q.shape != (e,) or dv.shape != (e,)
            or np.any(conn < 0) or np.any(conn >= n)):
        raise _ScalarFallback

    try:
        with np.errstate(all='ignore'):
            g, v, dv, q = map(_normal, (g, v, dv, q))
            # At the smallest admitted magnitude the full ULP is still
            # normal. Larger magnitudes whose next-up overflows fall back.
            if any(np.any((np.abs(x) > 0) & (np.abs(x) < 2.**-970))
                   for x in (dv, q)):
                raise _ScalarFallback
            dv_ulp = np.where(dv != 0, np.spacing(np.abs(dv)), 0.)
            q_ulp = np.where(q != 0, np.spacing(np.abs(q)), 0.)
            # For two nonnegative terms, binary64 addition rounds the same
            # sum as fsum. All sums over general rows below still use fsum.
            edge = _up(_product(g, dv_ulp) + q_ulp)
            edge[g == 0] = 0.
            endpoint_scale = _up(np.abs(v[conn[:, 0]]) + np.abs(v[conn[:, 1]]))
            scale = _product(g, endpoint_scale)
            keys = conn.ravel()
            order = np.argsort(keys, kind='stable')
            count = np.bincount(keys, minlength=n)
            cuts = np.cumsum(count)[:-1]

            def grouped(values):
                return _fsum_rows(np.split(np.repeat(values, 2)[order], cuts))

            current_scale = grouped(np.abs(q))
            local_scale = grouped(scale)
            edge_evaluation = grouped(edge)
            solve = _product(32*_EPS, local_scale)
            ku = _product(count.astype(float), _EPS/2)
            if np.any(ku >= 1.):
                raise _ScalarFallback
            gamma = _up(ku / np.nextafter(1-ku, -np.inf))
            if np.any((ku != 0) & (gamma == 0)):
                raise _ScalarFallback
            evaluation = _up(edge_evaluation + _product(gamma, current_scale))
            allowed = _fsum_rows(zip(np.full(n, current_atol_A),
                                     _product(rtol, current_scale), solve, evaluation))
            return allowed, solve, evaluation
    except (FloatingPointError, OverflowError):
        raise _ScalarFallback from None
