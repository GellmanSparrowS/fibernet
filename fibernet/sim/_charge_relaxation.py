"""Private fixed-geometry reference for passive charge redistribution."""

import numpy as np
from scipy.linalg import helmert, solve_triangular
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def _real_array(values, name):
    a = np.asarray(values)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real numbers")
    with np.errstate(over="ignore", under="ignore"):
        converted = a.astype(float, copy=False)
    if not np.isfinite(converted).all() or np.any((a != 0) & (converted == 0)):
        raise ValueError(f"{name} is outside float64 range")
    return converted


def advance_passive_charge(charge_C, inverse_capacitance_V_per_C, branches_S,
                           ground_S, duration_s):
    """Return (charge in C, Joule heat in J) over one constant interval.

    All rows use the caller's order. Branches is a symmetric, nonnegative
    conductance adjacency with zero diagonal; ground is explicit conductance
    to zero voltage. A = inverse_capacitance is symmetric positive definite.
    This small dense reference does not detect contact, estimate capacitance,
    prescribe a leakage law, or change geometry. Split at electrical events.
    Numerically unresolved relaxation modes are rejected, not dropped.
    """
    q = _real_array(charge_C, "charge")
    a = _real_array(inverse_capacitance_V_per_C, "inverse capacitance")
    b = _real_array(branches_S, "branches")
    g = _real_array(ground_S, "ground")
    dt = _real_array(duration_s, "duration")
    n = q.size
    if q.shape != (n,) or not 1 <= n <= 128:
        raise ValueError("expected one to 128 ordered charge values")
    if a.shape != (n, n) or not np.array_equal(a, a.T):
        raise ValueError("inverse capacitance must be symmetric and match charge")
    if (b.shape != (n, n) or not np.array_equal(b, b.T)
            or np.any(b < 0) or np.any(np.diag(b) != 0)):
        raise ValueError("branches must be symmetric, nonnegative and loop-free")
    if g.shape != (n,) or np.any(g < 0) or dt.ndim or dt < 0:
        raise ValueError("invalid ground conductance or interval duration")
    try:
        np.linalg.cholesky(a)
    except np.linalg.LinAlgError as exc:
        raise ValueError("inverse capacitance must be positive definite") from exc
    if dt == 0 or (not np.any(b) and not np.any(g)):
        return q.copy(), 0.0

    # Exact structural subspace: an isolated component has zero net exchange;
    # a grounded component can move along all coordinate directions.
    count, labels = connected_components(csr_matrix(b > 0), directed=False)
    basis = np.zeros((n, n))
    j = 0
    for label in range(count):
        idx = np.flatnonzero(labels == label)
        v = np.eye(len(idx)) if np.any(g[idx]) else helmert(len(idx), full=False).T
        width = v.shape[1]
        basis[np.ix_(idx, np.arange(j, j + width))] = v
        j += width
    v = basis[:, :j]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            l = np.linalg.cholesky(v.T @ a @ v)
            iso = (l.T @ v.T)
            # Assemble the reduced dissipative operator from voltage differences.
            i, j = np.nonzero(np.triu(b, k=1))
            w = (iso[:, i] - iso[:, j]) * np.sqrt(b[i, j])
            w0 = iso * np.sqrt(g)
            rates, modes = np.linalg.eigh(w @ w.T + w0 @ w0.T)
            floor = len(rates) * np.finfo(float).eps * rates[-1]
            if rates[0] <= floor:
                raise ValueError("charge relaxation modes are numerically unresolved")
            rhs = solve_triangular(l, v.T @ (a @ q), lower=True)
            coeff = modes.T @ rhs
            # Subtract the initial modal value via expm1, not cancellation.
            exponent = -rates * float(dt)
            if np.any(-exponent < np.finfo(float).tiny):
                raise ValueError("charge relaxation interval is below resolved range")
            change = modes @ (np.expm1(exponent) * coeff)
            change_q = v @ solve_triangular(l.T, change, lower=False)
            heat = float(np.dot(-np.expm1(2 * exponent) * coeff, coeff) / 2)
            q_next = q + change_q
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("ill-scaled passive charge interval") from exc
    if not np.isfinite(q_next).all() or not np.isfinite(heat):
        raise ValueError("nonfinite passive charge result")
    return q_next, heat
