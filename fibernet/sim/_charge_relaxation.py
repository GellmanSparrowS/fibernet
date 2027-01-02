"""Private fixed-geometry reference for passive charge redistribution."""

import numpy as np
from scipy.linalg import helmert, solve_triangular
from scipy.sparse import csr_matrix, issparse, isspmatrix_csr, triu
from scipy.sparse.csgraph import connected_components


def _require_exact_float64(value, name):
    """Validate original scalars before NumPy promotion can erase information."""
    if np.ma.isMaskedArray(value) or np.ma.is_masked(value):
        raise ValueError(f"{name} must not contain masked values")
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must contain non-boolean real numbers")
    if isinstance(value, (np.datetime64, np.timedelta64)):
        raise ValueError(f"{name} must not contain date or duration values")
    if type(value) in (list, tuple):
        for item in value:
            _require_exact_float64(item, name)
        return
    if type(value) is int or isinstance(value, np.integer):
        try:
            converted = float(value)
            exact = np.isfinite(converted) and int(converted) == int(value)
        except (ValueError, OverflowError):
            exact = False
        if not exact:
            raise ValueError(f"{name} cannot be represented exactly in float64")
        return
    if type(value) is float:
        return
    if type(value) in (np.ndarray, np.memmap) or isinstance(value, np.floating):
        raw = np.asarray(value)
        if raw.dtype.kind in "mM":
            raise ValueError(f"{name} must not contain date or duration values")
        if raw.dtype.kind not in "iuf":
            raise ValueError(f"{name} must contain non-boolean real numbers")
        if (raw.dtype.kind in "iu" and raw.dtype.itemsize >= 8
                or raw.dtype.kind == "f" and raw.dtype.itemsize > 8):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                converted = raw.astype(np.float64)
                if not np.isfinite(converted).all() or not np.array_equal(
                        converted.astype(raw.dtype), raw):
                    raise ValueError(f"{name} cannot be represented exactly in float64")
        return
    raise ValueError(f"{name} must use real scalars, plain NumPy arrays, memmaps, lists or tuples")


def _real_array(values, name):
    _require_exact_float64(values, name)
    a = np.asarray(values)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real numbers")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        converted = a.astype(float, copy=False)
        # Also verify actual dtypes from array-like providers. A caller's
        # earlier explicit lossy conversion cannot be recovered here.
        if (a.dtype.kind in "iu" and a.dtype.itemsize >= 8
                or a.dtype.kind == "f" and a.dtype.itemsize > 8):
            if not np.array_equal(converted.astype(a.dtype), a):
                raise ValueError(f"{name} cannot be represented exactly in float64")
    if not np.isfinite(converted).all() or np.any((a != 0) & (converted == 0)):
        raise ValueError(f"{name} is outside float64 range")
    return converted


def advance_passive_charge(charge_C, inverse_capacitance_V_per_C, branches_S,
                           ground_S, duration_s):
    """Return (charge in C, Joule heat in J) over one constant interval.

    All rows use the caller's order. Branches is a symmetric, nonnegative
    conductance adjacency with zero diagonal; ground is explicit conductance
    to zero voltage. A = inverse_capacitance is symmetric positive definite.
    The default dense route supports at most 128 coupled capacitance rows.
    An explicit canonical CSR branch matrix together with a positive 1D
    diagonal inverse-capacitance field selects the bounded sparse route.
    Neither route detects contact, estimates capacitance, prescribes a leakage
    law, or changes geometry. Split at electrical events; unresolved rates
    or intervals are rejected.
    """
    # An explicit CSR conductance graph with a one-dimensional diagonal
    # inverse-capacitance field selects the bounded sparse path. The original
    # dense mutual-capacitance route remains unchanged.
    if issparse(branches_S):
        if not isspmatrix_csr(branches_S):
            raise ValueError("explicit canonical CSR branch matrix required")
        if any(np.ma.isMaskedArray(x) for x in
               (charge_C, inverse_capacitance_V_per_C, ground_S, duration_s, branches_S.data)):
            raise ValueError("unmasked passive charge sparse inputs required")
        q = _real_array(charge_C, "charge")
        a = _real_array(inverse_capacitance_V_per_C, "diagonal inverse capacitance")
        ground = _real_array(ground_S, "ground")
        dt = _real_array(duration_s, "duration")
        b = branches_S
        n = q.size
        if (b.shape != (n, n)
                or q.shape != (n,) or a.shape != (n,) or ground.shape != (n,)
                or dt.ndim or dt < 0 or np.any(a <= 0) or np.any(ground < 0)):
            raise ValueError("explicit canonical CSR and diagonal inverse capacitance required")
        # Reject mutated CSR internals before any sparse transpose or kernel.
        ptr, idx = b.indptr, b.indices
        if n > 2_000_000 or b.data.size > 12_000_000:
            raise ValueError("bounded sparse branch storage inventory")
        if (any(type(x) is not np.ndarray for x in (ptr, idx, b.data))
                or ptr.dtype.kind != "i" or idx.dtype.kind != "i"
                or ptr.dtype.itemsize not in (4, 8) or idx.dtype.itemsize not in (4, 8)
                or b.data.ndim != 1 or ptr.shape != (n + 1,) or idx.ndim != 1 or idx.size != b.data.size
                or ptr[0] != 0 or ptr[-1] != idx.size or np.any(ptr[1:] < ptr[:-1])
                or np.any(idx < 0) or np.any(idx >= n)):
            raise ValueError("invalid CSR branch structure")
        breaks = np.flatnonzero(idx[1:] <= idx[:-1]) + 1
        at = np.searchsorted(ptr, breaks)
        if np.any(at >= ptr.size) or np.any(ptr[at] != breaks):
            raise ValueError("strict sorted unique CSR branch rows required")
        values = _real_array(b.data, "branches")
        if (np.any(values < 0) or np.any(b.diagonal() != 0)
                or (b != b.T).nnz):
            raise ValueError("branches must be symmetric, nonnegative and loop-free")
        upper = triu(b, k=1, format="coo")
        rows = np.lexsort((upper.col, upper.row))
        positive = upper.data[rows] > 0
        edges = np.stack((upper.row[rows][positive], upper.col[rows][positive]), axis=1)
        conductance = _real_array(upper.data[rows][positive], "branch conductance")
        from ._sparse_charge_relaxation import advance_with_small_component_fallback
        result, heat, _ = advance_with_small_component_fallback(q, a, edges, conductance, ground, float(dt))
        return result, heat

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
