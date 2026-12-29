"""Private shared finite-objective and Pareto contracts."""
import numpy as np


def finite_scalar(value):
    if np.ma.isMaskedArray(value):
        raise ValueError("objective must not be masked")
    x = np.asarray(value)
    if x.shape != () or x.dtype.kind not in "iuf" or not np.isfinite(x):
        raise ValueError("objective must be a finite real scalar")
    result = float(x)
    if not np.isfinite(result):
        raise ValueError("objective must remain finite in float64")
    return result


def objective_row(record, keys):
    return [finite_scalar(record[key]) for key in keys]


def hypervolume_max(points, reference=None):
    """Union of axis-aligned boxes below maximizing points and above reference."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or not points.shape[1] or not np.isfinite(points).all():
        raise ValueError("hypervolume requires a finite objective matrix")
    low, high = points.min(axis=0), points.max(axis=0)
    if reference is None:
        reference = low - .1 * np.maximum(np.abs(low), 1.)
    reference = np.asarray(reference, dtype=float)
    if reference.shape != low.shape or not np.isfinite(reference).all() or np.any(reference > low):
        raise ValueError("reference must be finite and weakly worse than every objective")
    if points.shape[1] == 1:
        return float(high[0] - reference[0])
    if points.shape[1] == 2:
        ordered = points[np.argsort(points[:, 0])]
        widths = np.diff(np.r_[reference[0], ordered[:, 0]])
        heights = np.maximum.accumulate(ordered[::-1, 1])[::-1] - reference[1]
        return float(widths @ heights)
    # Retain the established deterministic Monte Carlo approximation in >2D.
    samples = np.random.RandomState(42).uniform(reference, high, (10000, points.shape[1]))
    dominated = np.zeros(len(samples), dtype=bool)
    for point in points:
        dominated |= np.all(samples <= point, axis=1)
    return float(dominated.mean() * np.prod(high-reference))
