"""Exact binary-continuation partition validation for a research checkpoint."""
from numbers import Integral
import numpy as np


def validate_partition(accepted, pending, refinements, steps, max_depth=6):
    """Check the accepted/pending history as one dyadic partition.

    No floating tolerance is used for persisted fractions: every endpoint is
    reconstructed by the same integer tick division used by the solver.
    """
    if (not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 1
            or not isinstance(refinements, Integral) or isinstance(refinements, bool)
            or not 0 <= refinements <= 4 * steps):
        raise ValueError("invalid continuation counters")
    t = np.asarray(accepted, dtype=np.float64)
    q = np.asarray(pending, dtype=np.float64)
    if (t.ndim != 1 or len(t) > 5 * steps or q.ndim != 2 or q.shape[1] != 2
            or len(t) + len(q) != steps + refinements
            or not np.isfinite(t).all() or not np.isfinite(q).all()):
        raise ValueError("invalid continuation partition")
    scale = 1 << max_depth
    denom = steps * scale
    all_t = np.r_[t, q[:, 0]]
    if np.any((all_t <= 0) | (all_t > 1)):
        raise ValueError("invalid continuation endpoint")
    ticks = np.rint(all_t * denom).astype(np.int64)
    # Reconstruct each exact floating midpoint by replaying its binary path.
    # Repeated bisection can differ by multiple ulps from tick/denom.
    def endpoint(tick):
        base, remainder = divmod(int(tick), scale)
        if not remainder:
            return base / steps
        lo, hi = 0, scale
        left, right = base / steps, (base + 1) / steps
        while lo < hi:
            mid = (lo + hi) // 2
            value = .5 * (left + right)
            if remainder == mid:
                return value
            if remainder < mid:
                hi, right = mid, value
            else:
                lo, left = mid, value
        raise ValueError("invalid binary endpoint")

    reconstructed = np.array([endpoint(k) for k in ticks])
    if not np.array_equal(all_t, reconstructed):
        raise ValueError("off-grid continuation endpoint")
    widths = np.diff(np.r_[0, ticks])
    if ticks[-1] != denom or np.any(widths <= 0) or np.any(widths > scale):
        raise ValueError("incomplete continuation partition")
    if np.any((widths & (widths - 1)) != 0) or np.any((ticks - widths) % widths):
        raise ValueError("invalid dyadic continuation interval")
    depths = max_depth - (np.log2(widths).astype(np.int64))
    if not np.array_equal(depths[len(t):], q[:, 1]):
        raise ValueError("invalid pending continuation depth")
    return ticks, depths
