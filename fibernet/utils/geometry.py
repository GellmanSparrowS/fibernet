"""
Geometric utility functions for fiber networks.

Provides:
- Distance computations
- Intersection detection
- Coordinate transforms
- Rotation matrices
"""

import numpy as np
from typing import Tuple, Optional


def rotation_matrix_x(angle: float) -> np.ndarray:
    """3x3 rotation matrix around x-axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rotation_matrix_y(angle: float) -> np.ndarray:
    """3x3 rotation matrix around y-axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotation_matrix_z(angle: float) -> np.ndarray:
    """3x3 rotation matrix around z-axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rotation_matrix_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """3x3 rotation matrix from axis-angle representation (Rodrigues)."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0],
    ])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def segment_distance(p1: np.ndarray, p2: np.ndarray,
                     p3: np.ndarray, p4: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Minimum distance between two line segments (p1-p2 and p3-p4).
    
    Returns (distance, closest_point_on_seg1, closest_point_on_seg2).
    """
    span1, span2, offset = (
        np.asarray(v, dtype=float) - np.asarray(u, dtype=float)
        for v, u in ((p2, p1), (p4, p3), (p1, p3))
    )
    scale = max(np.max(np.abs(span1)), np.max(np.abs(span2)), np.max(np.abs(offset)))
    if scale == 0.0:
        return 0.0, p1, p3
    d1, d2, r = span1 / scale, span2 / scale, offset / scale
    a, e = np.dot(d1, d1), np.dot(d2, d2)
    f = np.dot(d2, r)

    if a == 0.0:
        s = 0.0
        t = min(max(f / e, 0.0), 1.0) if e else 0.0
    else:
        c = np.dot(d1, r)
        if e == 0.0:
            s, t = min(max(-c / a, 0.0), 1.0), 0.0
        else:
            b = np.dot(d1, d2)
            denom = a * e - b * b
            if denom > 1e-8 * a * e:
                s = min(max((b * f - c * e) / denom, 0.0), 1.0)
            else:
                # Use the exterior products near parallelism to avoid subtracting
                # almost identical squared lengths. This also handles 2D inputs.
                wedge = np.outer(d1, d2) - np.outer(d2, d1)
                denom = np.sum(wedge * wedge)
                off = np.outer(r, d2) - np.outer(d2, r)
                s = min(max(-np.sum(off * wedge) / denom, 0.0), 1.0) if denom else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, min(max(-c / a, 0.0), 1.0)
            elif t > 1.0:
                t, s = 1.0, min(max((b - c) / a, 0.0), 1.0)

    cp1, cp2 = p1 + s * span1, p3 + t * span2
    return scale * np.linalg.norm(r + s * d1 - t * d2), cp1, cp2


def point_to_segment_distance(point: np.ndarray, seg_start: np.ndarray, seg_end: np.ndarray) -> float:
    """Distance from a point to a line segment."""
    from fibernet.utils._data_validation import reject_masked
    import math
    def check_subnormals(vector):
        # Inspect stored bits before comparisons: DAZ can make a nonzero
        # subnormal compare equal to zero. Never silently lose geometry.
        magnitude = vector.view(np.uint64) & np.uint64(0x7fffffffffffffff)
        if np.any((magnitude > 0) & (magnitude < np.uint64(0x0010000000000000))):
            witness = float(np.array([1], dtype=np.uint64).view(np.float64)[0])
            if not (witness > 0.0 and witness + witness > 0.0):
                raise ValueError("segment coordinates require subnormal arithmetic")

    def coordinates(value):
        reject_masked(value, "segment coordinate")
        # Preserve the original types until validation; a complex-to-real
        # cast is not an admissible geometry transformation.
        raw = np.asarray(value if isinstance(value, np.ndarray) else np.asarray(value, dtype=object))
        if raw.dtype.kind == 'O':
            if any(isinstance(x, (bool, np.bool_, np.timedelta64))
                   or not isinstance(x, (int, float, np.integer, np.floating))
                   for x in raw.flat):
                raise ValueError("segment coordinates must be real numbers")
        elif raw.dtype.kind not in 'iuf':
            raise ValueError("segment coordinates must be real numbers")
        try:
            with np.errstate(over='raise', invalid='raise', under='ignore'):
                out = raw.astype(float)
        except (ValueError, TypeError, OverflowError, FloatingPointError) as exc:
            raise ValueError("segment coordinates must be finite float64 values") from exc
        if not np.isfinite(out).all():
            raise ValueError("segment coordinates must be finite float64 values")
        if raw.dtype.kind in 'iu' or (raw.dtype.kind == 'f' and raw.dtype.itemsize > 8):
            with np.errstate(over='ignore', invalid='ignore', under='ignore'):
                if np.any(out.astype(raw.dtype) != raw):
                    raise ValueError("segment coordinates must be exactly representable in float64")
        if raw.dtype.kind == 'O':
            for before, after in zip(raw.flat, out.flat):
                if ((isinstance(before, (int, np.integer)) and int(before) != int(after))
                        or (isinstance(before, np.floating) and before.dtype.itemsize > 8
                            and type(before)(after) != before)
                        or (before != 0 and after == 0)):
                    raise ValueError("segment coordinates must be exactly representable in float64")
        check_subnormals(out)
        return out

    def relative(x, y):
        with np.errstate(over='ignore', invalid='ignore', under='ignore'):
            v = x - y
        if not np.isfinite(v).all():
            raise ValueError("relative segment coordinates exceed float64 range")
        if np.any((v == 0.0) & (x != y)):
            raise ValueError("relative segment coordinates require subnormal arithmetic")
        check_subnormals(v)
        return v

    def distance(vector):
        # math.hypot itself can return NaN on representable huge arguments
        # when a native runtime has enabled FTZ/DAZ. Normalize explicitly by
        # division (not a reciprocal, which could itself be subnormal).
        check_subnormals(vector)
        scale = float(np.max(np.abs(vector)))
        if scale == 0.0:
            return 0.0
        with np.errstate(under='ignore'):
            norm = math.hypot(*(vector / scale))
        value = scale * norm
        if not math.isfinite(value):
            raise ValueError("point-to-segment distance exceeds float64 range")
        return value

    p, a, b = (coordinates(v) for v in (point, seg_start, seg_end))
    if (p.ndim != 1 or p.shape != a.shape or p.shape != b.shape or not p.size
            or not all(np.isfinite(v).all() for v in (p, a, b))):
        raise ValueError("point and segment endpoints require matching finite vectors")
    span, offset = relative(b, a), relative(p, a)
    scale = np.max(np.abs(span))
    if scale == 0:
        return distance(offset)
    d = span / scale
    offset_scale = np.max(np.abs(offset))
    if offset_scale == 0:
        return 0.0
    v = np.dot(offset/offset_scale, d) / np.dot(d, d)
    # Decide endpoints before multiplying by a potentially extreme scale ratio.
    if v <= 0:
        return distance(offset)
    if v >= float(scale)/float(offset_scale):
        return distance(relative(p, b))
    t = v * offset_scale / scale if offset_scale <= scale else v / (float(scale)/float(offset_scale))
    return distance(relative(offset, t*span))
