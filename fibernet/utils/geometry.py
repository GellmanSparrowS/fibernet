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
    d = seg_end - seg_start
    L2 = np.dot(d, d)
    if L2 < 1e-12:
        return np.linalg.norm(point - seg_start)
    t = np.clip(np.dot(point - seg_start, d) / L2, 0, 1)
    projection = seg_start + t * d
    return np.linalg.norm(point - projection)
