# SPDX-License-Identifier: MIT
"""Pressure loads for an explicitly defined closed tube liner."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = ["PressureLoad", "closed_tube_pressure"]


@dataclass(frozen=True)
class PressureLoad:
    """Enclosed volume and read-only Cartesian nodal loads in input row order."""

    volume_m3: float
    forces_N: np.ndarray
    force_increment_N: Optional[np.ndarray] = None


def _positions(value, name):
    raw = np.asarray(value)
    if (np.ma.isMaskedArray(value) or raw.ndim != 2 or raw.shape[1] != 3
            or raw.dtype.kind not in "iuf"):
        raise ValueError(f"{name} must be an unmasked real (N, 3) array")
    result = raw.astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _sealed(value):
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def _faces(x, v, normal):
    # A face centre is linear in its corners. Use signed tetrahedra for
    # volume, then return the area gradient of the assembled closed surface.
    center = x.mean(axis=1, keepdims=True)
    a = x - center
    b = np.roll(a, -1, axis=1)
    twice_area = np.cross(a, b)
    if np.any(np.sum(twice_area * normal, axis=-1) <= 0.):
        raise ValueError("liner face is inverted, collapsed, or misordered")

    def redistribute(area):
        return (area + np.roll(area, 1, axis=1)
                + area.mean(axis=1, keepdims=True)) / 6.

    action = None
    if v is not None:
        da = v - v.mean(axis=1, keepdims=True)
        db = np.roll(da, -1, axis=1)
        action = redistribute(np.cross(da, b) + np.cross(a, db))
    return float(np.sum(center * twice_area) / 6.), redistribute(twice_area), action


def closed_tube_pressure(node_pos_m, ring_rows, pressure_pa, *, direction_m=None):
    """Map uniform internal-minus-external pressure (Pa) to nodal forces (N).

    Supply current positions in metres and unique zero-based integer rows as
    an (R, M) array, R >= 2 and M >= 3. Rows are not stable graph IDs. Rings
    advance from inlet to outlet; order each ring by the right-hand rule
    about that axis, without repeating its first vertex. Points not listed
    in the rings receive zero load. Equal-size rings must match one-to-one
    between consecutive stations. The liner is assumed to move with these
    nodes, and both closed end caps transmit their loads to the frame.
    Each wall quad and each end ring uses a triangle fan about its vertex
    mean. For warped quads, the loads and volume refer to this discrete
    surface, not to an alternative diagonal or a smooth liner.

    The near-straight liner must have star-shaped transverse rings and no
    self-intersections. Local winding and face checks do not certify the
    latter. This is not pressure on an open or porous network by itself.
    With p fixed, the force is p times the volume gradient. If supplied,
    direction_m is a Cartesian position increment (same shape and units as
    the positions); force_increment_N is the tangent action on that vector.
    It enters an internal-minus-external tangent with a minus sign. The
    operator does not solve equilibrium or update the loading geometry.
    """
    x = _positions(node_pos_m, "node_pos_m")
    rows = np.asarray(ring_rows)
    if (np.ma.isMaskedArray(ring_rows) or rows.ndim != 2
            or rows.shape[0] < 2 or rows.shape[1] < 3
            or rows.dtype.kind not in "iu" or rows.min() < 0 or rows.max() >= len(x)
            or np.unique(rows).size != rows.size):
        raise ValueError("ring_rows must have at least two rings of three distinct valid rows")
    rows = rows.astype(np.intp, copy=False)
    p = np.asarray(pressure_pa)
    if (np.ma.isMaskedArray(pressure_pa) or p.ndim or p.dtype.kind not in "iuf"
            or not np.isfinite(float(p))):
        raise ValueError("pressure_pa must be a finite real scalar")
    p = float(p)
    direction = None if direction_m is None else _positions(direction_m, "direction_m")
    if direction is not None and direction.shape != x.shape:
        raise ValueError("direction_m must match node_pos_m")

    def wall(a):
        if a is None:
            return None
        b = np.roll(a, -1, axis=1)
        return np.stack((a[:-1], b[:-1], b[1:], a[1:]), axis=-2).reshape(-1, 4, 3)

    def caps(a):
        return None if a is None else np.stack((a[0, ::-1], a[-1]))

    def assemble(side, end):
        f = side.reshape(len(rows) - 1, rows.shape[1], 4, 3)
        loads = np.zeros((*rows.shape, 3))
        loads[:-1] += f[:, :, 0] + np.roll(f[:, :, 1], 1, axis=1)
        loads[1:] += f[:, :, 3] + np.roll(f[:, :, 2], 1, axis=1)
        loads[0] += end[0, ::-1]
        loads[-1] += end[1]
        out = np.zeros_like(x)
        out[rows] = loads * (np.float64(scale) * p * scale)
        return _sealed(out)

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            r = x[rows] - x[rows[0, 0]]
            scale = float(np.max(np.abs(r)))
            if scale == 0.:
                raise ValueError("liner must have a nonzero extent")
            r /= scale
            dr = None if direction is None else (direction[rows] - direction[rows[0, 0]]) / scale
            centers = r.mean(axis=1)
            axis = centers[-1] - centers[0]
            if np.any(np.diff(centers, axis=0) @ axis <= 0.):
                raise ValueError("ring centres must advance along the tube axis")
            axis /= np.linalg.norm(axis)
            radial = r - centers[:, None]
            radial -= (radial @ axis)[..., None] * axis
            nxt = np.roll(radial, -1, axis=1)
            sine = np.cross(radial, nxt) @ axis
            angles = np.arctan2(sine, np.sum(radial * nxt, axis=-1))
            if np.any(sine <= 0.) or not np.allclose(angles.sum(axis=1), 2. * np.pi, atol=1e-12, rtol=1e-10):
                raise ValueError("rings must wind positively exactly once")
            side_volume, side, dside = _faces(wall(r), wall(dr), wall(radial).mean(axis=1, keepdims=True))
            end_volume, end, dend = _faces(caps(r), caps(dr), np.stack((-axis, axis))[:, None])
            volume = float((np.float64(side_volume + end_volume) * scale) * scale * scale)
            if not np.isfinite(volume) or volume <= 0.:
                raise ValueError("liner must enclose a positive finite volume")
            return PressureLoad(volume, assemble(side, end),
                                None if direction is None else assemble(dside, dend))
    except FloatingPointError as exc:
        raise ValueError("liner load calculation exceeds the floating-point range") from exc
