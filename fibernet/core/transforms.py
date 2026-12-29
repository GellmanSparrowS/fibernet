"""
Geometric transforms for StructureGraph.

All transforms are **functional** — they return a new StructureGraph
without modifying the input. Boundary flags are updated correctly
(e.g., mirror_x swaps x_min and x_max flags).

Supported transforms:
- translate: Shift all nodes by an offset vector
- rotate: Rotate around a point (2D) or axis (3D)
- mirror: Reflect across an axis (2D) or plane (3D)
- scale: Uniform or non-uniform scaling around a center point
- compose: Chain multiple transforms into a single operation

Examples
--------
>>> from fibernet.core.structure_graph import StructureGraph
>>> from fibernet.core.transforms import translate, rotate, mirror_x, compose
>>> g = StructureGraph(dimension=2)
>>> g.add_polyline([(0,0), (10,0), (10,10), (0,10)], closed=True)
>>> g2 = translate(g, [20, 0])
>>> g3 = rotate(g, angle=45)
>>> g4 = mirror_x(g)
>>> from fibernet.core.transforms import make_translate, make_rotate
>>> g5 = compose(g, make_translate([5,0]), make_rotate(90), mirror_x)
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from fibernet.core.structure_graph import StructureGraph, _reject_masked_coordinates


# ---------------------------------------------------------------------------
# Low-level matrix helpers
# ---------------------------------------------------------------------------

def _rotation_matrix_2d(angle_deg: float) -> np.ndarray:
    """2D rotation matrix for angle in degrees."""
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rotation_matrix_3d(angle_deg: float, axis: Sequence[float]) -> np.ndarray:
    """3D rotation matrix (Rodrigues) for angle in degrees around axis."""
    _reject_masked_coordinates(axis, "axis")
    try:
        raw_axis = np.asarray(axis)
        if (raw_axis.shape != (3,) or np.iscomplexobj(raw_axis)
                or any(np.iscomplexobj(value) for value in raw_axis)):
            raise ValueError("invalid axis shape or complex components")
        axis = np.asarray(raw_axis, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("axis must be a finite nonzero 3-vector") from exc
    if not np.all(np.isfinite(axis)):
        raise ValueError("axis must be a finite nonzero 3-vector")
    magnitude = np.max(np.abs(axis))
    if magnitude == 0.0:
        raise ValueError("axis must be a finite nonzero 3-vector")
    # Scale before taking a norm: squaring raw finite components can overflow
    # or underflow even though their direction is a valid rotation axis.
    axis = axis / magnitude
    axis = axis / np.linalg.norm(axis)
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    x, y, z = axis
    C = 1 - c
    return np.array([
        [c + x*x*C,    x*y*C - z*s,  x*z*C + y*s],
        [y*x*C + z*s,  c + y*y*C,    y*z*C - x*s],
        [z*x*C - y*s,  z*y*C + x*s,  c + z*z*C  ],
    ])


def _apply_transform_to_graph(
    graph: StructureGraph,
    transform_node: Callable[[np.ndarray], np.ndarray],
    transform_internal: Callable[[np.ndarray], np.ndarray],
    boundary_transform: Callable[[tuple], tuple],
) -> StructureGraph:
    """Transform a detached copy without welding or reallocating stable IDs."""
    g = graph.copy()
    # Retain the transform-local defensive box copy through the public getter.
    g.box_size = graph.box_size
    g._spatial_hash = {}
    for nid, node in g._nodes.items():
        node.position = transform_node(node.position.copy())
        node.boundary = boundary_transform(node.boundary)
        key = g._pos_key(node.position)
        g._spatial_hash.setdefault(key, []).append(nid)

    for edge in g._edges.values():
        if edge.internal_points is not None and len(edge.internal_points):
            edge.internal_points = np.array([
                transform_internal(pt.copy()) for pt in edge.internal_points
            ])
    return g


# ---------------------------------------------------------------------------
# Public transforms
# ---------------------------------------------------------------------------

def translate(
    graph: StructureGraph,
    offset: Sequence[float],
) -> StructureGraph:
    """Translate all nodes by an offset vector.

    Parameters
    ----------
    graph : StructureGraph
    offset : (dx, dy[, dz])

    Returns
    -------
    StructureGraph
    """
    _reject_masked_coordinates(offset, "offset")
    off = np.asarray(offset, dtype=np.float64).ravel()
    if len(off) == 2:
        off = np.append(off, 0.0)

    def t_node(pos):
        return pos + off

    def t_bnd(b):
        return b

    return _apply_transform_to_graph(graph, t_node, t_node, t_bnd)


def rotate(
    graph: StructureGraph,
    angle: float,
    center: Optional[Sequence[float]] = None,
    axis: Optional[Sequence[float]] = None,
) -> StructureGraph:
    """Rotate the graph around a center point (2D) or axis (3D).

    Parameters
    ----------
    graph : StructureGraph
    angle : float
        Rotation angle in degrees (counter-clockwise for 2D).
    center : (cx, cy[, cz]), optional
        Center of rotation. Defaults to origin.
    axis : (ax, ay, az), optional
        Finite, nonzero rotation axis for 3D. Only its direction matters;
        it need not be normalized. Defaults to z-axis (0,0,1).
        Ignored for 2D graphs, which rotate in the xy-plane.

    Returns
    -------
    StructureGraph

    Raises
    ------
    ValueError
        If an explicit 3D axis is not a finite, nonzero 3-vector.
    """
    ctr = np.zeros(3)
    if center is not None:
        _reject_masked_coordinates(center, "center")
        ctr = np.asarray(center, dtype=np.float64).ravel()
        if len(ctr) == 2:
            ctr = np.append(ctr, 0.0)

    if graph.dimension == 2 or axis is None:
        R = _rotation_matrix_2d(angle)
    else:
        R = _rotation_matrix_3d(angle, axis)

    def t_node(pos):
        return R @ (pos - ctr) + ctr

    def t_bnd(b):
        return b  # rotation doesn't change boundary flags semantically

    return _apply_transform_to_graph(graph, t_node, t_node, t_bnd)


def mirror(
    graph: StructureGraph,
    axis: str = "x",
    origin: float = 0.0,
) -> StructureGraph:
    """Reflect the graph across a line (2D) or plane (3D).

    Parameters
    ----------
    graph : StructureGraph
    axis : str
        Mirror axis: 'x', 'y', or 'z'. Reflects the coordinate along that axis.
        E.g., mirror(axis='x') flips x-coordinates: x → 2*origin - x.
    origin : float
        Position of the mirror line/plane along the axis.

    Returns
    -------
    StructureGraph
    """
    ax_idx = {"x": 0, "y": 1, "z": 2}[axis.lower()]

    def t_node(pos):
        pos[ax_idx] = 2 * origin - pos[ax_idx]
        return pos

    # Boundary flag swap
    def t_bnd(b):
        b = list(b)
        # boundary = (x_min, x_max, y_min, y_max, z_min, z_max)
        idx_lo = ax_idx * 2
        idx_hi = idx_lo + 1
        b[idx_lo], b[idx_hi] = b[idx_hi], b[idx_lo]
        return tuple(b)

    return _apply_transform_to_graph(graph, t_node, t_node, t_bnd)


def mirror_x(graph: StructureGraph, origin: float = 0.0) -> StructureGraph:
    """Mirror across the y-axis (flip x). Shortcut for mirror(axis='x')."""
    return mirror(graph, axis="x", origin=origin)


def mirror_y(graph: StructureGraph, origin: float = 0.0) -> StructureGraph:
    """Mirror across the x-axis (flip y). Shortcut for mirror(axis='y')."""
    return mirror(graph, axis="y", origin=origin)


def mirror_z(graph: StructureGraph, origin: float = 0.0) -> StructureGraph:
    """Mirror across the xy-plane (flip z). Shortcut for mirror(axis='z')."""
    return mirror(graph, axis="z", origin=origin)


def scale(
    graph: StructureGraph,
    factor: Union[float, Sequence[float]],
    center: Optional[Sequence[float]] = None,
) -> StructureGraph:
    """Scale the graph uniformly or non-uniformly.

    Parameters
    ----------
    graph : StructureGraph
    factor : float or (sx, sy[, sz])
        Scale factor(s). Python and NumPy real numeric scalars, including
        zero-dimensional numeric arrays, scale coordinates and radii uniformly.
        Array-like vectors scale coordinates only, even when all components
        are equal. A masked real-numeric scalar is rejected instead of using
        hidden data.
    center : (cx, cy[, cz]), optional
        Center of scaling. Defaults to origin.

    Returns
    -------
    StructureGraph
    """
    if np.ma.isMaskedArray(factor) and np.ndim(factor) == 0 and np.ma.is_masked(factor):
        raise ValueError("factor must not contain a masked scalar")
    _reject_masked_coordinates(factor, "factor")
    # Normalize previously unrecognized NumPy scalars once for both branches.
    # Retain existing Python/float64 scalar arithmetic, including promotion
    # with a stored low-precision NumPy radius.
    if not isinstance(factor, (int, float)) and ((
        isinstance(factor, (np.integer, np.floating))
        and factor.dtype.kind in 'iuf'
    ) or (
        isinstance(factor, np.ndarray)
        and factor.ndim == 0
        and factor.dtype.kind in 'iuf'
    )):
        if np.ma.isMaskedArray(factor) and np.ma.is_masked(factor):
            raise ValueError("factor must not contain a masked scalar")
        factor = float(factor)

    ctr = np.zeros(3)
    if center is not None:
        _reject_masked_coordinates(center, "center")
        ctr = np.asarray(center, dtype=np.float64).ravel()
        if len(ctr) == 2:
            ctr = np.append(ctr, 0.0)

    if isinstance(factor, (int, float)):
        sf = np.array([factor, factor, factor], dtype=np.float64)
    else:
        sf = np.asarray(factor, dtype=np.float64).ravel()
        if len(sf) == 1:
            sf = np.repeat(sf, 3)
        elif len(sf) == 2:
            sf = np.append(sf, 1.0)
        elif len(sf) != 3:
            raise ValueError("scale factor requires one, two, or three components")

    def t_node(pos):
        return (pos - ctr) * sf + ctr

    # Scale radius of edges if uniform
    def t_bnd(boundary):
        b = list(boundary)
        for axis in range(3):
            if sf[axis] < 0:
                b[2*axis], b[2*axis+1] = b[2*axis+1], b[2*axis]
        return tuple(b)

    g = _apply_transform_to_graph(graph, t_node, t_node, t_bnd)

    # Adjust edge radii for uniform scaling
    if isinstance(factor, (int, float)):
        for eid, edge in g._edges.items():
            edge.radius = abs(factor) * edge.radius

    # Update box_size if present
    if g.box_size is not None:
        g.box_size = g.box_size * np.abs(sf)

    return g


def compose(
    graph: StructureGraph,
    *transforms: Callable[[StructureGraph], StructureGraph],
) -> StructureGraph:
    """Apply a sequence of transforms in order.

    Parameters
    ----------
    graph : StructureGraph
    *transforms : callables
        Each callable takes a StructureGraph and returns a StructureGraph.

    Returns
    -------
    StructureGraph

    Examples
    --------
    >>> g2 = compose(g, make_translate([5, 0]), make_rotate(45), mirror_x)
    """
    result = graph if transforms else graph.copy()
    for t in transforms:
        result = t(result)
    return result


# ---------------------------------------------------------------------------
# Convenience: transform factory functions (for use with compose)
# ---------------------------------------------------------------------------

def make_translate(offset: Sequence[float]) -> Callable:
    """Create a translate transform function."""
    return lambda g: translate(g, offset)


def make_rotate(angle: float, center=None, axis=None) -> Callable:
    """Create a rotate transform function."""
    return lambda g: rotate(g, angle, center=center, axis=axis)


def make_mirror(axis: str = "x", origin: float = 0.0) -> Callable:
    """Create a mirror transform function."""
    return lambda g: mirror(g, axis=axis, origin=origin)


def make_scale(factor, center=None) -> Callable:
    """Create a scale transform function."""
    return lambda g: scale(g, factor, center=center)
