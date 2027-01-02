"""
Tiling and welding engine for StructureGraph.

Tiles a unit cell into an NxM (2D) or NxMxK (3D) grid, automatically
welding shared nodes at cell boundaries.

Design
------
- Unit cell must have ``box_size`` set (the cell dimensions).
- Nodes on cell boundaries are automatically detected and merged.
- The result has correctly welded nodes where adjacent cells share edges.
- Boundary flags on outer-boundary nodes are set for downstream use.

The welding algorithm:
1. For each grid cell (i, j[, k]), copy the unit cell and translate it.
2. Add all nodes from all copies to a new graph (with merge=True).
   The StructureGraph's spatial hashing merges coincident nodes.
3. Set boundary flags on the outer boundary of the tiled structure.

Examples
--------
>>> from fibernet.core.structure_graph import StructureGraph
>>> from fibernet.core.tiling import tile_2d, tile_3d
>>> unit = make_square_unit(cell_size=10, n_internal=4)
>>> g = tile_2d(unit, grid=(3, 3))
>>> print(g)
StructureGraph(dim=2, nodes=..., edges=...)
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from itertools import product
from fractions import Fraction
from numbers import Integral, Real
from types import MappingProxyType
from collections.abc import Mapping
from collections import deque
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph, _reject_masked_coordinates
from fibernet.core.transforms import translate
from fibernet.core._grid_contract import normalize_grid


_NUMPY_SCALARS = tuple(np.dtype(name).type for name in (
    'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64',
    'float16', 'float32', 'float64', 'complex64', 'complex128'))
_NUMERIC_TYPE_IDS = frozenset(map(id, (int, float, complex) + _NUMPY_SCALARS))


def _known_equal(left, right, depth=0):
    """Compare plain data without consulting arbitrary user equality hooks.

    Unrecognized values and cyclic/deep containers prevent deduplication.
    Class IDs avoid invoking a custom metaclass's hashing or equality hooks.
    """
    if depth > 32:
        return False
    left_type_id = id(type(left))
    if (left_type_id in _NUMERIC_TYPE_IDS
            and id(type(right)) in _NUMERIC_TYPE_IDS):
        # Built-in int/float comparison retains exact integer identity, unlike
        # NumPy promotion of a large integer and a float to the same float64.
        a = left.item() if isinstance(left, np.generic) else left
        b = right.item() if isinstance(right, np.generic) else right
        return bool(a == b)
    if type(left) is not type(right):
        return False
    kind = type(left)
    if left is None:
        return True
    if any(kind is known for known in (bool, np.bool_, str, bytes)):
        return bool(left == right)
    if kind is np.ndarray:
        if left.shape != right.shape or left.dtype.kind not in 'biufcSU' or right.dtype.kind not in 'biufcSU':
            return False
        if left.dtype == right.dtype:
            return bool(np.array_equal(left, right))
        if left.dtype.kind in 'iufc' and right.dtype.kind in 'iufc':
            return all(_known_equal(a, b, depth + 1) for a, b in zip(left.flat, right.flat))
        return False
    if kind is list or kind is tuple:
        return len(left) == len(right) and all(
            _known_equal(a, b, depth + 1) for a, b in zip(left, right)
        )
    if kind is dict:
        if not all(type(key) is str for key in left) or not all(type(key) is str for key in right):
            return False
        return left.keys() == right.keys() and all(
            _known_equal(left[key], right[key], depth + 1) for key in left
        )
    if kind is Material:
        return _known_equal(vars(left), vars(right), depth + 1)
    return False


def _canonical_curve(node_i, node_j, internal_points):
    """Orient stored intermediate points by the welded endpoint IDs."""
    if internal_points is None:
        return np.empty((0, 3))
    return internal_points if node_i < node_j else internal_points[::-1]


def _same_curve(left, right, tolerance):
    if type(left) is not np.ndarray or type(right) is not np.ndarray:
        return False
    if left.shape != right.shape or left.dtype.kind not in 'iuf' or right.dtype.kind not in 'iuf':
        return False
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return False
    if np.array_equal(left, right):
        return True
    with np.errstate(over='ignore', invalid='ignore'):
        return bool(np.all(np.linalg.norm(left - right, axis=1) < tolerance))


def _place_node(result, node, new_position, boundary=None):
    """Keep metadata separate from constructor arguments and source ownership."""
    count = result.num_nodes
    node_id = result.add_node(new_position, boundary=boundary, merge=True)
    if result.num_nodes != count:
        result.nodes[node_id].metadata = copy.deepcopy(node.metadata)
    return node_id


def _maximum_shared_matching(compatible, candidate_count):
    """Match current fibers to distinct historical fibers by augmenting paths.

    Tolerance-based curve compatibility is not transitive. A maximum bipartite
    matching avoids increasing multiplicity merely because a greedy first match
    took the only candidate available to a later fiber.
    """
    owners = [None] * candidate_count
    for start in range(len(compatible)):
        queue = deque([start])
        parents = {start: None}
        seen_candidates = set()
        end = None
        while queue and end is None:
            current = queue.popleft()
            for candidate in compatible[current]:
                if candidate in seen_candidates:
                    continue
                seen_candidates.add(candidate)
                owner = owners[candidate]
                if owner is None:
                    end = (current, candidate)
                    break
                if owner not in parents:
                    parents[owner] = (current, candidate)
                    queue.append(owner)
        while end is not None:
            current, candidate = end
            owners[candidate] = current
            end = parents[current]
    return {current for current in owners if current is not None}


def _place_cell_edges(result, cell, id_map, offset, edge_groups):
    """Match shared fibers across cells while retaining cell multiplicity.

    Independent current-cell fibers are never compared with one another. For
    each welded endpoint pair, match as many compatible historical fibers as
    possible, then append unmatched fibers in their original source-edge order.
    """
    records = []
    current_groups = {}
    for edge_id in sorted(cell.edges):
        edge = cell.edges[edge_id]
        node_i, node_j = id_map[edge.node_i], id_map[edge.node_j]
        if node_i == node_j:
            continue  # Preserve the existing welded zero-length edge policy.
        internal = (None if edge.internal_points is None else
                    edge.internal_points + offset[None, :])
        curve = _canonical_curve(node_i, node_j, internal)
        pair = (min(node_i, node_j), max(node_i, node_j))
        current_groups.setdefault(pair, []).append(len(records))
        records.append((edge, node_i, node_j, internal, curve, pair))

    matched = set()
    for pair, indices in current_groups.items():
        candidates = edge_groups.get(pair, [])
        compatible = []
        for index in indices:
            edge, _, _, _, curve, _ = records[index]
            options = []
            for candidate_index, existing_id in enumerate(candidates):
                existing = result.edges[existing_id]
                if (_known_equal(edge.radius, existing.radius)
                        and _known_equal(edge.segments, existing.segments)
                        and _known_equal(edge.material, existing.material)
                        and _known_equal(edge.metadata, existing.metadata)
                        and _same_curve(curve, _canonical_curve(
                            existing.node_i, existing.node_j,
                            existing.internal_points), result.tolerance)):
                    options.append(candidate_index)
            compatible.append(options)
        matched.update(indices[index] for index in
                       _maximum_shared_matching(compatible, len(candidates)))

    for index, (edge, node_i, node_j, internal, _, pair) in enumerate(records):
        if index in matched:
            continue
        new_id = result.add_edge(
            node_i, node_j, radius=edge.radius,
            material=copy.deepcopy(edge.material), internal_points=internal,
            segments=edge.segments, allow_parallel=True,
        )
        result.edges[new_id].metadata = copy.deepcopy(edge.metadata)
        edge_groups.setdefault(pair, []).append(new_id)


def _geometry_bounds(graph):
    """Bounds of nodes and stored curve points in graph coordinate units."""
    points = [graph.node_positions()]
    points.extend(edge.internal_points for edge in graph.edges.values()
                  if edge.internal_points is not None and len(edge.internal_points))
    positions = np.vstack(points)
    if not len(positions):
        return np.zeros(3), np.zeros(3)
    return positions.min(axis=0), positions.max(axis=0)


def _detect_boundary_nodes(
    graph: StructureGraph,
    box_size: np.ndarray,
    tolerance: float,
) -> dict:
    """Detect which nodes lie on cell boundaries.

    Returns
    -------
    dict
        Maps node_id → tuple of booleans (x_min, x_max, y_min, y_max, z_min, z_max).
    """
    boundaries = {}
    w, h = box_size[0], box_size[1]
    d = box_size[2] if len(box_size) > 2 else 0.0

    for nid, node in graph.nodes.items():
        pos = node.position
        bnd = (
            abs(pos[0]) < tolerance,          # x_min
            abs(pos[0] - w) < tolerance,      # x_max
            abs(pos[1]) < tolerance,          # y_min
            abs(pos[1] - h) < tolerance,      # y_max
            abs(pos[2]) < tolerance if d > 0 else False,  # z_min
            abs(pos[2] - d) < tolerance if d > 0 else False,  # z_max
        )
        boundaries[nid] = bnd
    return boundaries


def _observed_cell_origin(graph, box, tol):
    """Locate a translated/reflected full cell without guessing partial-cell origins."""
    lo, hi = graph.bounding_box()
    return np.where(np.abs((hi-lo)-box) < tol, lo, 0.0)


def tile_2d(
    unit_cell: StructureGraph,
    grid: Union[int, Tuple[int, int]] = (3, 3),
    box_size: Optional[Sequence[float]] = None,
    tolerance: Optional[float] = None,
) -> StructureGraph:
    """Tile a 2D unit cell into an NxM grid.

    Parameters
    ----------
    unit_cell : StructureGraph
        The unit cell. Must have ``box_size`` set, or pass ``box_size`` explicitly.
    grid : int or (nx, ny)
        Nonnegative integer counts; integer scalars broadcast to both axes.
        Python/NumPy integers are accepted, bool and floats are rejected.
        A zero count retains the empty-tiling behavior.
    box_size : (w, h), optional
        Override the unit cell's box_size.
    tolerance : float, optional
        Node merging tolerance. Defaults to unit_cell.tolerance.

    Returns
    -------
    StructureGraph
        The tiled structure with welded nodes.

    Notes
    -----
    Independent parallel fibers within a cell are retained. Across cells,
    shared fibers match only when radius, material, discretization, metadata
    and oriented curve geometry agree; curve coordinates use the node-welding
    tolerance. Matching bundles retain their maximum multiplicity. Values that
    cannot be safely compared remain separate fibers.
    """
    grid = normalize_grid(grid, 2)
    nx, ny = grid

    if box_size is not None:
        bs = np.asarray(box_size, dtype=np.float64)
        if len(bs) == 2:
            bs = np.append(bs, 0.0)
    elif unit_cell.box_size is not None:
        bs = unit_cell.box_size
    else:
        # Auto-detect from bounding box
        bb_min, bb_max = unit_cell.bounding_box()
        bs = bb_max - bb_min
        bs[2] = 0.0

    tol = tolerance or unit_cell.tolerance
    w, h = bs[0], bs[1]

    if w < 1e-12 or h < 1e-12:
        raise ValueError(f"box_size must be positive, got ({w}, {h})")

    origin = _observed_cell_origin(unit_cell, bs, tol)

    # Create the tiled graph
    result = StructureGraph(dimension=2, tolerance=tol)
    result.box_size = np.array([w * nx, h * ny, 0.0])
    result._metadata = {
        **copy.deepcopy(unit_cell.metadata),
        "tiling": {"grid": list(grid), "unit_box": bs[:2].tolist()},
    }
    edge_groups = {}

    # Track node ID mapping for each cell copy
    for iy in range(ny):
        for ix in range(nx):
            offset = np.array([ix * w, iy * h, 0.0])

            # Map from unit cell node IDs to tiled graph node IDs
            id_map = {}
            for nid in sorted(unit_cell.nodes.keys()):
                node = unit_cell.nodes[nid]
                new_pos = node.position + offset

                # Compute boundary flags for the tiled structure
                abs_pos = new_pos - origin
                bnd = (
                    abs(abs_pos[0]) < tol,                        # x_min of tiled
                    abs(abs_pos[0] - w * nx) < tol,               # x_max of tiled
                    abs(abs_pos[1]) < tol,                        # y_min of tiled
                    abs(abs_pos[1] - h * ny) < tol,               # y_max of tiled
                    False, False,
                )

                new_nid = _place_node(result, node, new_pos, boundary=bnd)
                id_map[nid] = new_nid

            _place_cell_edges(result, unit_cell, id_map, offset, edge_groups)

    return result


def tile_3d(
    unit_cell: StructureGraph,
    grid: Union[int, Tuple[int, int, int]] = (3, 3, 3),
    box_size: Optional[Sequence[float]] = None,
    tolerance: Optional[float] = None,
) -> StructureGraph:
    """Tile a 3D unit cell into an NxMxK grid.

    Parameters
    ----------
    unit_cell : StructureGraph
        The unit cell with ``box_size`` set.
    grid : int or (nx, ny, nz)
        Grid dimensions.
    box_size : (w, h, d), optional
        Override the unit cell's box_size.
    tolerance : float, optional
        Node merging tolerance.

    Returns
    -------
    StructureGraph

    Notes
    -----
    Uses the same shared-fiber matching and physical multiplicity rules as
    :func:`tile_2d`.
    """
    grid = normalize_grid(grid, 3)
    nx, ny, nz = grid

    if box_size is not None:
        bs = np.asarray(box_size, dtype=np.float64)
        if len(bs) == 2:
            bs = np.append(bs, 0.0)
    elif unit_cell.box_size is not None:
        bs = unit_cell.box_size
    else:
        bb_min, bb_max = unit_cell.bounding_box()
        bs = bb_max - bb_min

    tol = tolerance or unit_cell.tolerance
    w, h, d = bs[0], bs[1], bs[2]
    origin = _observed_cell_origin(unit_cell, bs, tol)

    result = StructureGraph(dimension=3, tolerance=tol)
    result.box_size = np.array([w * nx, h * ny, d * nz])
    result._metadata = {
        **copy.deepcopy(unit_cell.metadata),
        "tiling": {"grid": list(grid), "unit_box": bs.tolist()},
    }
    edge_groups = {}

    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                offset = np.array([ix * w, iy * h, iz * d])

                id_map = {}
                for nid in sorted(unit_cell.nodes.keys()):
                    node = unit_cell.nodes[nid]
                    new_pos = node.position + offset

                    rel = new_pos - origin
                    bnd = (
                        abs(rel[0]) < tol,
                        abs(rel[0] - w * nx) < tol,
                        abs(rel[1]) < tol,
                        abs(rel[1] - h * ny) < tol,
                        abs(rel[2]) < tol,
                        abs(rel[2] - d * nz) < tol,
                    )

                    new_nid = _place_node(result, node, new_pos, boundary=bnd)
                    id_map[nid] = new_nid

                _place_cell_edges(result, unit_cell, id_map, offset, edge_groups)

    return result


def tile_with_transforms(
    unit_cell: StructureGraph,
    grid: Union[int, Tuple[int, int]] = (3, 3),
    box_size: Optional[Sequence[float]] = None,
    cell_transforms: Optional[dict] = None,
    tolerance: Optional[float] = None,
) -> StructureGraph:
    """Tile with per-cell transforms (e.g., alternating rotations).

    Parameters
    ----------
    unit_cell : StructureGraph
    grid : int or tuple
    box_size : optional
    cell_transforms : dict, optional
        Maps (ix, iy) → callable(StructureGraph) → StructureGraph.
        Applied to the unit cell before placing it at that grid position.
    tolerance : float, optional

    Returns
    -------
    StructureGraph

    Notes
    -----
    Shared fibers follow the matching and multiplicity rules of :func:`tile_2d`.
    Boundary flags are recomputed from the transformed, translated positions
    against the nominal outer XY planes (0 and the grid count times the cell
    width or height), using strict distance < tolerance. They are not inherited
    from the unit cell or inferred from transformed geometry extrema. Welded
    nodes retain the first stored representative's flags. Both Z flags remain
    false, including for a 3D unit cell tiled on this two-dimensional grid.

    Examples
    --------
    >>> transforms = {
    ...     (1, 0): lambda g: rotate(g, 90),
    ...     (0, 1): lambda g: mirror_x(g),
    ... }
    >>> g = tile_with_transforms(unit, grid=(2,2), cell_transforms=transforms)
    """
    grid = normalize_grid(grid, 2)
    nx, ny = grid

    if box_size is not None:
        bs = np.asarray(box_size, dtype=np.float64)
        if len(bs) == 2:
            bs = np.append(bs, 0.0)
    elif unit_cell.box_size is not None:
        bs = unit_cell.box_size
    else:
        bb_min, bb_max = unit_cell.bounding_box()
        bs = bb_max - bb_min

    tol = tolerance or unit_cell.tolerance
    w, h = bs[0], bs[1]

    result = StructureGraph(dimension=unit_cell.dimension, tolerance=tol)
    result.box_size = np.array([w * nx, h * ny, 0.0])
    result._metadata = copy.deepcopy(unit_cell.metadata)
    edge_groups = {}

    cell_transforms = cell_transforms or {}

    for iy in range(ny):
        for ix in range(nx):
            offset = np.array([ix * w, iy * h, 0.0])

            # Apply per-cell transform if specified
            cell = unit_cell
            if (ix, iy) in cell_transforms:
                cell = cell_transforms[(ix, iy)](cell)

            id_map = {}
            for nid in sorted(cell.nodes.keys()):
                node = cell.nodes[nid]
                new_pos = node.position + offset
                bnd = (
                    abs(new_pos[0]) < tol,
                    abs(new_pos[0] - w * nx) < tol,
                    abs(new_pos[1]) < tol,
                    abs(new_pos[1] - h * ny) < tol,
                    False, False,
                )
                new_nid = _place_node(result, node, new_pos, boundary=bnd)
                id_map[nid] = new_nid

            _place_cell_edges(result, cell, id_map, offset, edge_groups)

    return result


# ---------------------------------------------------------------------------
# Helper: fit unit cell to target box
# ---------------------------------------------------------------------------

def fit_unit_to_box(
    graph: StructureGraph,
    target_box: Sequence[float],
    padding: float = 0.0,
) -> StructureGraph:
    """Scale and center a unit cell to fit within a target box.

    Maintains aspect ratio and includes stored curve points in the bounds.
    Useful for normalizing arbitrary point inputs to a standard cell size.

    Parameters
    ----------
    graph : StructureGraph
    target_box : (w, h[, d])
    padding : float
        Inset from box edges.

    Returns
    -------
    StructureGraph
    """
    from fibernet.core.transforms import scale as g_scale, translate as g_translate

    _reject_masked_coordinates(target_box, "target_box")
    _reject_masked_coordinates(padding, "padding")
    tb = np.asarray(target_box, dtype=np.float64)
    ndim = graph.dimension
    if tb.ndim != 1 or len(tb) not in ((2, 3) if ndim == 2 else (3,)):
        raise ValueError("target_box must specify the active graph dimensions")
    if len(tb) == 2:
        tb = np.append(tb, 0.0)
    if not np.isfinite(tb).all() or np.any(tb[:ndim] <= 0) or np.any(tb[ndim:] < 0):
        raise ValueError("target_box must have finite positive active widths")
    if (np.ndim(padding) != 0 or isinstance(padding, (bool, np.bool_))
            or not np.isfinite(padding) or padding < 0):
        raise ValueError("padding must be a finite nonnegative scalar")
    usable = tb[:ndim] - 2 * padding
    if np.any(usable <= 0):
        raise ValueError("padding leaves no positive usable box width")

    bb_min, bb_max = _geometry_bounds(graph)
    span = bb_max - bb_min
    active = span[:ndim] > 0
    if not np.isfinite(span).all() or not np.any(active):
        raise ValueError("geometry must have a finite nonzero active span")
    # A zero-width axis contributes no scaling constraint. In particular,
    # never substitute an arbitrary unit-bearing length for a degenerate axis.
    # Divide only nonzero spans, rejecting unrepresentable scales.
    f = float(np.min(usable[active] / span[:ndim][active]))
    if not np.isfinite(f) or f <= 0:
        raise ValueError("box scaling is not representable")

    # Center
    scaled = g_scale(graph, f)
    bb_min2, bb_max2 = _geometry_bounds(scaled)
    span2 = bb_max2 - bb_min2
    offset = (tb - span2) / 2 - bb_min2
    offset[2] = 0 if graph.dimension == 2 else offset[2]

    result = g_translate(scaled, offset)
    result.box_size = tb
    return result


@dataclass(frozen=True)
class PeriodicSupercell:
    """Replicated graph and its explicit lattice, lifts, and stable-ID maps.

    The graph is a detached mutable StructureGraph; the cell and maps are
    read-only snapshots. The copy-map keys are (integer cell triple, source ID).
    """
    graph: StructureGraph
    cell: np.ndarray
    image_shift: Mapping[int, Tuple[int, int, int]]
    node_id_by_copy: Mapping[Tuple[Tuple[int, int, int], int], int]
    edge_id_by_copy: Mapping[Tuple[Tuple[int, int, int], int], int]


def _reject_periodic_temporal_geometry(value):
    """Refuse date/time arrays before object conversion erases their dtype."""
    if isinstance(value, (np.datetime64, np.timedelta64)):
        raise ValueError("periodic geometry cannot use date or duration values")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "mM":
            raise ValueError("periodic geometry cannot use date or duration values")
        if value.dtype.kind == "O":
            for item in value.flat:
                _reject_periodic_temporal_geometry(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_periodic_temporal_geometry(item)


def tile_periodic_3d(graph, cell, image_shift, repeats) -> PeriodicSupercell:
    """Replicate a straight-edge 3D periodic graph without geometric welding.

    Supply three positive orthogonal lengths or a right-handed 3×3 lattice
    with column vectors in the graph's units.
    Integer image shifts lift stored edge ends, and omitted shifts mean zero.
    For an edge in copy c, divmod(c + shift, repeats) supplies the output end's
    image shift and its wrapped copy exactly. Parallel/reversed edges and
    coincident but distinct nodes remain distinct. Counts must be positive.
    Copy zero preserves IDs; other IDs use the source allocator and deterministic
    sorted order. Source properties and metadata are copied as opaque data, not
    recomputed or ID-remapped. In particular boundary flags retain their source
    meaning; box_size is cleared because the explicit lattice is authoritative.
    Curved internal points are not supported. Bounded to 250,000 total graph
    entries, signed-int64 IDs/allocators and int32-magnitude image shifts.
    """
    if not isinstance(graph, StructureGraph) or graph.dimension != 3 or not graph.num_nodes:
        raise ValueError("expected a nonempty 3D StructureGraph")
    if np.ma.isMaskedArray(repeats) or isinstance(repeats, np.timedelta64):
        raise ValueError("unmasked positive repeat counts required")
    try:
        dims = normalize_grid(repeats, 3)
    except (OverflowError, TypeError) as exc:
        raise ValueError("positive repeat counts required") from exc
    count = math.prod(dims)
    if min(dims) < 1 or count * (graph.num_nodes + graph.num_edges) > 250_000:
        raise ValueError("positive repeats within the 250,000-entry limit required")
    if np.ma.isMaskedArray(cell) or (
        isinstance(cell, (list, tuple)) and any(np.ma.isMaskedArray(row) for row in cell)
    ):
        raise ValueError("unmasked real 3×3 lattice or positive orthogonal lengths required")
    _reject_masked_coordinates(cell, "periodic lattice")
    _reject_periodic_temporal_geometry(cell)
    try:
        raw = np.asarray(cell, dtype=object)
        if raw.shape not in ((3,), (3, 3)) or any(
            not isinstance(v, Real) or isinstance(v, (bool, np.bool_, np.timedelta64)) for v in raw.flat
        ):
            raise ValueError
        lattice = np.asarray(raw, dtype=float)
        if any(int(v)!=int(w) if isinstance(v,Integral) else v!=w
               for v,w in zip(raw.flat,lattice.flat)):
            raise ValueError("lattice entries must be exactly representable")
        if lattice.shape == (3,):
            if np.any(lattice <= 0.):
                raise ValueError
            lattice = np.diag(lattice)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("unmasked real 3×3 lattice or positive orthogonal lengths required") from exc
    maximum = np.max(abs(lattice))
    if not np.isfinite(lattice).all() or maximum <= 0.:
        raise ValueError("finite nonzero lattice required")
    normal = lattice / maximum
    if np.linalg.det(normal) <= 0. or np.linalg.cond(normal) > 1e4:
        raise ValueError("unresolved or left-handed lattice")
    if not isinstance(image_shift, Mapping):
        raise ValueError("image_shift must map known stable edge IDs to integer triples")
    shifts = {}
    shift_limit = 2**31 - 1
    for i, (key, value) in enumerate(image_shift.items()):
        if (i >= graph.num_edges or not isinstance(key, Integral)
                or isinstance(key, (bool, np.bool_, np.timedelta64)) or key not in graph.edges or key in shifts):
            raise ValueError("unknown, duplicate or invalid image-shift edge ID")
        if (np.ma.isMaskedArray(value) or not isinstance(value, (list, tuple, np.ndarray))
                or (isinstance(value, np.ndarray) and value.ndim != 1) or len(value) != 3
                or any(not isinstance(v, Integral) or isinstance(v, (bool, np.bool_, np.timedelta64))
                       or abs(int(v)) > shift_limit for v in value)):
            raise ValueError("image shifts must be bounded integer triples")
        shifts[int(key)] = tuple(map(int, value))
    # StructureGraph exposes mutable records. Never let to_dict()/float64
    # normalize corrupt IDs or coordinates into a different physical graph.
    def stable(value):
        return (isinstance(value,Integral) and not isinstance(value,(bool,np.bool_,np.timedelta64))
                and 0<=int(value)<2**63)
    ref_nodes={}
    for key,node in graph.nodes.items():
        if not stable(key) or not stable(node.node_id) or int(key)!=int(node.node_id):
            raise ValueError("inconsistent periodic source node ID")
        _reject_masked_coordinates(node.position,"periodic source node position")
        _reject_periodic_temporal_geometry(node.position)
        raw=np.asarray(node.position,dtype=object)
        if raw.shape!=(3,) or any(not isinstance(v,Real) or isinstance(v,(bool,np.bool_,np.timedelta64)) for v in raw):
            raise ValueError("periodic source nodes require three real coordinates")
        try:
            xyz0=np.asarray(raw,dtype=float)
            if not np.isfinite(xyz0).all() or any(int(v)!=int(w) if isinstance(v,Integral) else v!=w for v,w in zip(raw,xyz0)):
                raise ValueError("periodic source coordinates must be exactly representable")
        except (TypeError,OverflowError,ValueError) as exc:
            raise ValueError("periodic source coordinates must be finite and exactly representable") from exc
        ref_nodes[int(key)]=xyz0
    for key,edge in graph.edges.items():
        if not stable(key) or not stable(edge.edge_id) or int(key)!=int(edge.edge_id):
            raise ValueError("inconsistent periodic source edge ID")
        if any(not stable(v) or int(v) not in ref_nodes for v in (edge.node_i,edge.node_j)):
            raise ValueError("periodic source edge endpoint ID is invalid")
    source = graph.to_dict()
    ns, es = source["nodes"], source["edges"]
    if any(e["internal_points"] for e in es):
        raise ValueError("periodic tiling requires straight edges")
    nn, ne = source["next_node_id"], source["next_edge_id"]
    if (not stable(nn) or not stable(ne)
            or int(nn) < max(ref_nodes,default=-1)+1
            or int(ne) < int(max(graph.edges,default=-1))+1):
        raise ValueError("periodic source stable ID allocator is invalid")
    nn,ne=int(nn),int(ne)  # Python exact integer arithmetic, no NumPy overflow.
    if max(nn + (count-1)*len(ns), ne + (count-1)*len(es)) >= 2**63:
        raise ValueError("supercell stable ID allocator exceeds signed-int64 range")
    copies = tuple(product(*(range(n) for n in dims)))
    cell_map = {c: i for i, c in enumerate(copies)}
    nd = {(c, v["id"]): v["id"] if ci == 0 else nn+(ci-1)*len(ns)+i
          for c, ci in cell_map.items() for i, v in enumerate(ns)}
    ed = {(c, v["id"]): v["id"] if ci == 0 else ne+(ci-1)*len(es)+i
          for c, ci in cell_map.items() for i, v in enumerate(es)}
    zero = (0, 0, 0)
    try:
        with np.errstate(over="raise", invalid="raise"):
            expanded = lattice * np.asarray(dims, dtype=float)
            # Form each offset from exact binary64 lattice entries and integer
            # copy coordinates. A cancellation inside a skew lattice must not
            # erase a nonzero intended translation before we validate positions.
            exact_lattice=tuple(tuple(Fraction(float(x)) for x in row) for row in lattice)
            # Lifted chord equality is mathematical on the stored binary64
            # geometry. Exact rational checks prevent cancellation in a
            # skew lattice from hiding a changed physical edge.
            exact_ref={k:tuple(Fraction(float(x)) for x in v) for k,v in ref_nodes.items()}
            def exact_vector(pos,a,b,lift,shift):
                return tuple(pos[b][i]-pos[a][i]+sum((v*k for v,k in zip(lift[i],shift)),Fraction())
                             for i in range(3))
            ref_vectors = {v["id"]: exact_vector(exact_ref,v["node_i"],v["node_j"],exact_lattice,shifts.get(v["id"],zero))
                           for v in es}
            tol=Fraction(1,100_000_000)
            # Both the source and the result must be resolved by standard
            # binary64 lifted-vector consumers such as homogenization.
            for v in es:
                expected=np.array([float(x) for x in ref_vectors[v["id"]]])
                actual=ref_nodes[v["node_j"]]-ref_nodes[v["node_i"]]+lattice@shifts.get(v["id"],zero)
                scale=np.max(abs(expected))
                if (not np.isfinite(expected).all() or not np.isfinite(actual).all() or scale==0
                        or np.max(abs(actual-expected))>1e-8*scale):
                    raise ValueError("source lifted edge geometry is numerically unresolved")
            offset={}
            for c in copies:
                exact=[sum((v*k for v,k in zip(row,c)),Fraction()) for row in exact_lattice]
                value=np.asarray([float(v) for v in exact])
                if any(v and w==0. for v,w in zip(exact,value)):
                    raise ValueError("periodic copy offset lost during representation")
                offset[c]=value
            xyz={}
            for (c,old),new in nd.items():
                ref=ref_nodes[old];intended=offset[c];position=ref+intended
                actual=position-ref
                # Validate even isolated nodes; lifted chord checks alone
                # cannot see a common translation erased on both endpoints.
                if (np.any((intended!=0)&(actual==0)) or
                    np.any(np.abs(actual-intended)>1e-8*np.abs(intended))):
                    raise ValueError("periodic copy translation is unresolved")
                xyz[new]=position
            nodes = [dict(v, id=nd[c, v["id"]], position=xyz[nd[c, v["id"]]].tolist())
                     for c in copies for v in ns]
            edges = []
            out_shifts = {}
            exact_xyz={k:tuple(Fraction(float(x)) for x in v) for k,v in xyz.items()}
            exact_expanded=tuple(tuple(Fraction(float(x)) for x in row) for row in expanded)
            for c in copies:
                for v in es:
                    old = v["id"]
                    shift = shifts.get(old, zero)
                    q, dst = zip(*(divmod(c[i]+shift[i], dims[i]) for i in range(3)))
                    a, b = nd[c, v["node_i"]], nd[dst, v["node_j"]]
                    k = ed[c, old]
                    out_shifts[k] = q
                    actual = xyz[b]-xyz[a]+expanded@q
                    expected_exact=ref_vectors[old]
                    actual_exact=exact_vector(exact_xyz,a,b,exact_expanded,q)
                    scale=max(map(abs,expected_exact))
                    if scale==0 or max(abs(u-v) for u,v in zip(actual_exact,expected_exact))>tol*scale:
                        raise ValueError("lifted edge geometry is zero or unresolved in the supercell")
                    expected=np.array([float(v) for v in expected_exact])
                    # Also reject representations that the normal numerical
                    # lifted-vector path cannot resolve to the same chord.
                    if (not np.isfinite(expected).all() or not np.isfinite(actual).all() or np.max(abs(expected))==0
                            or np.max(abs(actual-expected))>1e-8*np.max(abs(expected))):
                        raise ValueError("lifted edge geometry is numerically unresolved in the supercell")
                    edges.append(dict(v, id=k, node_i=a, node_j=b))
    except (FloatingPointError,OverflowError) as exc:
        raise ValueError("supercell coordinates are not representable") from exc
    detached = StructureGraph.from_dict(dict(source, nodes=nodes, edges=edges, box_size=None,
                                             next_node_id=nn+(count-1)*len(ns),
                                             next_edge_id=ne+(count-1)*len(es)))
    locked_cell = np.frombuffer(expanded.tobytes(), dtype=float).reshape(3, 3)
    return PeriodicSupercell(detached, locked_cell, MappingProxyType(out_shifts),
                             MappingProxyType(nd), MappingProxyType(ed))
