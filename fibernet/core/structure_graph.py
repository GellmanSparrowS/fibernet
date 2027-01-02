"""
StructureGraph — The unified graph representation for FiberNet.

Design Principles
-----------------
1. **NumPy-native**: Node positions stored as float64 arrays for fast computation.
2. **Functional API**: Transformations return new graphs (immutable by default).
3. **Dimension-agnostic**: Same API for 2D (z=0) and 3D structures.
4. **Edge discretization**: Each edge carries N internal points for deformation.
5. **Boundary-aware**: Nodes carry boundary flags for periodic tiling/welding.
6. **Metadata-rich**: Every node and edge carries extensible metadata dicts.
7. **Conversion-ready**: Seamless interop with networkx, numpy, taichi, FiberNetwork.

The StructureGraph is the *authoritative* topological and geometric model.
All generators produce StructureGraph; all simulators consume StructureGraph;
all visualizers render StructureGraph.

Topology Model
--------------
- Nodes = junction points in space (with position, boundary flags, metadata)
- Edges = beam/strut segments between nodes (with radius, material, internal points)
- A node shared by ≥2 edges becomes a crosslink/junction automatically

Edge Discretization
-------------------
Each edge stores its endpoints (node_i, node_j positions) plus optional
internal_points — an (M, 3) array of intermediate positions along the edge.
This enables:
  - Curved beam elements in FEM
  - Deformation visualization (displaced internal points)
  - Accurate arc-length computation
  - High-fidelity rendering of complex structures

Examples
--------
>>> from fibernet.core.structure_graph import StructureGraph
>>> g = StructureGraph(dimension=2)
>>> n0 = g.add_node([0, 0])
>>> n1 = g.add_node([10, 0])
>>> n2 = g.add_node([5, 8.66])
>>> g.add_edge(n0, n1, radius=0.5, n_internal=4)
>>> g.add_edge(n1, n2, radius=0.5, n_internal=4)
>>> g.add_edge(n2, n0, radius=0.5, n_internal=4)
>>> print(g)
StructureGraph(dim=2, nodes=3, edges=3)
"""

from __future__ import annotations

import copy
import hashlib
import json
from fibernet._json import unique_object_pairs as _unique_json_object_pairs
from numbers import Real
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from fibernet.core.material import Material



def _reject_masked_coordinates(value, name):
    """Reject missing coordinates before NumPy can discard their masks."""
    if np.ma.isMaskedArray(value) and np.ma.is_masked(value):
        raise ValueError(f"{name} must not contain masked values")
    if isinstance(value, (list, tuple)):
        for item in value:
            _reject_masked_coordinates(item, name)
    elif isinstance(value, np.ndarray) and value.dtype.kind == 'O':
        for item in value.flat:
            _reject_masked_coordinates(item, name)


def _graph_identifier(value, name):
    """Normalize a signed integer stable ID before graph lookup or mutation."""
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))):
        raise ValueError(f"{name} must be an integer node ID" if name in ("node_i", "node_j")
                         else f"{name} must be an integer")
    return int(value)


def _serialized_internal_points(value, edge_id, *, allow_unmasked=False):
    """Detach finite real curve coordinates using ordinary NumPy promotion."""
    if value is None:
        return None
    label = f'serialized internal_points for edge {edge_id}'

    def inspect(item):
        if np.ma.isMaskedArray(item) and (not allow_unmasked or np.ma.is_masked(item)):
            raise ValueError(f'{label} must not be masked')
        if isinstance(item, np.ndarray):
            if item.dtype.kind not in 'iuf':
                raise ValueError(f'{label} must contain finite real numeric coordinates')
        elif isinstance(item, (list, tuple)):
            for scalar in item:
                inspect(scalar)
        elif (isinstance(item, (bool, np.bool_))
              or not isinstance(item, (int, float, np.integer, np.floating))):
            raise ValueError(f'{label} must contain finite real numeric coordinates')

    inspect(value)
    try:
        points = np.array(value, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{label} must have shape (M, 3) with finite real coordinates') from exc
    # JSON [] loses the coordinate axis of a valid empty curve.
    if points.shape == (0,):
        return np.empty((0, 3))
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f'{label} must have shape (M, 3)')
    if points.dtype.kind not in 'iuf' or not np.isfinite(points).all():
        raise ValueError(f'{label} must contain finite real numeric coordinates')
    return points


def _material_record(data: Any) -> dict:
    """Validate and detach the JSON-only material record in graph schema 3.1.

    This is serialization validation, not a constitutive-model validity check.
    Legacy graphs without a material record are handled by the graph reader.
    """
    if not isinstance(data, dict):
        raise ValueError("edge material must be an object")
    allowed = set(Material.__dataclass_fields__)
    if any(not isinstance(key, str) or key not in allowed for key in data):
        raise ValueError("edge material contains unknown fields")

    def number(value, label):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{label} must be a finite real number")
        try:
            value = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{label} must be a finite real number") from exc
        if not np.isfinite(value):
            raise ValueError(f"{label} must be a finite real number")
        return value

    def json_value(value, depth=0):
        if depth > 100:
            raise ValueError('material extra is cyclic or exceeds 100 nesting levels')
        if value is None or isinstance(value, (str, bool)):
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, Real):
            return number(value, 'material extra value')
        if isinstance(value, list):
            return [json_value(item, depth + 1) for item in value]
        if isinstance(value, dict) and all(isinstance(key, str) for key in value):
            return {key: json_value(item, depth + 1) for key, item in value.items()}
        raise ValueError("material extra must contain only JSON data with string keys")

    result = {}
    required_numbers = {'density', 'youngs_modulus', 'poissons_ratio'}
    for key, value in data.items():
        if key == 'name':
            if not isinstance(value, str):
                raise ValueError('material name must be a string')
            result[key] = value
        elif key == 'extra':
            if not isinstance(value, dict):
                raise ValueError('material extra must be an object')
            result[key] = json_value(value)
        elif key == 'stiffness_tensor':
            if value is None:
                result[key] = None
            else:
                try:
                    tensor = np.asarray(value)
                    valid = (tensor.shape == (6, 6) and tensor.dtype.kind in 'iuf'
                             and np.isfinite(tensor).all())
                except (TypeError, ValueError):
                    valid = False
                if not valid:
                    raise ValueError('material stiffness_tensor must be a finite 6x6 array')
                result[key] = tensor.astype(float).tolist()
        elif value is None and key not in required_numbers:
            result[key] = None
        else:
            result[key] = number(value, f'material {key}')
    return result


# ---------------------------------------------------------------------------
# Node / Edge data containers
# ---------------------------------------------------------------------------

@dataclass(frozen=False)
class SNode:
    """A node (junction point) in the structure graph.

    Parameters
    ----------
    position : np.ndarray
        3D position (for 2D structures, z=0).
    node_id : int
        Unique integer identifier within the graph.
    boundary : tuple of bool
        (on_x_min, on_x_max, on_y_min, on_y_max, on_z_min, on_z_max).
        True if node lies on that cell boundary face. Used for periodic welding.
    metadata : dict
        Extensible metadata (e.g., generation source, symmetry group).
    """

    position: np.ndarray
    node_id: int = -1
    boundary: Tuple[bool, ...] = (False,) * 6
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return 2 if abs(self.position[2]) < 1e-12 else 3


@dataclass(frozen=False)
class SEdge:
    """An edge (beam/strut segment) in the structure graph.

    Parameters
    ----------
    node_i, node_j : int
        Endpoint node IDs.
    edge_id : int
        Unique integer identifier within the graph.
    radius : float
        Cross-section radius (or characteristic dimension).
    material : Material
        Beam material properties.
    internal_points : np.ndarray or None
        (M, 3) array of intermediate positions along the edge.
        Used for curved beams, deformation visualization, and high-fidelity rendering.
    segments : int
        Number of FEM discretization segments (for simulation meshing).
    metadata : dict
        Extensible metadata.
    """

    node_i: int
    node_j: int
    edge_id: int = -1
    radius: float = 0.1
    material: Material = field(default_factory=Material)
    internal_points: Optional[np.ndarray] = None
    segments: int = 4
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Main StructureGraph class
# ---------------------------------------------------------------------------

class StructureGraph:
    """The unified graph for fiber networks, lattices, and metamaterials.

    Parameters
    ----------
    dimension : int
        Spatial dimension (2 or 3).
    tolerance : float
        Finite node-merging tolerance. Nodes closer than this are merged.
    box_size : array-like or None
        Unit cell dimensions [Lx, Ly, Lz]; copied on assignment and retrieval.
    """

    def __init__(
        self,
        dimension: int = 2,
        tolerance: float = 1e-6,
        box_size: Optional[Sequence[float]] = None,
    ):
        if dimension not in (2, 3):
            raise ValueError("dimension must be 2 or 3")
        # Inspect scalar arrays without coercing or replacing the stored value.
        scalar_tolerance = (
            tolerance[()]
            if isinstance(tolerance, np.ndarray) and tolerance.ndim == 0
            else tolerance
        )
        if isinstance(scalar_tolerance, (float, np.floating)) and not np.isfinite(scalar_tolerance):
            raise ValueError("tolerance must be finite")
        self._dimension = dimension
        self._tolerance = tolerance

        if box_size is not None:
            bs = np.array(box_size, dtype=np.float64, copy=True)
            if len(bs) == 2:
                bs = np.append(bs, 0.0)
            self._box_size = bs
        else:
            self._box_size = None

        self._nodes: Dict[int, SNode] = {}
        self._edges: Dict[int, SEdge] = {}
        self._next_node_id = 0
        self._next_edge_id = 0
        self._metadata: Dict[str, Any] = {}

        # Spatial hash for fast node merging
        self._spatial_hash: Dict[Tuple[int, int, int], List[int]] = {}
        # Edge set for deduplication: frozenset({node_i, node_j}) → edge_id
        self._edge_set: Dict[frozenset, int] = {}
        # Only repeated endpoint pairs need an ordered membership index.
        self._parallel_edges: Dict[frozenset, OrderedDict] = {}

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_parallel_edges" not in state:
            self._edge_set = {}
            self._parallel_edges = {}
            for eid, edge in self._edges.items():
                self._index_edge(frozenset((edge.node_i, edge.node_j)), eid)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def tolerance(self) -> float:
        return self._tolerance

    @property
    def box_size(self) -> Optional[np.ndarray]:
        return self._box_size.copy() if self._box_size is not None else None

    @box_size.setter
    def box_size(self, value):
        if value is not None:
            bs = np.array(value, dtype=np.float64, copy=True)
            if len(bs) == 2:
                bs = np.append(bs, 0.0)
            self._box_size = bs
        else:
            self._box_size = None

    @property
    def metadata(self) -> Dict[str, Any]:
        return self._metadata

    @property
    def num_nodes(self) -> int:
        return len(self._nodes)

    @property
    def num_edges(self) -> int:
        return len(self._edges)

    @property
    def nodes(self) -> Dict[int, SNode]:
        return self._nodes

    @property
    def edges(self) -> Dict[int, SEdge]:
        return self._edges

    # ------------------------------------------------------------------
    # Node operations
    # ------------------------------------------------------------------

    def _pos_key(self, pos: np.ndarray) -> Tuple[int, int, int]:
        """Hash a position to a spatial grid cell for fast lookup."""
        scale = 1.0 / max(self._tolerance, 1e-12)
        return (
            int(round(pos[0] * scale)),
            int(round(pos[1] * scale)),
            int(round(pos[2] * scale)),
        )

    def _nearby_keys(self, key: Tuple[int, int, int]) -> List[Tuple[int, int, int]]:
        """Return neighboring grid cell keys."""
        kx, ky, kz = key
        offsets = [
            (0, 0, 0), (1, 0, 0), (-1, 0, 0),
            (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
        ]
        # Nearby points can lie across an edge or corner of a hash cell.
        # Keep the existing center/axis search order when several nodes match.
        offsets.extend(
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if (dx != 0) + (dy != 0) + (dz != 0) >= 2
        )
        return [(kx + dx, ky + dy, kz + dz) for dx, dy, dz in offsets]

    def _checked_position_key(self, position):
        """Check the destination lookup key before changing graph state."""
        if not np.isfinite(position).all():
            raise ValueError("position must be finite")
        try:
            with np.errstate(over='raise', invalid='raise'):
                return self._pos_key(position)
        except (ValueError, OverflowError, FloatingPointError, IndexError) as exc:
            raise ValueError("position exceeds the spatial hash coordinate range or has missing coordinates") from exc

    def _prepare_node_position(self, position):
        """Normalize coordinates and validate their merge-lookup key."""
        _reject_masked_coordinates(position, "position")
        pos = np.asarray(position, dtype=np.float64).ravel()
        if len(pos) == 2:
            pos = np.append(pos, 0.0)
        if len(pos) != 3:
            raise ValueError(f"position must be 2D or 3D, got shape {pos.shape}")
        return pos, self._checked_position_key(pos)

    def add_node(
        self,
        position: Sequence[float],
        *,
        boundary: Optional[Tuple[bool, ...]] = None,
        merge: bool = True,
        **metadata: Any,
    ) -> int:
        """Add a node at the given position.

        If ``merge=True`` (default), returns the ID of an existing node
        within tolerance instead of creating a duplicate.

        Returns
        -------
        int
            Node ID.
        """
        pos, key = self._prepare_node_position(position)
        if merge:
            for nk in self._nearby_keys(key):
                for nid in self._spatial_hash.get(nk, []):
                    if np.linalg.norm(self._nodes[nid].position - pos) < self._tolerance:
                        return nid

        return self._append_prepared_node(pos, key, boundary, metadata)

    def _append_prepared_node(self, pos, key, boundary, metadata):
        """Insert an already normalized position and its checked hash key."""
        nid = self._next_node_id
        bnd = boundary if boundary is not None else (False,) * 6
        node = SNode(position=pos.copy(), node_id=nid, boundary=bnd, metadata=dict(metadata))
        self._nodes[nid] = node
        self._next_node_id += 1
        self._spatial_hash.setdefault(key, []).append(nid)
        return nid

    def remove_node(self, node_id: int):
        """Remove a node and all its incident edges; unknown valid IDs are ignored."""
        node_id = _graph_identifier(node_id, "node ID")
        if node_id not in self._nodes:
            return
        # Remove incident edges
        edges_to_remove = [
            eid for eid, e in self._edges.items()
            if e.node_i == node_id or e.node_j == node_id
        ]
        for eid in edges_to_remove:
            self.remove_edge(eid)
        # Remove from spatial hash
        pos = self._nodes[node_id].position
        key = self._pos_key(pos)
        if key in self._spatial_hash and node_id in self._spatial_hash[key]:
            self._spatial_hash[key].remove(node_id)
        del self._nodes[node_id]

    # ------------------------------------------------------------------
    # Node position manipulation (for RL / parametric design)
    # ------------------------------------------------------------------

    def displace_node(self, node_id: int, displacement: Sequence[float]):
        """Move a node by a displacement vector (dx, dy[, dz]).

        Parameters
        ----------
        node_id : int
            Node to move.
        displacement : array-like
            Displacement vector (d,), (dx, dy) or (dx, dy, dz). A single
            component broadcasts to all three stored coordinates. Nested
            array-like inputs are flattened; scalar inputs are rejected.

        Raises
        ------
        KeyError
            If node_id not found.

        Examples
        --------
        >>> g.displace_node(5, [0.1, 0.2])  # move node 5 by (0.1, 0.2)
        """
        node_id = _graph_identifier(node_id, "node ID")
        if node_id not in self._nodes:
            raise KeyError(f"Node {node_id} not found")
        _reject_masked_coordinates(displacement, "displacement")
        disp = np.asarray(displacement, dtype=float)
        if disp.ndim == 0:
            raise ValueError("displacement must be an array-like with 1, 2 or 3 components")
        disp = disp.ravel()
        if len(disp) == 2:
            disp = np.append(disp, 0.0)
        if len(disp) not in (1, 3):
            raise ValueError(f"displacement must have 1, 2 or 3 components, got {disp.size}")
        try:
            with np.errstate(over='raise', invalid='raise'):
                position = self._nodes[node_id].position + disp
        except FloatingPointError as exc:
            raise ValueError("displacement must produce a finite position") from exc
        self.set_node_position(node_id, position)

    def set_node_position(self, node_id: int, position: Sequence[float]):
        """Set the absolute position of a node.

        Parameters
        ----------
        node_id : int
            Node to reposition.
        position : array-like
            New position (x, y) or (x, y, z).
        """
        node_id = _graph_identifier(node_id, "node ID")
        self.set_node_positions({node_id: position})

    def set_node_positions(self, positions: Dict[int, Sequence[float]]):
        """Batch-set positions, validating every update before changing any.

        Rejected edits leave positions, merge lookup and stable IDs unchanged.
        Coordinates are flattened and normalized as in ``add_node``.

        Parameters
        ----------
        positions : dict
            Mapping {node_id: (x, y[, z])}.

        Examples
        --------
        >>> g.set_node_positions({1: [0.5, 0.0], 3: [1.0, 2.0]})
        """
        updates = []
        for nid, value in positions.items():
            nid = _graph_identifier(nid, "node ID")
            if nid not in self._nodes:
                raise KeyError(f"Node {nid} not found")
            _reject_masked_coordinates(value, "position")
            pos = np.asarray(value, dtype=np.float64).ravel()
            if len(pos) == 2:
                pos = np.append(pos, 0.0)
            if len(pos) != 3:
                raise ValueError(f"position must be 2D or 3D, got shape {pos.shape}")
            pos = pos.copy()
            new_key = self._checked_position_key(pos)
            old_key = self._pos_key(self._nodes[nid].position)
            updates.append((nid, pos, old_key, new_key))
        for nid, pos, old_key, new_key in updates:
            if old_key in self._spatial_hash and nid in self._spatial_hash[old_key]:
                self._spatial_hash[old_key].remove(nid)
            self._nodes[nid].position = pos
            self._spatial_hash.setdefault(new_key, []).append(nid)

    def get_internal_nodes(self) -> List[int]:
        """Return node IDs of non-boundary (internal) nodes.

        Useful for RL: these are the nodes whose positions can be
        parameterized as continuous actions.
        """
        result = []
        for nid, node in self._nodes.items():
            if not any(node.boundary):
                result.append(nid)
        return sorted(result)

    def get_boundary_nodes(self) -> List[int]:
        """Return node IDs of boundary nodes."""
        result = []
        for nid, node in self._nodes.items():
            if any(node.boundary):
                result.append(nid)
        return sorted(result)

    # ------------------------------------------------------------------
    # Edge operations
    # ------------------------------------------------------------------

    def add_edge(
        self,
        node_i: int,
        node_j: int,
        *,
        radius: float = 0.1,
        material: Optional[Material] = None,
        n_internal: int = 0,
        internal_points: Optional[np.ndarray] = None,
        segments: int = 4,
        allow_parallel: bool = False,
        **metadata: Any,
    ) -> int:
        """Add an edge between two existing nodes.

        Parameters
        ----------
        node_i, node_j : int
            Existing signed integer endpoint node IDs. NumPy integer scalars
            are stored as Python integers; booleans and floats are rejected.
        radius : float
            Cross-section radius.
        material : Material, optional
            Beam material. Defaults to generic Material().
        n_internal : int
            Number of equally-spaced internal points to generate along the edge.
            These are stored in ``internal_points``.
        internal_points : np.ndarray, optional
            Explicit (M, 3) internal point array. Overrides ``n_internal``.
        segments : int
            Number of FEM beam segments.
        allow_parallel : bool
            Keep a distinct fiber when another edge has the same endpoints.
            The default preserves the existing simple-graph behavior.

        Returns
        -------
        int
            Edge ID, or -1 if node_i == node_j.
        """
        node_i = _graph_identifier(node_i, "node_i")
        node_j = _graph_identifier(node_j, "node_j")
        if node_i == node_j:
            return -1
        if node_i not in self._nodes or node_j not in self._nodes:
            raise ValueError(f"Node {node_i} or {node_j} not in graph")

        # Deduplicate: if edge between these nodes already exists, return existing
        edge_key = frozenset({node_i, node_j})
        if edge_key in self._edge_set and not allow_parallel:
            return self._edge_set[edge_key]

        if isinstance(radius, (float, np.floating)) and not np.isfinite(radius):
            raise ValueError("radius must be finite")

        if internal_points is None and n_internal > 0:
            pi = self._nodes[node_i].position
            pj = self._nodes[node_j].position
            t = np.linspace(0, 1, n_internal + 2)[1:-1]
            internal_points = pi[None, :] * (1 - t[:, None]) + pj[None, :] * t[:, None]

        eid = self._next_edge_id
        edge = SEdge(
            node_i=node_i,
            node_j=node_j,
            edge_id=eid,
            radius=radius,
            material=material or Material(),
            internal_points=internal_points,
            segments=segments,
            metadata=dict(metadata),
        )
        self._edges[eid] = edge
        self._index_edge(edge_key, eid)
        self._next_edge_id += 1
        return eid

    def _index_edge(self, key, eid):
        if key not in self._edge_set:
            self._edge_set[key] = eid
        else:
            members = self._parallel_edges.get(key)
            if members is None:
                members = OrderedDict(((self._edge_set[key], None),))
                self._parallel_edges[key] = members
            members[eid] = None

    def remove_edge(self, edge_id: int):
        """Remove an edge by ID; unknown valid IDs are ignored."""
        edge_id = _graph_identifier(edge_id, "edge ID")
        edge = self._edges.pop(edge_id, None)
        if edge is not None:
            key = frozenset((edge.node_i, edge.node_j))
            members = self._parallel_edges.get(key)
            if members is None:
                self._edge_set.pop(key, None)
            else:
                members.pop(edge_id)
                if self._edge_set[key] == edge_id:
                    self._edge_set[key] = next(iter(members))
                if len(members) == 1:
                    del self._parallel_edges[key]

    # ------------------------------------------------------------------
    # Bulk operations
    # ------------------------------------------------------------------

    def add_polyline(
        self,
        points: Sequence[Sequence[float]],
        *,
        closed: bool = False,
        radius: float = 0.1,
        material: Optional[Material] = None,
        n_internal: int = 0,
        segments: int = 4,
        **metadata: Any,
    ) -> List[int]:
        """Add a chain of edges through a sequence of points.

        All point coordinates are checked before any nodes are inserted.
        If construction raises, nodes and edges added by this call are removed
        and their ID counters are restored.

        Parameters
        ----------
        points : sequence of (x, y[, z])
            Polyline vertices.
        closed : bool
            If True, close the polyline by connecting last to first.
        radius, material, n_internal, segments
            Passed to ``add_edge``.

        Returns
        -------
        list of int
            Edge IDs created.
        """
        pts = []
        for point in points:
            _reject_masked_coordinates(point, "position")
            pts.append(np.asarray(point, dtype=np.float64))
        existing_hash_keys = set()
        for point in pts:
            _, key = self._prepare_node_position(point)
            if key in self._spatial_hash:
                existing_hash_keys.add(key)
        node_start, edge_start = self._next_node_id, self._next_edge_id
        try:
            nids = [self.add_node(p) for p in pts]
            edge_ids = []
            pairs = list(zip(nids[:-1], nids[1:]))
            if closed and len(nids) > 2:
                pairs.append((nids[-1], nids[0]))
            for ni, nj in pairs:
                eid = self.add_edge(
                    ni, nj, radius=radius, material=material,
                    n_internal=n_internal, segments=segments, **metadata,
                )
                if eid >= 0:
                    edge_ids.append(eid)
            return edge_ids
        except Exception:
            # IDs allocated by this call are monotonic. Remove only those
            # elements, preserving existing objects and parallel representatives.
            for eid in range(self._next_edge_id - 1, edge_start - 1, -1):
                self.remove_edge(eid)
            for nid in range(self._next_node_id - 1, node_start - 1, -1):
                node = self._nodes.pop(nid, None)
                if node is not None:
                    key = self._pos_key(node.position)
                    bucket = self._spatial_hash.get(key)
                    if bucket is not None:
                        if nid in bucket:
                            bucket.remove(nid)
                        if not bucket and key not in existing_hash_keys:
                            self._spatial_hash.pop(key)
            self._next_node_id, self._next_edge_id = node_start, edge_start
            raise

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def neighbors(self, node_id: int) -> List[int]:
        """Return list of neighbor node IDs."""
        nbrs = []
        for e in self._edges.values():
            if e.node_i == node_id:
                nbrs.append(e.node_j)
            elif e.node_j == node_id:
                nbrs.append(e.node_i)
        return nbrs

    def degree(self, node_id: int) -> int:
        """Return the degree (number of incident edges) of a node."""
        return sum(
            1 for e in self._edges.values()
            if e.node_i == node_id or e.node_j == node_id
        )

    def node_positions(self) -> np.ndarray:
        """Return (N, 3) array of all node positions, ordered by node_id."""
        if not self._nodes:
            return np.empty((0, 3))
        ids = sorted(self._nodes.keys())
        return np.array([self._nodes[nid].position for nid in ids])

    def edge_array(self) -> np.ndarray:
        """Return (M, 2) array of edge endpoint node IDs."""
        if not self._edges:
            return np.empty((0, 2), dtype=int)
        return np.array([[e.node_i, e.node_j] for e in self._edges.values()], dtype=int)

    def edge_lengths(self) -> np.ndarray:
        """Return array of edge lengths."""
        lengths = []
        for e in self._edges.values():
            pi = self._nodes[e.node_i].position
            pj = self._nodes[e.node_j].position
            lengths.append(np.linalg.norm(pj - pi))
        return np.array(lengths)

    def edge_midpoints(self) -> np.ndarray:
        """Return (M, 3) array of edge midpoints."""
        mids = []
        for e in self._edges.values():
            pi = self._nodes[e.node_i].position
            pj = self._nodes[e.node_j].position
            mids.append((pi + pj) / 2.0)
        return np.array(mids) if mids else np.empty((0, 3))

    def bounding_box(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (min_corner, max_corner) of the bounding box."""
        if not self._nodes:
            return np.zeros(3), np.zeros(3)
        pos = self.node_positions()
        return pos.min(axis=0), pos.max(axis=0)

    def total_edge_length(self) -> float:
        """Sum of all edge lengths."""
        return float(self.edge_lengths().sum()) if self._edges else 0.0

    def _adjacency_lists(self) -> Dict[int, List[int]]:
        """Build operation-local neighbor lists in physical-edge order."""
        adjacency = {nid: [] for nid in self._nodes}
        for edge in self._edges.values():
            adjacency.setdefault(edge.node_i, []).append(edge.node_j)
            if edge.node_j != edge.node_i:
                adjacency.setdefault(edge.node_j, []).append(edge.node_i)
        return adjacency

    def is_connected(self) -> bool:
        """Check connectivity in O(nodes + physical edges) time."""
        if not self._nodes:
            return True
        adjacency = self._adjacency_lists()
        visited = set()
        start = next(iter(self._nodes))
        stack = [start]
        while stack:
            nid = stack.pop()
            if nid in visited:
                continue
            visited.add(nid)
            stack.extend(adjacency[nid])
        return len(visited) == len(self._nodes)

    def connected_components(self) -> List[set]:
        """Return component node sets in node insertion order, in O(N + E)."""
        adjacency = self._adjacency_lists()
        visited = set()
        components = []
        for start in self._nodes:
            if start in visited:
                continue
            comp = set()
            stack = [start]
            while stack:
                nid = stack.pop()
                if nid in visited:
                    continue
                visited.add(nid)
                comp.add(nid)
                stack.extend(n for n in adjacency[nid] if n not in visited)
            components.append(comp)
        return components

    # ------------------------------------------------------------------
    # Discretize edges (add internal points for deformation support)
    # ------------------------------------------------------------------

    def discretize_edges(self, n_points_per_edge: int = 8) -> "StructureGraph":
        """Return a copy, filling edges that have no stored internal samples.

        Edges with ``internal_points=None`` or an empty array receive
        ``n_points_per_edge`` equally spaced endpoint-linear samples. Existing
        nonempty samples are preserved exactly, including collinear points;
        their count need not equal ``n_points_per_edge``. In particular, zero
        requests no new samples and does not clear stored geometry.

        Physical nodes, edges, IDs, materials and ``segments`` are unchanged.
        These geometry samples are not additional mechanical nodes and do not
        supply an interior displacement field.
        """
        g = self.copy()
        for eid, edge in g._edges.items():
            pi = g._nodes[edge.node_i].position
            pj = g._nodes[edge.node_j].position
            t = np.linspace(0, 1, n_points_per_edge + 2)[1:-1]
            if edge.internal_points is not None and len(edge.internal_points) > 0:
                continue
            edge.internal_points = (
                pi[None, :] * (1 - t[:, None]) + pj[None, :] * t[:, None]
            )
        return g

    # ------------------------------------------------------------------
    # Copy / merge
    # ------------------------------------------------------------------

    def copy(self) -> "StructureGraph":
        """Deep copy of this graph."""
        g = StructureGraph(
            dimension=self._dimension,
            tolerance=self._tolerance,
            box_size=self._box_size.copy() if self._box_size is not None else None,
        )
        g._metadata = copy.deepcopy(self._metadata)
        for nid, node in self._nodes.items():
            new_node = SNode(
                position=node.position.copy(),
                node_id=node.node_id,
                boundary=tuple(node.boundary),
                metadata=copy.deepcopy(node.metadata),
            )
            g._nodes[nid] = new_node
            key = g._pos_key(node.position)
            g._spatial_hash.setdefault(key, []).append(nid)
        g._next_node_id = self._next_node_id
        g._edge_set = dict(self._edge_set)
        g._parallel_edges = {key: OrderedDict(members) for key, members in self._parallel_edges.items()}
        for eid, edge in self._edges.items():
            new_edge = SEdge(
                node_i=edge.node_i,
                node_j=edge.node_j,
                edge_id=edge.edge_id,
                radius=edge.radius,
                material=copy.deepcopy(edge.material),
                internal_points=edge.internal_points.copy() if edge.internal_points is not None else None,
                segments=edge.segments,
                metadata=copy.deepcopy(edge.metadata),
            )
            g._edges[eid] = new_edge
        g._next_edge_id = self._next_edge_id
        return g

    def merge(self, other: "StructureGraph") -> "StructureGraph":
        """Merge another graph into this one (union). Returns new graph."""
        g = self.copy()
        id_map = {}
        for nid, node in other._nodes.items():
            new_nid = g.add_node(
                node.position, boundary=tuple(node.boundary),
                merge=False,
            )
            # Metadata is data, including keys that name constructor arguments.
            g._nodes[new_nid].metadata = copy.deepcopy(node.metadata)
            id_map[nid] = new_nid
        for eid, edge in other._edges.items():
            new_eid = g.add_edge(
                id_map[edge.node_i], id_map[edge.node_j],
                radius=edge.radius, material=copy.deepcopy(edge.material),
                internal_points=edge.internal_points.copy() if edge.internal_points is not None else None,
                segments=edge.segments, allow_parallel=True,
            )
            g._edges[new_eid].metadata = copy.deepcopy(edge.metadata)
        return g

    # ------------------------------------------------------------------
    # Conversions
    # ------------------------------------------------------------------

    def to_networkx(self):
        """Convert to a NetworkX graph, retaining parallel fibers when present."""
        try:
            import networkx as nx
        except ImportError:
            raise ImportError("networkx required: pip install networkx")
        pairs = [frozenset((e.node_i, e.node_j)) for e in self._edges.values()]
        G = nx.MultiGraph() if len(set(pairs)) < len(pairs) else nx.Graph()
        def project_metadata(attributes, metadata, structural):
            # The flat projection reserves its structural keys. Keep the full
            # original metadata in a namespace whenever those keys collide,
            # including a collision with the namespace itself.
            attributes.update(metadata)
            if metadata.keys() & (structural.keys() | {"_fibernet_metadata"}):
                attributes["_fibernet_metadata"] = dict(metadata)
            attributes.update(structural)

        for nid, node in self._nodes.items():
            G.add_node(nid)
            project_metadata(G.nodes[nid], node.metadata, {
                "pos": tuple(node.position[:2]) if self._dimension == 2 else tuple(node.position),
                "boundary": node.boundary,
            })
        for eid, edge in self._edges.items():
            key = G.add_edge(edge.node_i, edge.node_j)
            attributes = (G.edges[edge.node_i, edge.node_j, key]
                          if G.is_multigraph() else G.edges[edge.node_i, edge.node_j])
            project_metadata(attributes, edge.metadata, {
                "radius": edge.radius, "edge_id": eid, "segments": edge.segments,
            })
        return G

    @classmethod
    def from_networkx(cls, G, dimension: int = 2, tolerance: float = 1e-6,
                      *, preserve_metadata: bool = False) -> "StructureGraph":
        """Create a StructureGraph from a NetworkX Graph or MultiGraph.

        Expects nodes to have a 'pos' attribute (2-tuple or 3-tuple).
        By default, graph, node and edge attributes other than the structural
        fields are discarded, as in the legacy projection. Set
        ``preserve_metadata=True`` to deep-copy graph attributes and the
        nonstructural node/edge attributes into their corresponding metadata.
        For graphs produced by ``to_networkx()``, reserved attribute
        collisions are restored from its ``_fibernet_metadata`` dictionary;
        ordinary flat attributes take precedence if edited after export, and
        values missing from the flat attributes fall back to that dictionary.
        A dictionary under that name containing structural keys is interpreted
        as this projection namespace, including for other NetworkX graphs.

        This remains a projection: IDs are reassigned; material and curved
        geometry are not reconstructed. Self-loops are ignored and opposite
        directed edges in a non-multigraph collapse, keeping the first edge's
        metadata. For native record roundtrips use
        ``to_networkx_lossless`` and ``from_networkx_lossless`` instead.
        """
        g = cls(dimension=dimension, tolerance=tolerance)
        if preserve_metadata:
            g._metadata = copy.deepcopy(dict(G.graph))

        def projected_metadata(data, structural):
            """Copy flat attributes and recover the exporter's collision keys."""
            namespace = data.get("_fibernet_metadata")
            collision_keys = set(structural) | {"_fibernet_metadata"}
            is_projection_namespace = (isinstance(namespace, dict)
                                       and bool(namespace.keys() & collision_keys))
            excluded = set(structural)
            if is_projection_namespace:
                excluded.add("_fibernet_metadata")
            metadata = dict(namespace) if is_projection_namespace else {}
            metadata.update({key: value for key, value in data.items() if key not in excluded})
            return copy.deepcopy(metadata)

        id_map = {}
        for n, data in G.nodes(data=True):
            pos = data.get("pos", (0, 0, 0))
            bnd = data.get("boundary", (False,) * 6)
            nid = g.add_node(pos, boundary=bnd, merge=False)
            if preserve_metadata:
                g._nodes[nid].metadata = projected_metadata(data, ("pos", "boundary"))
            id_map[n] = nid
        for u, v, data in G.edges(data=True):
            previous_count = g.num_edges
            eid = g.add_edge(
                id_map[u], id_map[v],
                radius=data.get("radius", 0.1),
                segments=data.get("segments", 4),
                allow_parallel=G.is_multigraph(),
            )
            # Self-loops are ignored by the existing projection; a repeated
            # directed edge may also collapse onto an existing undirected edge.
            if preserve_metadata and g.num_edges > previous_count:
                g._edges[eid].metadata = projected_metadata(
                    data, ("radius", "edge_id", "segments"))
        return g

    def to_networkx_lossless(self):
        """Export a detached native-v1 MultiGraph, preserving IDs and ordering.

        Native records live under ``_fibernet``; arbitrary NetworkX topology
        edits are not supported by this complete-record interchange protocol.
        """
        from fibernet.io.networkx_adapter import _to_networkx_lossless
        return _to_networkx_lossless(self)

    @classmethod
    def from_networkx_lossless(cls, G) -> "StructureGraph":
        """Import current native-v1 records with strict identity validation.

        The stored dimension/tolerance are authoritative. Use ``from_networkx``
        for the existing projection importer and its configuration overrides.
        """
        from fibernet.io.networkx_adapter import _from_networkx_lossless
        return _from_networkx_lossless(G, cls)

    @classmethod
    def from_numpy(
        cls,
        positions: Union[np.ndarray, Sequence[Sequence[float]]],
        edges: Union[np.ndarray, Sequence[Sequence[int]]],
        radii: Union[float, np.ndarray, Sequence[float]] = 0.1,
        *,
        dimension: int = 2,
        node_ids: Optional[Union[np.ndarray, Sequence[int]]] = None,
        edge_ids: Optional[Union[np.ndarray, Sequence[int]]] = None,
        tolerance: float = 1e-6,
        box_size: Optional[Sequence[float]] = None,
    ) -> "StructureGraph":
        """Construct a straight-fiber graph from dense numerical arrays.

        Positions have shape (N, 2) or (N, 3); edges have shape (M, 2)
        and index *rows* of positions, not stable node IDs. Radii are a
        positive scalar or one value per edge. Optional nonnegative integer
        IDs preserve external identity; defaults follow row order. Parallel
        edges are distinct and coincident nodes are not merged. Each edge
        starts with its own generic Material and no internal stations.
        Use from_dict for metadata, materials or full curve persistence.

        Arrays are validated and detached before construction. The spatial
        hash and next-ID counters have normal StructureGraph semantics.
        """
        def real_scalar(value):
            return (not isinstance(value, (bool, np.bool_))
                    and isinstance(value, (int, float, np.integer, np.floating))
                    and (not isinstance(value, np.generic) or value.dtype.kind in 'iuf'))

        def integer_scalar(value):
            return (not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, np.integer))
                    and (not isinstance(value, np.generic) or value.dtype.kind in 'iu'))

        if not integer_scalar(dimension) or dimension not in (2, 3):
            raise ValueError("dimension must be integer 2 or 3")
        dimension = int(dimension)
        if not real_scalar(tolerance):
            raise ValueError("tolerance must be a finite nonnegative scalar")
        try:
            tol = float(tolerance)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("tolerance must be a finite nonnegative scalar") from exc
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tolerance must be a finite nonnegative scalar")
        if ((tolerance != 0 and tol == 0)
                or (integer_scalar(tolerance) and int(tol) != int(tolerance))
                or (isinstance(tolerance, np.floating) and tolerance.dtype.itemsize > 8
                    and type(tolerance)(tol) != tolerance)):
            raise ValueError("tolerance cannot be represented exactly in float64")

        def reject_masks(values, label):
            if np.ma.isMaskedArray(values):
                raise ValueError(f'{label} must not be masked')
            if isinstance(values, (list, tuple)):
                for item in values:
                    reject_masks(item, label)
            elif isinstance(values, np.ndarray) and values.dtype.kind == 'O':
                for item in values.flat:
                    reject_masks(item, label)

        def numeric(values, label):
            reject_masks(values, label)
            raw = np.asarray(values if isinstance(values, np.ndarray)
                             else np.asarray(values, dtype=object))
            if raw.dtype.kind == 'O':
                if any(not real_scalar(v) for v in raw.flat):
                    raise ValueError(f"{label} must contain real numbers")
            elif raw.dtype.kind not in 'iuf':
                raise ValueError(f"{label} must contain real numbers")
            try:
                with np.errstate(over='raise', invalid='raise', under='ignore'):
                    a = np.array(raw, dtype=np.float64, copy=True)
            except (ValueError, OverflowError, TypeError, FloatingPointError) as exc:
                raise ValueError(f"{label} must contain finite real numbers") from exc
            if not np.isfinite(a).all():
                raise ValueError(f"{label} must contain finite real numbers")
            # The stored graph coordinates are binary64. Reject inexact
            # integral/extended inputs instead of silently collapsing geometry.
            if raw.dtype.kind in 'iu' or (raw.dtype.kind == 'f' and raw.dtype.itemsize > 8):
                with np.errstate(over='ignore', invalid='ignore', under='ignore'):
                    if np.any(a.astype(raw.dtype) != raw):
                        raise ValueError(f"{label} contains values not exactly represented in float64")
            elif raw.dtype.kind == 'O':
                for before, after in zip(raw.flat, a.flat):
                    if ((integer_scalar(before) and int(after) != int(before))
                            or (isinstance(before, np.floating) and before.dtype.itemsize > 8
                                and type(before)(after) != before)
                            or (before != 0 and after == 0)):
                        raise ValueError(f"{label} contains values not exactly represented in float64")
            return a

        def integer(values, label):
            reject_masks(values, label)
            a = np.array(values if isinstance(values, np.ndarray)
                         else np.asarray(values, dtype=object), copy=True)
            if a.dtype.kind == 'O':
                if any(not integer_scalar(v) or v < 0 for v in a.flat):
                    raise ValueError(f"{label} must contain nonnegative integers")
            elif a.dtype.kind not in 'iu' or np.any(a < 0):
                raise ValueError(f"{label} must contain nonnegative integers")
            return a

        def id_list(values, count, label):
            if values is None:
                return list(range(count))
            a = integer(values, label)
            if a.shape != (count,):
                raise ValueError(f"{label} must have shape ({count},)")
            ids = [int(v) for v in a]
            if len(set(ids)) != count:
                raise ValueError(f"{label} must be unique")
            return ids

        p = numeric(positions, "positions")
        if p.ndim != 2 or p.shape[1] not in (2, 3):
            raise ValueError("positions must have shape (N, 2) or (N, 3)")
        if p.shape[1] == 2:
            p = np.column_stack((p, np.zeros(len(p))))
        # Dense row indices are deliberately separate from stable node IDs.
        ij = integer(edges, "edges")
        if ij.shape == (0,):
            ij = ij.reshape(0, 2)
        if ij.ndim != 2 or ij.shape[1] != 2:
            raise ValueError("edges must have shape (M, 2)")
        if np.any(ij >= len(p)):
            raise ValueError("edge row index is outside positions")
        ij = ij.astype(np.intp, copy=False)
        if np.any(ij[:, 0] == ij[:, 1]):
            raise ValueError("edges must have distinct endpoint rows")
        r = numeric(radii, "radii")
        if r.ndim == 0:
            if r <= 0:
                raise ValueError("radii must be positive")
            r = np.full(len(ij), float(r))
        if r.shape != (len(ij),) or np.any(r <= 0):
            raise ValueError("radii must be positive and have one value per edge")
        nids = id_list(node_ids, len(p), "node_ids")
        eids = id_list(edge_ids, len(ij), "edge_ids")
        if box_size is not None:
            box_size = numeric(box_size, "box_size")
            if box_size.shape not in ((2,), (3,)):
                raise ValueError("box_size must have two or three coordinates")
        g = cls(dimension=dimension, tolerance=tol, box_size=box_size)

        # Vectorized spatial keys use precisely the existing ties-to-even
        # rounding. Very large finite keys may need Python's unbounded integers.
        with np.errstate(over='ignore', invalid='ignore'):
            keys = np.rint(p * (1.0 / max(tol, 1e-12)))
        if not np.isfinite(keys).all():
            raise ValueError("position exceeds the spatial hash coordinate range")
        if np.all((keys >= -(2**63)) & (keys < 2**63)):
            keys = keys.astype(np.int64)
            for nid, pos, key in zip(nids, p, keys):
                g._nodes[nid] = SNode(position=pos.copy(), node_id=nid)
                g._spatial_hash.setdefault(tuple(map(int, key)), []).append(nid)
        else:
            for nid, pos in zip(nids, p):
                key = g._checked_position_key(pos)
                g._nodes[nid] = SNode(position=pos.copy(), node_id=nid)
                g._spatial_hash.setdefault(key, []).append(nid)
        for eid, (a, b), radius in zip(eids, ij, r):
            i, j = nids[a], nids[b]
            g._edges[eid] = SEdge(node_i=i, node_j=j, edge_id=eid, radius=float(radius))
            g._index_edge(frozenset((i, j)), eid)
        g._next_node_id = max(nids, default=-1) + 1
        g._next_edge_id = max(eids, default=-1) + 1
        return g

    def to_numpy(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Export to numpy arrays for simulation.

        Returns
        -------
        positions : (N, 3) float64
        edges : (M, 2) int32
        radii : (M,) float64
        """
        if not self._nodes:
            return np.empty((0, 3)), np.empty((0, 2), dtype=np.int32), np.empty((0,))
        id_list = sorted(self._nodes.keys())
        id_to_idx = {nid: idx for idx, nid in enumerate(id_list)}
        positions = np.array([self._nodes[nid].position for nid in id_list])
        edges = np.array(
            [[id_to_idx[e.node_i], id_to_idx[e.node_j]] for e in self._edges.values()],
            dtype=np.int32,
        ).reshape(-1, 2)
        radii = np.array([e.radius for e in self._edges.values()])
        return positions, edges, radii

    def to_fiber_network(self, *, profile=None):
        """Convert through the existing endpoint-chord compatibility bridge.

        With no profile, return the unchanged legacy ``FiberNetwork``.
        ``FiberNetworkProfile`` opts into bounded, explicit loss acceptance and
        returns ``(FiberNetwork, detached_report)``. The report describes this
        conversion only, not downstream mesh export or a lossless roundtrip.
        """
        if profile is not None:
            from fibernet.core.fiber_network_profile import _checked_to_fiber_network
            return _checked_to_fiber_network(self, profile)
        from fibernet.core.fiber import Fiber
        from fibernet.core.network import FiberNetwork, Crosslink

        net = FiberNetwork(dimension=self._dimension, box_size=self.box_size)
        net.metadata = copy.deepcopy(self._metadata)

        node_to_fibers: Dict[int, List[Tuple[int, float]]] = {}
        for nid in self._nodes:
            node_to_fibers[nid] = []

        for eid, edge in self._edges.items():
            pi = self._nodes[edge.node_i].position
            pj = self._nodes[edge.node_j].position
            dist = np.linalg.norm(pj - pi)
            if dist < 1e-12:
                continue
            fid = net.num_fibers
            n_seg = max(edge.segments, max(4, int(dist / max(edge.radius * 2, 0.05))))
            fiber = Fiber.straight(
                pi, pj, radius=edge.radius, material=copy.deepcopy(edge.material),
                fiber_id=fid, segments=n_seg,
            )
            net.add_fiber(fiber)
            node_to_fibers[edge.node_i].append((fid, 0.0))
            node_to_fibers[edge.node_j].append((fid, 1.0))

        for nid, fiber_list in node_to_fibers.items():
            if len(fiber_list) < 2:
                continue
            pos = self._nodes[nid].position
            for i in range(len(fiber_list)):
                for j in range(i + 1, len(fiber_list)):
                    fi, pi_val = fiber_list[i]
                    fj, pj_val = fiber_list[j]
                    net.add_crosslink(Crosslink(
                        fiber_i=fi, fiber_j=fj,
                        param_i=pi_val, param_j=pj_val,
                        position=pos.copy(),
                        crosslink_type="welded",
                    ))
        return net

    @classmethod
    def from_fiber_network(cls, net, tolerance: float = 1e-6, *,
                           allow_approximate: bool = False) -> "StructureGraph":
        """Project straight, unlinked circular fibers onto endpoint nodes.

        Endpoint coincidence is inferred within `tolerance`; original IDs,
        discretization and metadata are not preserved. Straightness admits
        floating-point sampling roundoff (bounded by 1e-8 of the span) and
        checks total arc-length preservation to 1e-10 relative, not arbitrary
        geometric simplification. Coincidence between separate fiber ends
        numerically ambiguous at the merge tolerance is refused. Linked networks, curved
        or backtracking centerlines, collapsed fibers, noncircular sections,
        and periodic geometry require an explicit approximation opt-in. For
        supported explicit welded networks, use the exact or sampled welded
        converters in `fibernet.core` instead of dropping connectivity.

        `allow_approximate=True` retains the historical endpoint projection;
        it can omit internal welds, curves, sections and collapsed fibers.
        Per-fiber material values are detached from the source in either mode.
        """
        if type(allow_approximate) is not bool:
            raise TypeError("allow_approximate must be bool")
        if not allow_approximate:
            from collections.abc import Sequence as FiberSequence
            from fibernet.core.fiber import CrossSection
            if not isinstance(net.fibers, FiberSequence):
                raise ValueError("endpoint projection requires a reusable sequence of fibers")
            if net.box_size is not None:
                _reject_masked_coordinates(net.box_size, "box_size")
                box = np.asarray(net.box_size)
                if (box.ndim != 1 or len(box) not in (2, 3)
                        or box.dtype.kind not in "iuf" or not np.isfinite(box).all()
                        or np.any(box < 0)):
                    raise ValueError("box_size must contain finite nonnegative real lengths")
                with np.errstate(over="ignore", invalid="ignore"):
                    if not np.isfinite(box.astype(float)).all():
                        raise ValueError("box_size must be representable as finite float64 lengths")
            if np.ma.isMaskedArray(tolerance):
                raise ValueError("tolerance must be a finite nonnegative real scalar")
            tol = np.asarray(tolerance)
            if tol.ndim != 0 or tol.dtype.kind not in "iuf":
                raise ValueError("tolerance must be a finite nonnegative real scalar")
            tolerance = float(tol)
            if (not np.isfinite(tolerance) or tolerance < 0
                    or (0 < tolerance < np.sqrt(np.finfo(float).tiny))
                    or tolerance > np.sqrt(np.finfo(float).max)):
                raise ValueError("tolerance outside numerically resolved endpoint-merge range")
            if (tol.dtype.kind in "iu" and int(tol) != int(tolerance)
                    or tol.dtype.kind == "f" and tol[()] != tolerance):
                raise ValueError("tolerance is not exactly representable as float64")
            if net.crosslinks or net.periodic:
                raise ValueError("endpoint projection loses explicit crosslinks or periodic geometry; "
                                 "use a supported exact converter or allow_approximate=True")
            for fiber in net.fibers:
                if fiber.cross_section != CrossSection.CIRCULAR or fiber.cross_section_params:
                    raise ValueError("endpoint projection loses noncircular section data; "
                                     "allow_approximate=True explicitly")
                raw = fiber.centerline
                if np.ma.isMaskedArray(raw):
                    raise ValueError("masked centerlines are unsupported")
                # Native Fiber stores ndarray. Validate manually replaced
                # mixed scalar lists before NumPy promotes integers to float.
                if not isinstance(raw, np.ndarray):
                    values = np.asarray(raw, dtype=object)
                    for value in values.flat:
                        if (isinstance(value, (bool, np.bool_))
                                or not isinstance(value, (int, float, np.integer, np.floating))):
                            raise ValueError("expected finite real centerline coordinates")
                        try:
                            f = float(value)
                            if (not np.isfinite(f)
                                    or (int(f) != int(value) if isinstance(value, (int, np.integer)) else f != value)):
                                raise ValueError("centerline coordinates are not exactly representable as float64")
                        except (OverflowError, TypeError) as exc:
                            raise ValueError("centerline coordinates are not exactly representable as float64") from exc
                xyz = np.asarray(raw)
                if (xyz.ndim != 2 or xyz.shape[1:] != (3,) or len(xyz) < 2
                        or xyz.dtype.kind not in "iuf" or not np.isfinite(xyz).all()):
                    raise ValueError("expected finite real 3D centerline samples")
                # Relative checks are invariant to uniform length scaling.
                # Do not use the user merging tolerance to erase a true kink.
                with np.errstate(over="ignore", invalid="ignore"):
                    converted = xyz.astype(float)
                if not np.isfinite(converted).all():
                    raise ValueError("centerline coordinates are not representable as float64")
                if (xyz.dtype.kind in "iu" and np.any(xyz.astype(object) != converted.astype(object))
                        or xyz.dtype.kind == "f" and np.any(xyz != converted.astype(xyz.dtype))):
                    raise ValueError("centerline coordinates are not exactly representable as float64")
                xyz = converted
                if net.dimension == 2 and np.any(xyz[:, 2] != 0.0):
                    raise ValueError("2D endpoint projection cannot preserve out-of-plane geometry")
                with np.errstate(over="ignore", invalid="ignore"):
                    d = xyz - xyz[0]
                    scale = float(np.max(np.abs(d)))
                if not np.isfinite(scale) or scale == 0.0:
                    raise ValueError("endpoint projection would lose collapsed or unresolved geometry; "
                                     "allow_approximate=True explicitly")
                d /= scale
                line = d[-1]
                norm = float(np.linalg.norm(line))
                if norm == 0.0:
                    raise ValueError("endpoint projection would collapse a fiber; "
                                     "allow_approximate=True explicitly")
                # The graph's existing length/merge operations use the direct
                # Euclidean norm. Refuse magnitudes at which that norm loses
                # the physical length rather than approving a broken graph.
                safe_length = scale * norm
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    graph_length = float(np.linalg.norm(xyz[-1] - xyz[0]))
                if (not np.isfinite(safe_length) or not np.isfinite(graph_length)
                        or graph_length <= 0.0 or abs(graph_length/safe_length-1.0) > 1e-12):
                    raise ValueError("fiber length outside numerically resolved graph range; "
                                     "allow_approximate=True explicitly")
                if graph_length < tolerance:
                    raise ValueError("endpoint projection would collapse a fiber; "
                                     "allow_approximate=True explicitly")
                axis = line / norm
                t = d @ axis
                # Interpolation at a nonzero coordinate offset can have
                # coordinate-sized ulps, rather than span-sized ulps. Admit
                # that rounding without using the user merge tolerance to
                # erase curves. The cap is a numerical geometry domain;
                # ambiguous larger deviations still fail closed.
                with np.errstate(over="ignore", invalid="ignore"):
                    coordinate_ulp = np.minimum(np.max(np.abs(np.spacing(np.abs(xyz))), axis=0) / scale, 1e-8)
                # Do not let a large constant coordinate relax a small
                # perpendicular coordinate. Propagate only its axial
                # component into the projected parameter error.
                axial_ulp = float(np.abs(axis) @ coordinate_ulp)
                base_tol = 64 * np.finfo(float).eps
                transverse_tol = np.maximum(base_tol, np.minimum(1e-8, 8 * (coordinate_ulp + np.abs(axis)*axial_ulp)))
                parameter_tol = max(base_tol, min(1e-8, 8 * axial_ulp))
                transverse = d - t[:, None] * axis
                arc = float(np.sum(np.linalg.norm(np.diff(d, axis=0), axis=1)))
                if (np.any(np.abs(transverse) > transverse_tol)
                        or np.any(np.linalg.norm(transverse, axis=1) > 1e-8 * norm)
                        or np.any(np.diff(t) < -parameter_tol)
                        or t.min() < -parameter_tol or t.max() > norm + parameter_tol
                        or abs(arc/norm - 1.0) > 1e-10):
                    raise ValueError("endpoint projection loses a curved or backtracking centerline, or sampling is numerically unresolved; "
                                     "use a supported sampled converter or allow_approximate=True")
        g = cls(dimension=net.dimension, tolerance=tolerance, box_size=net.box_size)
        def endpoint_node(position, own_start=None):
            if allow_approximate or tolerance == 0.0:
                return g.add_node(position, merge=True)
            from itertools import product
            pos, key = g._prepare_node_position(position)
            keys = g._nearby_keys(key)
            normal_count = len(keys)
            scaled = pos / max(tolerance, 1e-12)
            # At round-to-even half-cell boundaries two nodes less than one
            # cell apart can have keys two apart. Only this boundary needs
            # the extra neighboring cells; ordinary insertion stays sparse.
            near_half = np.abs(scaled - np.floor(scaled) - .5) <= 8*np.abs(np.spacing(scaled))
            if np.any(near_half):
                offsets = [(-2,-1,0,1,2) if hit else (-1,0,1) for hit in near_half]
                keys.extend(tuple(k+d for k,d in zip(key,delta))
                            for delta in product(*offsets) if 2 in delta or -2 in delta)
            first = None
            for index, candidate_key in enumerate(keys):
                for nid in g._spatial_hash.get(candidate_key, ()):
                    other = g.nodes[nid].position
                    distance = float(np.linalg.norm(pos-other))
                    if index < normal_count and first is None and distance < tolerance:
                        first = nid
                    if nid == own_start or distance == 0.0:
                        continue
                    uncertainty = max(8*np.finfo(float).eps*tolerance,
                        2*float(np.linalg.norm(np.maximum(np.abs(np.spacing(pos)),
                                                       np.abs(np.spacing(other))))))
                    if abs(distance-tolerance) <= uncertainty:
                        raise ValueError("endpoint coincidence is numerically unresolved at the merge tolerance")
            if type(g) is not StructureGraph:
                return g.add_node(pos, merge=True)
            # Reuse the original first match and the already checked key;
            # do not repeat all 27 lookups via add_node for the native graph.
            return first if first is not None else g._append_prepared_node(pos,key,None,{})

        for fiber in net.fibers:
            prior_count = g.num_nodes
            n_start = endpoint_node(fiber.start_point)
            # A new fiber's own exact-length equality follows the graph's
            # strict merge predicate; other boundary coincidences fail closed.
            n_end = endpoint_node(fiber.end_point, n_start if g.num_nodes > prior_count else None)
            if n_start == n_end:
                if not allow_approximate:
                    raise ValueError("endpoint merging would collapse a fiber; "
                                     "allow_approximate=True explicitly")
                continue
            if not allow_approximate:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    length = float(np.linalg.norm(g.nodes[n_end].position - g.nodes[n_start].position))
                if not np.isfinite(length) or length <= 0.0:
                    raise ValueError("merged edge length outside numerically resolved graph range")
            material = copy.deepcopy(fiber.material)
            eid = g.add_edge(n_start, n_end, radius=fiber.radius, material=material,
                             allow_parallel=True)
            if not allow_approximate and material is not None:
                # The legacy graph owner defaults via truthiness; a valid
                # custom Material need not be truthy. Preserve the explicit
                # detached object instead of silently replacing its modulus.
                g.edges[eid].material = material
        return g

    # ------------------------------------------------------------------
    # Hash / fingerprint for caching
    # ------------------------------------------------------------------

    def fingerprint(self) -> str:
        """Compute a deterministic hash of the graph topology and geometry.

        Useful for caching simulation results and detecting changes.
        """
        h = hashlib.sha256()
        h.update(f"dim={self._dimension}".encode())
        for nid in sorted(self._nodes.keys()):
            pos = self._nodes[nid].position
            h.update(f"n{nid}:{pos[0]:.10f},{pos[1]:.10f},{pos[2]:.10f}".encode())
        for eid in sorted(self._edges.keys()):
            e = self._edges[eid]
            h.update(f"e{eid}:{e.node_i}-{e.node_j}:r{e.radius:.6f}".encode())
        return h.hexdigest()[:16]

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialize graph schema 3.1, including each edge's material.

        Material records contain only JSON data, never serialized Python objects.
        Curves are None, empty one-dimensional sequences, or finite real
        (M, 3) coordinates. MaskedArray inputs are accepted only when no entries
        are masked. Saving also requires scalar types supported by the standard
        JSON encoder. Curve validation does not mutate stored coordinates.
        Graph, node and edge metadata are copied with ``copy.deepcopy``; edits
        to exported standard containers do not mutate the graph. The live
        graph/node/edge metadata accessors remain mutable.
        """

        def material_record(material):
            if not isinstance(material, Material):
                raise ValueError('edge material must be a Material instance')
            try:
                return _material_record(material.to_dict())
            except (AttributeError, TypeError) as exc:
                raise ValueError('edge material cannot be serialized as JSON data') from exc

        return {
            "version": "3.1",
            "dimension": self._dimension,
            "tolerance": self._tolerance,
            "next_node_id": self._next_node_id,
            "next_edge_id": self._next_edge_id,
            "box_size": self._box_size.tolist() if self._box_size is not None else None,
            "metadata": copy.deepcopy(self._metadata),
            "nodes": [
                {
                    "id": nid,
                    "position": node.position.tolist(),
                    "boundary": [bool(b) for b in node.boundary],
                    "metadata": copy.deepcopy(node.metadata),
                }
                for nid, node in sorted(self._nodes.items())
            ],
            "edges": [
                {
                    "id": eid,
                    "node_i": edge.node_i,
                    "node_j": edge.node_j,
                    "radius": edge.radius,
                    "material": material_record(edge.material),
                    "segments": self._json_segment_count(edge.segments),
                    "internal_points": (
                        _serialized_internal_points(
                            edge.internal_points, eid, allow_unmasked=True
                        ).tolist() if edge.internal_points is not None else None
                    ),
                    "metadata": copy.deepcopy(edge.metadata),
                }
                for eid, edge in sorted(self._edges.items())
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StructureGraph":
        """Deserialize without renumbering nodes or parallel fibers.

        Legacy records without IDs use their zero-based list positions.
        Missing next-ID counters are inferred from the largest stored ID.
        Legacy missing materials use a fresh generic Material. Versions 3.0,
        3.1 and version-less records are accepted; unknown versions are rejected.
        Programmatic construction requires a nodes iterable; edges may be
        omitted for a node-only graph. Node and edge records are consumed once
        in order, without first materializing a list. Native JSON loading has
        the stricter requirement of explicit nodes and edges arrays.
        """
        if not isinstance(data, dict) or 'nodes' not in data:
            raise ValueError("StructureGraph dictionary requires nodes records")
        if 'fibers' in data or 'crosslinks' in data:
            raise ValueError("StructureGraph cannot load FiberNetwork fields")
        if data.get('version', '3.0') not in ('3.0', '3.1'):
            raise ValueError('unsupported StructureGraph schema version')
        from collections.abc import Mapping

        def records(value, name):
            if isinstance(value, (str, bytes, bytearray, Mapping)):
                raise ValueError(f'StructureGraph {name} must be an iterable of records')
            try:
                return enumerate(value)
            except TypeError as exc:
                raise ValueError(f'StructureGraph {name} must be an iterable of records') from exc

        node_records = records(data['nodes'], 'nodes')
        edge_records = records(data.get('edges', ()), 'edges')
        g = cls(
            dimension=data.get("dimension", 2),
            tolerance=data.get("tolerance", 1e-6),
            box_size=data.get("box_size"),
        )
        def identifier(value, name):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
            return int(value)

        g._metadata = copy.deepcopy(data.get("metadata", {}))
        for index, nd in node_records:
            nid = identifier(nd.get("id", index), 'node ID')
            if nid in g._nodes:
                raise ValueError(f'duplicate node ID: {nid}')
            g._next_node_id = nid
            g.add_node(
                nd["position"],
                boundary=tuple(nd.get("boundary", (False,) * 6)),
                merge=False,
            )
            g._nodes[nid].metadata = copy.deepcopy(nd.get("metadata", {}))
        for index, ed in edge_records:
            eid = identifier(ed.get("id", index), 'edge ID')
            if eid in g._edges:
                raise ValueError(f'duplicate edge ID: {eid}')
            node_i = identifier(ed['node_i'], 'edge endpoint')
            node_j = identifier(ed['node_j'], 'edge endpoint')
            if node_i == node_j:
                raise ValueError('serialized edges must have distinct endpoints')
            g._next_edge_id = eid
            ip = _serialized_internal_points(ed.get("internal_points"), eid)
            try:
                material = (Material.from_dict(_material_record(ed['material']))
                            if 'material' in ed else Material())
            except (ValueError, TypeError, ZeroDivisionError) as exc:
                raise ValueError(f'invalid material for edge {eid}: {exc}') from exc
            g.add_edge(
                node_i, node_j,
                radius=ed.get("radius", 0.1),
                material=material,
                internal_points=ip,
                segments=ed.get("segments", 4),
                allow_parallel=True,
            )
            g._edges[eid].metadata = copy.deepcopy(ed.get("metadata", {}))
        for name, entries in (('node', g._nodes), ('edge', g._edges)):
            minimum = max(entries, default=-1) + 1
            counter = identifier(data.get(f'next_{name}_id', minimum), f'next {name} ID')
            if counter < minimum:
                raise ValueError(f'next {name} ID must exceed all stored IDs')
            setattr(g, f'_next_{name}_id', counter)
        return g

    def save_json(self, path: str):
        """Save graph JSON, preserving an existing file if serialization fails.

        Serialization completes before opening the destination. Parent directories
        are not created. This protects against serialization errors, not partial
        filesystem writes or interruption after the destination has been opened.
        """
        payload = json.dumps(self.to_dict(), indent=2)
        # Key coercion can create duplicates that our reader rejects.
        json.loads(payload, object_pairs_hook=_unique_json_object_pairs)
        with open(path, "w") as f:
            f.write(payload)

    @classmethod
    def load_json(cls, path: str) -> "StructureGraph":
        """Load native graph JSON with explicit nodes and edges arrays."""
        with open(path) as f:
            return cls._from_json_record(json.load(f, object_pairs_hook=_unique_json_object_pairs))

    @classmethod
    def _from_json_record(cls, data: dict) -> "StructureGraph":
        """Admit an already-parsed native JSON graph, including captured bytes."""
        if not isinstance(data, dict) or not all(isinstance(data.get(key), list)
                                                for key in ('nodes', 'edges')):
            raise ValueError("StructureGraph JSON requires nodes and edges arrays")
        return cls.from_dict(data)

    @staticmethod
    def _json_segment_count(value):
        """Convert only positive, int64-range NumPy segment counts for JSON."""
        # timedelta64 is an np.integer in NumPy, but is not a segment count.
        if isinstance(value, np.integer) and value.dtype.kind in "iu":
            count = int(value)
            if 0 < count <= np.iinfo(np.int64).max:
                return count
        return value

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        box_str = ""
        if self._box_size is not None:
            box_str = f", box={self._box_size[:2].tolist()}"
        return (
            f"StructureGraph(dim={self._dimension}, "
            f"nodes={self.num_nodes}, edges={self.num_edges}{box_str})"
        )

    def summary(self) -> str:
        """Return a multi-line summary string."""
        bb_min, bb_max = self.bounding_box()
        n_comp = len(self.connected_components())
        lines = [
            f"StructureGraph (dim={self._dimension})",
            f"  Nodes: {self.num_nodes}",
            f"  Edges: {self.num_edges}",
            f"  Components: {n_comp}",
            f"  Bounding box: {bb_min.tolist()} → {bb_max.tolist()}",
            f"  Total edge length: {self.total_edge_length():.4f}",
        ]
        if self._box_size is not None:
            lines.append(f"  Box size: {self._box_size.tolist()}")
        if self._metadata:
            lines.append(f"  Metadata: {self._metadata}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Material variants
    # ------------------------------------------------------------------

    def with_edge_materials(
        self,
        material: Optional[Material] = None,
        *,
        edge_ids: Optional[Iterable[int]] = None,
        **properties: Any,
    ) -> "StructureGraph":
        """Return a detached graph with updated materials on stable edge IDs.

        Omit edge_ids to edit the entire graph, or supply unique IDs (one ID
        for a single edge). Keyword fields override each edge's existing
        Material unless a replacement template is supplied. Field names and
        units are those of Material. An empty selection returns a detached,
        unchanged graph.

        Editing Young's modulus or Poisson's ratio recomputes isotropic shear
        modulus unless shear_modulus is supplied. Elastic-constant edits on
        anisotropic materials require an explicit stiffness_tensor, or None
        to remove it. Select a solver mode that reads graph materials.
        """
        if material is not None and not isinstance(material, Material):
            raise TypeError("material must be a Material instance")
        if material is None and not properties:
            raise ValueError("supply a material or at least one Material field")
        if "stiffness_tensor" in properties:
            _reject_masked_coordinates(properties["stiffness_tensor"], "stiffness_tensor")
        patches = _material_record(properties)
        selected = tuple(self._edges) if edge_ids is None else tuple(
            _graph_identifier(edge_id, "edge ID") for edge_id in edge_ids
        )
        if len(selected) != len(set(selected)):
            raise ValueError("edge IDs must be unique")
        for edge_id in selected:
            if edge_id not in self._edges:
                raise KeyError(f"Edge {edge_id} not found")

        def record_for(base):
            _reject_masked_coordinates(base.stiffness_tensor, "stiffness_tensor")
            # The checked material record already detaches standard
            # containers, and each replacement is copied once below.
            return _material_record(base._as_dict(detach_extra=False)
                                    if type(base) is Material else base.to_dict())

        template = record_for(material) if material is not None else None

        def plain_record(value):
            kind = type(value)
            if kind is dict:
                return all(type(key) is str and plain_record(item) for key, item in value.items())
            if kind is list:
                return all(map(plain_record, value))
            return value is None or kind is str or kind is int or kind is float or kind is bool

        # JSON-compatible subclasses can implement custom copy behavior.
        reuse_template = (template is not None and len(selected) > 1
                          and plain_record(template) and plain_record(patches))
        update_isotropic = bool({"youngs_modulus", "poissons_ratio"} & patches.keys())
        update_elastic = update_isotropic or "shear_modulus" in patches
        graph = self.copy()
        replacement = None
        for edge_id in selected:
            edge = graph._edges[edge_id]
            if replacement is not None:
                edge.material = copy.deepcopy(replacement)
                continue
            base_material = edge.material if template is None else material
            record = record_for(base_material) if template is None else template.copy()
            if update_elastic and record.get("stiffness_tensor") is not None and "stiffness_tensor" not in patches:
                raise ValueError("elastic overrides on anisotropic materials require an explicit stiffness_tensor")
            if update_isotropic or (not update_elastic
                    and getattr(base_material, "_shear_origin", "unknown") == "derived"
                    and record.get("shear_modulus") is not None):
                # The material record normalizes numeric scalars to binary64.
                # For known-derived G, recompute using those same E/nu values
                # rather than retaining a rounded lower-precision G.
                record["shear_modulus"] = None
            record.update(patches)
            try:
                edited = Material.from_dict(copy.deepcopy(record))
            except ZeroDivisionError as exc:
                raise ValueError("cannot derive shear_modulus when poissons_ratio is -1") from exc
            # Runtime provenance is not serialized in the historical schema.
            # Preserve a known source through non-elastic edits/replacement,
            # without inferring the source of numeric G read from old files.
            if "shear_modulus" in patches and patches["shear_modulus"] is not None:
                object.__setattr__(edited, "_shear_origin", "explicit")
            elif not update_elastic and record.get("shear_modulus") is not None:
                object.__setattr__(edited, "_shear_origin",
                                   getattr(base_material, "_shear_origin", "unknown"))
            _material_record(edited.to_dict())
            edge.material = edited
            if reuse_template:
                # Reuse validation, not the mutable material object.
                replacement = edited
        return graph
