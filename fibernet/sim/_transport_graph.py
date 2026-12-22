"""Lossless admission of graph identities and coordinate provenance for transport.

Only the fields used by the lumped electrical and thermal models are admitted.
Radii, curves and materials are not inferred as conductance or capacity.
"""

import numpy as np


def _identifier(value, label):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or not 0 <= value <= np.iinfo(np.int64).max
    ):
        raise ValueError(f"{label} must be a nonnegative integer ID fitting int64")
    return int(value)


def _position(value, label):
    # Inspect before NumPy promotion can erase masks, booleans, or complex parts.
    def inspect(item):
        if np.ma.isMaskedArray(item):
            raise ValueError(f"{label} must not contain masked arrays or scalars")
        if isinstance(item, np.ndarray):
            if item.dtype.kind not in "iuf":
                raise ValueError(f"{label} must contain real numeric coordinates")
        elif isinstance(item, (list, tuple)):
            for child in item:
                inspect(child)
        elif isinstance(item, (bool, np.bool_)) or not isinstance(
            item, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"{label} must contain real numeric coordinates")

    inspect(value)
    try:
        raw = np.asarray(value)
        if (
            raw.shape != (3,)
            or raw.dtype.kind not in "iuf"
            or not np.isfinite(raw).all()
        ):
            raise ValueError(f"{label} must contain three finite real coordinates")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            position = np.array(raw, dtype=np.float64, copy=True)
        if not np.isfinite(position).all() or np.any((raw != 0) & (position == 0)):
            raise ValueError(
                f"{label} is not representable as finite nonzero float64 coordinates"
            )
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"{label} must contain three finite real coordinates") from exc
    return position


def _transport_graph_snapshot_scalar(graph):
    """Return detached ordered IDs, positions and oriented endpoint pairs.

    Dictionary keys and record IDs must agree. Node IDs are sorted and edge
    insertion order is retained. No graph mutation, unit conversion, geometry
    repair or inference from non-topological fields is performed.
    """
    node_ids = sorted(_identifier(k, "node ID") for k in graph.nodes)
    edge_ids = [_identifier(k, "edge ID") for k in graph.edges]
    if not node_ids:
        raise ValueError("transport requires a nonempty node set")
    positions = []
    for nid in node_ids:
        node = graph.nodes[nid]
        if _identifier(node.node_id, "node record ID") != nid:
            raise ValueError("node record ID must agree with its dictionary key")
        positions.append(_position(node.position, f"node {nid} position"))
    rows = set(node_ids)
    endpoints = []
    for eid in edge_ids:
        edge = graph.edges[eid]
        if _identifier(edge.edge_id, "edge record ID") != eid:
            raise ValueError("edge record ID must agree with its dictionary key")
        a = _identifier(edge.node_i, "endpoint ID")
        b = _identifier(edge.node_j, "endpoint ID")
        if a not in rows or b not in rows or a == b:
            raise ValueError("each edge needs two distinct existing endpoint IDs")
        endpoints.append((a, b))
    return node_ids, edge_ids, np.array(positions, dtype=np.float64), endpoints


def transport_graph_snapshot(graph):
    """Return detached ordered IDs, positions and oriented endpoint pairs.

    Use a fresh compact validation pass for canonical StructureGraph records.
    Defer all noncanonical inputs to the scalar owner unchanged.
    """
    from ..core.structure_graph import SEdge, SNode, StructureGraph

    if type(graph) is not StructureGraph:
        return _transport_graph_snapshot_scalar(graph)

    def canonical_id(value):
        return type(value) is int and 0 <= value < (1 << 63)

    nodes, edges = getattr(graph, "nodes", None), getattr(graph, "edges", None)
    if (type(nodes) is not dict or type(edges) is not dict
            or not nodes or not all(map(canonical_id, nodes))
            or not all(map(canonical_id, edges))):
        return _transport_graph_snapshot_scalar(graph)
    node_ids = sorted(nodes)
    edge_ids = list(edges)
    positions = []
    for nid in node_ids:
        node = nodes[nid]
        if type(node) is not SNode:
            return _transport_graph_snapshot_scalar(graph)
        position = getattr(node, "position", None)
        record_id = getattr(node, "node_id", None)
        if (not canonical_id(record_id) or record_id != nid
                or type(position) is not np.ndarray or position.shape != (3,)
                or position.dtype != np.dtype(np.float64)):
            return _transport_graph_snapshot_scalar(graph)
        positions.append(position)
    packed = np.array(positions, dtype=np.float64)
    if not np.isfinite(packed).all():
        return _transport_graph_snapshot_scalar(graph)

    endpoints = []
    for eid in edge_ids:
        edge = edges[eid]
        if type(edge) is not SEdge:
            return _transport_graph_snapshot_scalar(graph)
        record_id = getattr(edge, "edge_id", None)
        a, b = getattr(edge, "node_i", None), getattr(edge, "node_j", None)
        if (not canonical_id(record_id) or record_id != eid
                or not canonical_id(a) or not canonical_id(b)
                or a not in nodes or b not in nodes or a == b):
            return _transport_graph_snapshot_scalar(graph)
        endpoints.append((a, b))
    return node_ids, edge_ids, packed, endpoints
