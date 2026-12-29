"""Small identity fingerprints for prepared FEM controls and raw geometry."""
import hashlib

import numpy as np


def row_digest(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        digest.update(repr((a.shape, a.dtype.str)).encode("ascii"))
        digest.update(a.tobytes())
    return digest.hexdigest()


def position_digest(positions):
    return row_digest(np.asarray(positions, dtype="<f8"))


def reference_digest(positions, elements):
    return row_digest(np.asarray(positions, dtype="<f8"),
                      np.asarray(elements, dtype="<i8"))


def graph_reference_digest(graph, node_ids, edge_ids, positions, elements):
    """Bind a supplied specimen in result row order, not graph insertion order.

    This is a snapshot of the graph supplied during conversion, not evidence
    that every graph material property was consumed by the raw solver.
    Non-JSON custom material values make the snapshot unavailable rather than
    introducing an unsupported serialization requirement on raw FEM callers.
    """
    import json
    digest = hashlib.sha256()
    digest.update(b"fibernet.fem.reference_graph/1")
    digest.update(reference_digest(positions, elements).encode("ascii"))
    def record(value):
        data = json.dumps(value, sort_keys=True, allow_nan=False,
                          separators=(",", ":")).encode("utf8")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    try:
        record({"dimension": graph.dimension,
                "units": {key: graph.metadata[key] for key in
                          ("units", "unit", "length_unit", "unit_system", "coordinate_frame")
                          if key in graph.metadata}})
        for nid in node_ids:
            node = graph.nodes[nid]
            record([int(nid), [bool(v) for v in node.boundary]])
        for eid in edge_ids:
            edge = graph.edges[eid]
            material = edge.material.to_dict() if edge.material is not None else None
            record([int(eid), int(edge.node_i), int(edge.node_j), float(edge.radius),
                    int(edge.segments), material])
            if edge.internal_points is not None:
                digest.update(row_digest(np.asarray(edge.internal_points, dtype="<f8")).encode("ascii"))
            else:
                digest.update(b"none")
    except (TypeError, ValueError, OverflowError, RecursionError, AttributeError):
        return None
    return digest.hexdigest()


class BoundFEMForces(np.ndarray):
    """Normal array with the prepared row binding; stripped by raw-array callers."""
    def __new__(cls, values, positions):
        instance = np.asarray(values, dtype=float).view(cls)
        instance._position_digest = position_digest(positions)
        return instance

    def __array_finalize__(self, original):
        self._position_digest = getattr(original, "_position_digest", None)


def validate_prepared_rows(forces, positions):
    expected = getattr(forces, "_position_digest", None)
    if expected is not None and position_digest(positions) != expected:
        raise ValueError("prepared FEM controls disagree with geometry row order; "
                         "use graph_to_fem_input or fem_kwargs(graph, node_ids=...)")
