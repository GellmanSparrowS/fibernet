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
