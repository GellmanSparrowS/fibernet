# SPDX-License-Identifier: MIT
"""Private validation shared by nodal moment input adapters."""

import numpy as np


def _validated_moment_components(moments, shape):
    """Use the same finite-real contract for moment rows and ID controls."""
    def has_masked_component(value, levels):
        # Object coercion can expose masked-array backing data when a masked
        # row is nested inside an ordinary Python sequence.
        if np.ma.isMaskedArray(value):
            return True
        if levels and isinstance(value, (list, tuple)):
            return any(has_masked_component(item, levels - 1) for item in value)
        if levels and isinstance(value, np.ndarray) and value.dtype.kind == 'O':
            return any(has_masked_component(item, levels - 1) for item in value.flat)
        return False

    if has_masked_component(moments, len(shape)):
        raise ValueError('3-D FEM moments must not be masked')
    components = np.asarray(moments, dtype=object)
    if components.shape != shape:
        if len(shape) == 1:
            raise ValueError('3-D FEM moments require three components per node')
        raise ValueError('3-D FEM moments require shape (n_nodes, 3)')
    if any(not (type(v) in (int, float) or (
        isinstance(v, np.generic) and v.dtype.kind in 'iuf'
    )) for v in components.flat):
        raise ValueError('3-D FEM moments must contain real, non-boolean components')
    try:
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            out = components.astype(float)
    except (OverflowError, ValueError) as exc:
        raise ValueError('3-D FEM moments must be representable in float64') from exc
    if not np.isfinite(out).all() or np.any((out == 0.0) & (components != 0)):
        raise ValueError('3-D FEM moments must be finite and representable in float64')
    return out
