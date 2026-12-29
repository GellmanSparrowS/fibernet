# SPDX-License-Identifier: MIT
"""Beam section geometry; material and graph are separate owners."""
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
import numpy as np

__all__ = ["RectangularBeamSection"]


@dataclass(frozen=True)
class RectangularBeamSection:
    """Beam section with SI dimensions and a reference global y direction.

    Width is along local y, depth along local z. The reference y direction
    is projected onto the plane normal to the stored edge initial tangent.
    Straight members retain this orientation; the finite smooth-reference
    solver parallel-transports it along a curved member. The
    principal-axis orientation is a part of the geometry, not the material.
    """
    width_m: float
    depth_m: float
    local_y_direction: tuple[float, float, float]

    def __post_init__(self):
        for name in ("width_m", "depth_m"):
            v = getattr(self, name)
            if not isinstance(v, Real) or isinstance(v, (bool, np.bool_)) or not np.isfinite(v) or v <= 0:
                raise ValueError("section width and depth require positive finite SI lengths")
            object.__setattr__(self, name, float(v))
        if np.ma.isMaskedArray(self.local_y_direction) and np.any(np.ma.getmaskarray(self.local_y_direction)):
            raise ValueError("local_y_direction may not contain masked components")
        raw = np.asarray(self.local_y_direction, dtype=object)
        if raw.shape != (3,) or not all(isinstance(v, Real) and not isinstance(v, (bool, np.bool_)) and np.isfinite(v) for v in raw):
            raise ValueError("local_y_direction must be a finite real three-vector")
        v = np.asarray(raw, float)
        scale = float(np.max(np.abs(v)))
        if scale == 0:
            raise ValueError("local_y_direction must be nonzero")
        v = v / scale
        object.__setattr__(self, "local_y_direction", tuple(map(float,v / np.linalg.norm(v))))


def _resolve_rectangular_sections(graph, overrides):
    if overrides is None:
        return {}
    if not isinstance(overrides, Mapping):
        raise ValueError("section_override must be a stable edge-ID mapping")
    result = {}
    for key, section in overrides.items():
        if not isinstance(key, Integral) or isinstance(key, (bool, np.bool_)) or key not in graph.edges or int(key) in result or not isinstance(section, RectangularBeamSection):
            raise ValueError("section overrides require known stable edge IDs and RectangularBeamSection values")
        result[int(key)] = section
    return result


def _rectangular_properties(section):
    w, d = section.width_m, section.depth_m
    a, b = max(w, d), min(w, d)
    odd = np.arange(1., 128., 2.)
    # Saint-Venant torsion of a solid rectangle, long side a, short side b.
    J = a*b**3/3 * (1 - 192*b/(np.pi**5*a)*np.sum(np.tanh(np.pi*a*odd/(2*b))/odd**5))
    return w*d, w*d**3/12, d*w**3/12, J



def _rectangular_axes(delta, section):
    x = delta/np.linalg.norm(delta)
    seed = np.asarray(section.local_y_direction)
    z = np.cross(x,seed)
    n = np.linalg.norm(z)
    if n <= 1e-8:
        raise ValueError("local_y_direction parallel or numerically near-parallel to reference edge")
    z /= n
    y = np.cross(z,x)
    y /= np.linalg.norm(y)
    z = np.cross(x,y)
    R = np.column_stack((x,y,z))
    return R
