"""
Fiber class - represents a single fiber with 3D geometry, cross-section, and material.

A fiber is defined by a centerline (3D curve), a cross-section profile, and a material.
Supports straight, curved (Bezier/spline), helical, and arbitrary parametric paths.
"""

from copy import deepcopy
from array import array as typed_array
from collections.abc import Sequence
from inspect import getattr_static

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict, Any, Union
from enum import Enum

from fibernet.core.material import Material


class CrossSection(Enum):
    """Supported cross-section shapes."""
    CIRCULAR = "circular"
    RECTANGULAR = "rectangular"
    ELLIPTICAL = "elliptical"
    HOLLOW_CIRCULAR = "hollow_circular"
    TRIANGULAR = "triangular"
    CUSTOM = "custom"


def _centerline_has_mask(value):
    """Find missing entries before ndarray conversion drops their masks."""
    if isinstance(value, np.ndarray):
        if np.ma.isMaskedArray(value) and np.ma.is_masked(value):
            return True
        if value.dtype.kind == 'O':
            return any(_centerline_has_mask(item) for item in value.flat)
    elif isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray, memoryview, range, typed_array)):
        if type(value) not in (list, tuple):
            # A Sequence may actually be an array provider. Respect NumPy's
            # protocol precedence without executing descriptors or probing a
            # potentially synthesized array protocol ourselves.
            protocols = ('__array__', '__array_interface__', '__array_struct__', '__buffer__')
            cls = type(value)
            if (any(getattr_static(value, name, None) is not None for name in protocols)
                    or getattr_static(cls, '__getattr__', None) is not None
                    or getattr_static(cls, '__getattribute__') is not object.__getattribute__):
                return False
        return any(_centerline_has_mask(item) for item in value)
    return False


def _has_array_protocol(value):
    cls = type(value)
    return (any(getattr_static(value, name, None) is not None for name in
                ('__array__', '__array_interface__', '__array_struct__', '__buffer__'))
            or getattr_static(cls, '__getattr__', None) is not None
            or getattr_static(cls, '__getattribute__') is not object.__getattribute__)


def _check_centerline_precision(value):
    """Check integer/extended precision before mixed-array promotion."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind in 'iu' and value.size:
            if np.min(value) < -2**53 or np.max(value) > 2**53:
                if any(int(x) != int(float(x)) for x in value.flat):
                    raise ValueError("integer centerline coordinates must be exactly representable as float64")
        elif value.dtype.kind == 'f' and value.dtype.itemsize > 8:
            with np.errstate(over='ignore', invalid='ignore'):
                if np.any(value != value.astype(float).astype(value.dtype)):
                    raise ValueError("centerline coordinates must be exactly representable as float64")
        elif value.dtype.kind == 'O':
            for item in value.flat:
                _check_centerline_precision(item)
    elif isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        try:
            exact = int(float(value)) == int(value)
        except (OverflowError, ValueError):
            exact = False
        if not exact:
            raise ValueError("integer centerline coordinates must be exactly representable as float64")
    elif isinstance(value, np.floating) and value.dtype.itemsize > 8:
        _check_centerline_precision(np.asarray(value))
    elif isinstance(value, (memoryview, typed_array, range)):
        _check_centerline_precision(np.asarray(value))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if type(value) in (list, tuple) or not _has_array_protocol(value):
            for item in value:
                _check_centerline_precision(item)


def _materialize_centerline_precision(value):
    # An ordinary mixed sequence can itself contain an array provider. Resolve
    # providers once and check native dtypes before assembling the outer array.
    if isinstance(value, np.ndarray):
        _check_centerline_precision(value)
        return value
    if isinstance(value, (int, float, complex, np.generic, str, bytes, bytearray)):
        _check_centerline_precision(value)
        return value
    if (isinstance(value, Sequence) and not isinstance(value,(memoryview,typed_array,range))
            and (type(value) in (list,tuple) or not _has_array_protocol(value))):
        return [_materialize_centerline_precision(item) for item in value]
    raw = np.asanyarray(value)
    if _centerline_has_mask(raw):
        raise ValueError("centerline must not contain masked coordinates")
    _check_centerline_precision(raw)
    return raw


def _as_centerline_float64(value):
    if _centerline_has_mask(value):
        raise ValueError("centerline must not contain masked coordinates")
    raw = np.asarray(_materialize_centerline_precision(value))
    _check_centerline_precision(raw)
    return raw.astype(np.float64, copy=False)


@dataclass
class Fiber:
    """Represents a single fiber in a fiber network.

    Parameters
    ----------
    centerline : np.ndarray
        Nx3 array of centerline points defining the fiber path. Actively masked
        coordinates are refused; fully observed masked arrays are accepted.
    radius : float
        Cross-section radius (for circular) or characteristic dimension.
    material : Material
        Material properties of the fiber.
    cross_section : CrossSection
        Cross-section shape.
    cross_section_params : dict
        Additional cross-section parameters (e.g., width/height for rectangular).
    fiber_id : int
        Unique identifier.
    segments : int
        Number of discretization segments (for simulation).
    """
    centerline: np.ndarray
    radius: float = 1.0
    material: Material = field(default_factory=Material)
    cross_section: CrossSection = CrossSection.CIRCULAR
    cross_section_params: Dict[str, Any] = field(default_factory=dict)
    fiber_id: int = 0
    segments: int = 20

    def __post_init__(self):
        self.centerline = _as_centerline_float64(self.centerline)
        if self.centerline.ndim == 1:
            if len(self.centerline) == 6:
                start, end = self.centerline[:3], self.centerline[3:]
                self.centerline = np.linspace(start, end, self.segments + 1)
            else:
                raise ValueError("centerline must be Nx3 array or 6-element vector [x1,y1,z1,x2,y2,z2]")
        if self.centerline.shape[1] != 3:
            raise ValueError("centerline must have shape (N, 3)")

    @property
    def start_point(self) -> np.ndarray:
        return self.centerline[0]

    @property
    def end_point(self) -> np.ndarray:
        return self.centerline[-1]

    @property
    def num_points(self) -> int:
        return len(self.centerline)

    @property
    def direction(self) -> np.ndarray:
        """Overall direction vector (normalized)."""
        d = self.end_point - self.start_point
        norm = np.linalg.norm(d)
        return d / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0])

    @property
    def length(self) -> float:
        """Total arc length of the fiber."""
        diffs = np.diff(self.centerline, axis=0)
        return float(np.sum(np.linalg.norm(diffs, axis=1)))

    @property
    def cross_section_area(self) -> float:
        """Cross-sectional area."""
        if self.cross_section == CrossSection.CIRCULAR:
            return np.pi * self.radius**2
        elif self.cross_section == CrossSection.RECTANGULAR:
            w = self.cross_section_params.get("width", 2 * self.radius)
            h = self.cross_section_params.get("height", 2 * self.radius)
            return w * h
        elif self.cross_section == CrossSection.ELLIPTICAL:
            b = self.cross_section_params.get("semi_minor", self.radius * 0.5)
            return np.pi * self.radius * b
        elif self.cross_section == CrossSection.HOLLOW_CIRCULAR:
            r_inner = self.cross_section_params.get("inner_radius", self.radius * 0.7)
            return np.pi * (self.radius**2 - r_inner**2)
        else:
            return np.pi * self.radius**2

    @property
    def second_moment_area(self) -> Tuple[float, float]:
        """Centroidal (I_y, I_z) for circular, rectangular, elliptical or hollow sections.

        The rectangular width and elliptical radius are along the local y
        axis; height and semi_minor along the local z axis. These are geometric
        section moments, not a noncircular Saint-Venant torsion constant.
        """
        def positive(value, label, *, zero_ok=False):
            if (isinstance(value, (bool, np.bool_)) or
                    not isinstance(value, (int,float,np.integer,np.floating)) or
                    not np.isfinite(value) or value < 0 or (not zero_ok and value == 0)):
                raise ValueError(f"{label} must be a finite {'nonnegative' if zero_ok else 'positive'} real scalar")
            # Avoid overflow in narrow storage arithmetic without narrowing longdouble.
            return np.asarray(value, dtype=np.result_type(np.float64, type(value)))[()]
        r = positive(self.radius, "radius")
        if self.cross_section == CrossSection.CIRCULAR:
            Iy = Iz = np.pi * r**4 / 4.0
        elif self.cross_section == CrossSection.RECTANGULAR:
            w = positive(self.cross_section_params.get("width", 2*r), "width")
            h = positive(self.cross_section_params.get("height", 2*r), "height")
            Iy, Iz = w*h**3/12.0, h*w**3/12.0
        elif self.cross_section == CrossSection.ELLIPTICAL:
            b = positive(self.cross_section_params.get("semi_minor", r*.5), "semi_minor")
            Iy, Iz = np.pi*r*b**3/4.0, np.pi*r**3*b/4.0
        elif self.cross_section == CrossSection.HOLLOW_CIRCULAR:
            inner = positive(self.cross_section_params.get("inner_radius", r*.7),
                             "inner_radius", zero_ok=True)
            if inner >= r:
                raise ValueError("inner_radius must be smaller than radius")
            # Factored difference retains thin-wall information.
            Iy = Iz = (np.pi/4.0)*(r-inner)*(r+inner)*(r*r+inner*inner)
        else:
            raise NotImplementedError("second moment is not defined for this cross-section")
        if not np.isfinite(Iy) or not np.isfinite(Iz) or Iy <= 0 or Iz <= 0:
            raise ValueError("section moments are not representable and positive")
        return Iy, Iz

    @property
    def polar_moment(self) -> float:
        """Polar moment of area J."""
        Iy, Iz = self.second_moment_area
        return Iy + Iz

    def resample(self, num_points: int) -> "Fiber":
        """Sample the centerline cubic spline at num_points locations.

        The spline is parameterized by vertex index, not arc length, so
        the output need not preserve the original polyline length.
        """
        from scipy.interpolate import CubicSpline

        old_s = np.linspace(0, 1, len(self.centerline))
        new_s = np.linspace(0, 1, num_points)
        cs_x = CubicSpline(old_s, self.centerline[:, 0])
        cs_y = CubicSpline(old_s, self.centerline[:, 1])
        cs_z = CubicSpline(old_s, self.centerline[:, 2])
        new_centerline = np.column_stack([cs_x(new_s), cs_y(new_s), cs_z(new_s)])
        new_fiber = Fiber(
            centerline=new_centerline,
            radius=self.radius,
            material=deepcopy(self.material),
            cross_section=self.cross_section,
            cross_section_params=deepcopy(self.cross_section_params),
            fiber_id=self.fiber_id,
            segments=num_points - 1,
        )
        return new_fiber

    def local_tangents(self) -> np.ndarray:
        """Compute tangent vectors at each centerline point."""
        tangents = np.gradient(self.centerline, axis=0)
        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return tangents / norms

    def local_normals(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute normal and binormal vectors along the fiber."""
        tangents = self.local_tangents()
        n = len(tangents)
        normals = np.zeros_like(tangents)
        binormals = np.zeros_like(tangents)
        
        t0 = tangents[0]
        if abs(t0[0]) < 0.9:
            ref = np.array([1.0, 0.0, 0.0])
        else:
            ref = np.array([0.0, 1.0, 0.0])
        
        n0 = np.cross(t0, ref)
        n0 /= np.linalg.norm(n0)
        normals[0] = n0
        binormals[0] = np.cross(t0, n0)
        
        for i in range(1, n):
            n_i = np.cross(tangents[i], binormals[i - 1])
            norm = np.linalg.norm(n_i)
            if norm < 1e-12:
                normals[i] = normals[i - 1]
            else:
                normals[i] = n_i / norm
            binormals[i] = np.cross(tangents[i], normals[i])
        
        return normals, binormals

    def curvature(self) -> np.ndarray:
        """Discrete three-point circumcircle curvature at centerline samples.

        Interior values use neighboring physical chords; endpoints use the
        nearest interior estimate. It is exact for nonuniform samples of a
        circular arc, but cannot infer unsampled continuous curvature.
        Coincident consecutive samples or exactly reversing chords have no
        unique local curvature and are rejected.
        """
        if _centerline_has_mask(self.centerline):
            raise ValueError("centerline must not contain masked coordinates")
        pts = np.asarray(self.centerline, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3 or not len(pts) or not np.isfinite(pts).all():
            raise ValueError("curvature requires finite 3D sample rows")
        kappa = np.zeros(len(pts))
        if len(pts) == 1:
            return kappa
        chords = np.diff(pts, axis=0)
        lengths = np.linalg.norm(chords, axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise ValueError("curvature requires distinct adjacent samples")
        if len(pts) == 2:
            return kappa
        chord2 = np.linalg.norm(pts[2:]-pts[:-2], axis=1)
        left = chords[:-1]/lengths[:-1,None]
        right = chords[1:]/lengths[1:,None]
        sin = np.linalg.norm(np.cross(left,right), axis=1)
        # A reversing collinear centerline is a cusp, not a zero-curvature line.
        if np.any((sin == 0) & (np.sum(left*right,axis=1) < 0)) or np.any(chord2 <= 0):
            raise ValueError("curvature is undefined at reversing chords")
        kappa[1:-1] = 2*sin/chord2
        if not np.isfinite(kappa).all():
            raise ValueError("curvature is not representable")
        kappa[0], kappa[-1] = kappa[1], kappa[-2]
        return kappa

    def tortuosity(self) -> float:
        """Dimensionless ratio of polyline length to end-to-end distance.

        A nonzero closed path has infinite tortuosity. A zero-length path
        has no defined ratio. Normalize by the represented chord scale
        before evaluating norms so a unit change does not create a loop.
        """
        if _centerline_has_mask(self.centerline):
            raise ValueError("tortuosity requires unmasked coordinates")
        points = np.asarray(self.centerline, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
                or not np.isfinite(points).all()):
            raise ValueError("tortuosity requires at least two finite 3D samples")
        with np.errstate(over="ignore", invalid="ignore"):
            chords = np.diff(points, axis=0)
            end = points[-1] - points[0]
        if not np.isfinite(chords).all() or not np.isfinite(end).all():
            raise ValueError("tortuosity chord is not representable")
        scale = np.max(np.abs(chords))
        if scale == 0:
            raise ValueError("tortuosity is undefined for a zero-length path")
        if not np.any(end):
            return float("inf")
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            length = np.sum(np.hypot.reduce(chords / scale, axis=1))
            end_distance = np.hypot.reduce(end / scale)
            ratio = length / end_distance
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("finite tortuosity is not representable")
        return float(ratio)

    def bounding_box(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (min_corner, max_corner) of the bounding box."""
        return self.centerline.min(axis=0), self.centerline.max(axis=0)

    def translate(self, offset: np.ndarray) -> "Fiber":
        """Translate fiber by offset vector. Returns new Fiber."""
        new_cl = self.centerline + np.asarray(offset)
        return Fiber(
            centerline=new_cl, radius=self.radius, material=deepcopy(self.material),
            cross_section=self.cross_section,
            cross_section_params=deepcopy(self.cross_section_params),
            fiber_id=self.fiber_id, segments=self.segments,
        )

    def rotate(self, rotation_matrix: np.ndarray, origin: Optional[np.ndarray] = None) -> "Fiber":
        """Rotate fiber around origin. Returns new Fiber."""
        R = np.asarray(rotation_matrix)
        o = np.asarray(origin) if origin is not None else np.zeros(3)
        centered = self.centerline - o
        new_cl = (R @ centered.T).T + o
        return Fiber(
            centerline=new_cl, radius=self.radius, material=deepcopy(self.material),
            cross_section=self.cross_section,
            cross_section_params=deepcopy(self.cross_section_params),
            fiber_id=self.fiber_id, segments=self.segments,
        )

    def copy(self, new_id=None):
        """Return a detached deep copy, preserving all stored fields."""
        from .copy_utils import copy_fiber
        return copy_fiber(self, new_id)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize fiber to dictionary."""
        return {
            "fiber_id": self.fiber_id,
            "centerline": self.centerline.tolist(),
            "radius": self.radius,
            "material": self.material.to_dict(),
            "cross_section": self.cross_section.value,
            "cross_section_params": self.cross_section_params,
            "segments": self.segments,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Fiber":
        """Create Fiber from dictionary."""
        return cls(
            fiber_id=data["fiber_id"],
            centerline=data["centerline"],
            radius=data["radius"],
            material=Material.from_dict(data["material"]),
            cross_section=CrossSection(data["cross_section"]),
            cross_section_params=data.get("cross_section_params", {}),
            segments=data.get("segments", 20),
        )

    def __repr__(self) -> str:
        return (
            f"Fiber(id={self.fiber_id}, L={self.length:.3f}, r={self.radius:.3f}, "
            f"pts={self.num_points}, mat='{self.material.name}')"
        )

    @classmethod
    def straight(cls, start: np.ndarray, end: np.ndarray, radius: float = 1.0,
                 material: Optional[Material] = None, segments: int = 20,
                 fiber_id: int = 0) -> "Fiber":
        """Create a straight fiber between two points."""
        start = _as_centerline_float64(start)
        end = _as_centerline_float64(end)
        centerline = np.linspace(start, end, segments + 1)
        return cls(
            centerline=centerline, radius=radius,
            material=material or Material(),
            segments=segments, fiber_id=fiber_id,
        )

    @classmethod
    def helical(cls, axis_direction: np.ndarray, center: np.ndarray,
                helix_radius: float, pitch: float, num_turns: float,
                fiber_radius: float = 0.1, material: Optional[Material] = None,
                segments_per_turn: int = 50, fiber_id: int = 0) -> "Fiber":
        """Create a helical (chiral) fiber.
        
        Parameters
        ----------
        axis_direction : array-like
            Direction of the helix axis.
        center : array-like
            Center point at the start of the helix.
        helix_radius : float
            Radius of the helix from axis.
        pitch : float
            Distance along axis per full turn.
        num_turns : float
            Number of turns.
        fiber_radius : float
            Cross-section radius of the fiber.
        """
        axis = np.asarray(axis_direction, dtype=np.float64)
        axis = axis / np.linalg.norm(axis)
        center = np.asarray(center, dtype=np.float64)
        
        if abs(axis[0]) < 0.9:
            ref = np.array([1.0, 0.0, 0.0])
        else:
            ref = np.array([0.0, 1.0, 0.0])
        u = np.cross(axis, ref)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        
        n_pts = int(num_turns * segments_per_turn) + 1
        t = np.linspace(0, num_turns * 2 * np.pi, n_pts)
        
        points = np.outer(t / (2 * np.pi) * pitch, axis)
        points += helix_radius * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v))
        points += center
        
        return cls(
            centerline=points, radius=fiber_radius,
            material=material or Material(),
            segments=n_pts - 1, fiber_id=fiber_id,
        )

    @classmethod
    def bezier(cls, control_points: np.ndarray, radius: float = 1.0,
               material: Optional[Material] = None, num_points: int = 50,
               fiber_id: int = 0) -> "Fiber":
        """Create a fiber following a Bezier curve.
        
        Parameters
        ----------
        control_points : np.ndarray
            Mx3 array of control points.
        num_points : int
            Number of points in the discretized curve.
        """
        from scipy.special import comb
        cp = np.asarray(control_points, dtype=np.float64)
        n = len(cp) - 1
        t = np.linspace(0, 1, num_points)
        
        points = np.zeros((num_points, 3))
        for i in range(n + 1):
            b = comb(n, i) * (t**i) * ((1 - t)**(n - i))
            points += np.outer(b, cp[i])
        
        return cls(
            centerline=points, radius=radius,
            material=material or Material(),
            segments=num_points - 1, fiber_id=fiber_id,
        )

    @classmethod
    def sine_wave(cls, start: np.ndarray, end: np.ndarray, amplitude: float,
                  num_waves: float, radius: float = 1.0,
                  material: Optional[Material] = None, num_points: int = 100,
                  fiber_id: int = 0) -> "Fiber":
        """Create a sinusoidal wavy fiber between two points."""
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)
        direction = end - start
        length = np.linalg.norm(direction)
        axis = direction / length
        
        if abs(axis[0]) < 0.9:
            perp = np.cross(axis, np.array([1.0, 0.0, 0.0]))
        else:
            perp = np.cross(axis, np.array([0.0, 1.0, 0.0]))
        perp /= np.linalg.norm(perp)
        
        t = np.linspace(0, 1, num_points)
        points = np.outer(1 - t, start) + np.outer(t, end)
        points += amplitude * np.sin(2 * np.pi * num_waves * t)[:, None] * perp[None, :]
        
        return cls(
            centerline=points, radius=radius,
            material=material or Material(),
            segments=num_points - 1, fiber_id=fiber_id,
        )
