"""
Periodic boundary conditions for fiber networks.

Implements minimum image convention and periodic wrapping
for infinite/repeating fiber network structures.
"""

import numpy as np
from typing import Optional, Tuple, List
from copy import deepcopy

from fibernet.core.network import FiberNetwork
from fibernet.core.fiber import Fiber


class PeriodicBox:
    """Orthorhombic periodic simulation box.
    
    Parameters
    ----------
    box_size : array-like
        Box dimensions [Lx, Ly, Lz].
    origin : array-like, optional
        Box origin. Defaults to [0, 0, 0].
    """
    
    def __init__(self, box_size, origin=None):
        self.box_size = np.asarray(box_size, dtype=float)
        self.origin = np.asarray(origin, dtype=float) if origin is not None else np.zeros(3)
    
    def wrap_point(self, point: np.ndarray) -> np.ndarray:
        """Wrap a point into the periodic box."""
        rel = np.asarray(point, dtype=float) - self.origin
        wrapped = np.copy(rel)
        for d in range(len(self.box_size)):
            if self.box_size[d] > 0.0:
                wrapped[d] = rel[d] % self.box_size[d]
        return wrapped + self.origin
    
    def wrap_points(self, points: np.ndarray) -> np.ndarray:
        """Wrap multiple points into the periodic box."""
        rel = np.asarray(points, dtype=float) - self.origin
        wrapped = np.copy(rel)
        for d in range(len(self.box_size)):
            if self.box_size[d] > 0.0:
                wrapped[:, d] = rel[:, d] % self.box_size[d]
        return wrapped + self.origin
    
    def minimum_image(self, r: np.ndarray) -> np.ndarray:
        """Apply minimum image convention to displacement vector."""
        r = np.asarray(r, dtype=float)
        result = np.copy(r)
        for d in range(len(self.box_size)):
            if self.box_size[d] > 0.0:
                result[d] -= self.box_size[d] * np.round(r[d] / self.box_size[d])
        return result
    
    def distance(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """Compute minimum-image distance between two points."""
        dr = self.minimum_image(np.asarray(p2, dtype=float) - np.asarray(p1, dtype=float))
        distance = float(np.hypot.reduce(dr))
        if not np.isfinite(distance):
            raise ValueError("periodic distance is not representable")
        return distance
    
    def distance_matrix(self, points: np.ndarray) -> np.ndarray:
        """Compute pairwise minimum-image distance matrix."""
        n = len(points)
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = self.distance(points[i], points[j])
                D[i, j] = d
                D[j, i] = d
        return D
    
    def nearest_image(self, point: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Find the nearest periodic image of point to target."""
        dr = np.asarray(point) - np.asarray(target)
        dr_mic = self.minimum_image(dr)
        return np.asarray(target) + dr_mic
    
    def volume(self) -> float:
        """Box volume. For 2D networks, returns area instead."""
        # Only a genuinely zero dimension denotes an inactive axis.
        if not np.isfinite(self.box_size).all() or np.any(self.box_size < 0):
            raise ValueError("periodic box dimensions must be finite and nonnegative")
        valid_dims = self.box_size[self.box_size > 0.0]
        if len(valid_dims) == 0:
            raise ValueError("periodic box requires a positive active dimension")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            volume = float(np.prod(valid_dims))
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError("periodic box measure is not representable")
        return volume
    
    def wrap_network(self, network: FiberNetwork) -> FiberNetwork:
        """Wrap only fibers and their recorded junctions by whole translations.

        A FiberNetwork does not encode periodic image shifts on individual
        segments. A fiber crossing a box face or a junction joining fibers
        with different image translations therefore cannot be represented
        by this compatibility API without changing length or connectivity.
        Use an explicit StructureGraph periodic cell/image-shift model.
        """
        if (self.box_size.shape != (3,) or self.origin.shape != (3,)
                or not np.isfinite(self.box_size).all() or not np.isfinite(self.origin).all()
                or np.any(self.box_size < 0)):
            raise ValueError("periodic box and origin require finite three-dimensional coordinates")
        active = self.box_size > 0.0
        if not np.any(active):
            raise ValueError("periodic box requires a positive active dimension")
        translations = []
        for fiber in network.fibers:
            pts = np.asarray(fiber.centerline, dtype=float)
            if pts.ndim != 2 or pts.shape[1] != 3 or not len(pts) or not np.isfinite(pts).all():
                raise ValueError("fiber centerline must contain finite 3D sample rows")
            # Integer image on each active axis. Refuse any internal image
            # change instead of assigning an artificial endpoint chord.
            images = np.floor((pts[:, active] - self.origin[active])/self.box_size[active])
            if not np.isfinite(images).all() or np.any(images != images[0]):
                raise NotImplementedError("fiber crosses a periodic face; use explicit periodic image shifts")
            shift = np.zeros(3)
            shift[active] = -images[0] * self.box_size[active]
            if not np.isfinite(shift).all():
                raise ValueError("nonfinite periodic image translation")
            translated = pts + shift
            # Large absolute coordinates may erase small segment lengths.
            # Check actual binary64 differences relative to their own scale.
            delta = np.diff(pts, axis=0)
            after = np.diff(translated, axis=0)
            if not np.isfinite(translated).all() or not np.allclose(after, delta, rtol=1e-10, atol=0):
                raise ValueError("periodic translation cannot preserve represented fiber geometry")
            translations.append(shift)

        for link in network.crosslinks:
            if (not 0 <= link.fiber_i < len(translations)
                    or not 0 <= link.fiber_j < len(translations)):
                raise ValueError("crosslink references invalid fiber index")
            if not np.array_equal(translations[link.fiber_i], translations[link.fiber_j]):
                raise NotImplementedError("junction spans multiple periodic images; use explicit periodic image shifts")
            pos = np.asarray(link.position, dtype=float)
            if pos.shape != (3,) or not np.isfinite(pos).all():
                raise ValueError("crosslink position must be finite 3D")
            image = np.floor((pos[active]-self.origin[active])/self.box_size[active])
            if not np.array_equal(-image*self.box_size[active], translations[link.fiber_i][active]):
                raise NotImplementedError("junction position lies in another periodic image")

        result = deepcopy(network)
        # deepcopy preserves aliases in the legacy record lists. Read from
        # the untouched source for every slot, not a previously shifted copy.
        for original, fiber, shift in zip(network.fibers, result.fibers, translations):
            fiber.centerline = np.asarray(original.centerline, dtype=float) + shift
        for original, link in zip(network.crosslinks, result.crosslinks):
            link.position = np.asarray(original.position, dtype=float) + translations[original.fiber_i]
        result.metadata['periodic'] = True
        result.metadata['box'] = self.box_size.tolist()
        result.metadata['origin'] = self.origin.tolist()
        return result

    def replicate(self, network: FiberNetwork, repeats: Tuple[int, int, int] = (1, 1, 1)) -> FiberNetwork:
        """Return the safe one-cell wrap; legacy multi-cell welding is unsupported.

        Automatic geometric crosslinking during replication cannot preserve
        prescribed contacts or image ownership. Construct a validated
        StructureGraph cell and use explicit periodic images or native tiling.
        """
        if (not isinstance(repeats, (list, tuple)) or len(repeats) != 3
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
                       or v <= 0 for v in repeats)):
            raise ValueError("repeats must contain three positive integer counts")
        if tuple(repeats) != (1, 1, 1):
            raise NotImplementedError("legacy periodic replication has no validated junction mapping; "
                                      "use explicit StructureGraph periodic images or native tiling")
        return self.wrap_network(network)


def apply_pbc(
    network: FiberNetwork,
    box_size=None,
    origin=None,
) -> Tuple[FiberNetwork, PeriodicBox]:
    """Apply periodic boundary conditions to a fiber network.
    
    Parameters
    ----------
    network : FiberNetwork
        Input network.
    box_size : array-like, optional
        Box size. Defaults to network bounding box.
    origin : array-like, optional
        Box origin. Defaults to bounding box minimum.
    
    Returns
    -------
    network : FiberNetwork
        Wrapped network.
    box : PeriodicBox
        Periodic box object.
    """
    if box_size is None:
        bb_min, bb_max = network.bounding_box()
        box_size = bb_max - bb_min
        origin = bb_min
    
    box = PeriodicBox(box_size, origin)
    wrapped = box.wrap_network(network)
    return wrapped, box


def pbc_distance(
    p1: np.ndarray,
    p2: np.ndarray,
    box: PeriodicBox,
) -> float:
    """Compute distance between two points with PBC."""
    return box.distance(p1, p2)


def compute_rdf(
    network: FiberNetwork,
    box: PeriodicBox,
    r_max: float = None,
    num_bins: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute radial distribution function with PBC.
    
    Parameters
    ----------
    network : FiberNetwork
        Fiber network.
    box : PeriodicBox
        Periodic box.
    r_max : float, optional
        Maximum distance. Defaults to half box length.
    num_bins : int
        Number of histogram bins.
    
    Returns
    -------
    r : np.ndarray
        Distance values.
    g : np.ndarray
        g(r) values.
    """
    if r_max is None:
        r_max = min(box.box_size) / 2
    
    # Collect all node positions
    positions = []
    for fiber in network.fibers:
        for pt in fiber.centerline:
            positions.append(pt)
    
    if len(positions) < 2:
        return np.linspace(0, r_max, num_bins), np.zeros(num_bins)
    
    positions = np.array(positions)
    n = len(positions)
    
    # Compute pairwise distances
    distances = []
    for i in range(n):
        for j in range(i + 1, n):
            d = box.distance(positions[i], positions[j])
            if d < r_max:
                distances.append(d)
    
    if not distances:
        return np.linspace(0, r_max, num_bins), np.zeros(num_bins)
    
    # Histogram
    r_edges = np.linspace(0, r_max, num_bins + 1)
    hist, _ = np.histogram(distances, bins=r_edges)
    
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    dr = r_edges[1] - r_edges[0]
    
    # Normalize by ideal gas
    rho = n / box.volume()
    dim = network.dimension
    
    if dim == 2:
        ideal = 2 * np.pi * r_centers * dr * rho
    else:
        ideal = 4 * np.pi * r_centers**2 * dr * rho
    
    ideal[ideal < 1e-15] = 1e-15
    g = hist / (n * ideal)
    
    return r_centers, g
