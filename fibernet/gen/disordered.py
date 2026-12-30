"""
Disordered fiber network generators.

Generates random/disordered fiber networks with geometric crosslink candidates.
In 3D, radius-based segment proximity is a modeling rule, not proof of
physical contact or bonding.

Available generators:
- random_2d: Random straight fibers in 2D
- random_3d: Random straight fibers in 3D (with intersection detection)
- random_walk: Random walk fibers
- oriented_2d: Oriented random fibers in 2D
- oriented_3d: Oriented random fibers in 3D (with intersection detection)
- electrospun: Electrospun-like random deposition
- voronoi_2d: Voronoi tessellation edges
- voronoi_3d: 3D Voronoi tessellation edges
"""

import numpy as np
from typing import Optional, Tuple, List, Dict
from fibernet.core.fiber import Fiber
from fibernet.core.network import FiberNetwork, Crosslink
from fibernet.core.material import Material
from fibernet.gen._input_contract import nonnegative_count, positive_real
from fibernet.utils.geometry import segment_distance


def _compute_percolation_box_2d(num_fibers, fiber_length, threshold_factor=2.0):
    """Compute box size for 2D percolation.
    
    Percolation threshold for 2D sticks: ρ_c * L² ≈ 5.71
    We target threshold_factor × threshold for reliable connectivity.
    """
    target = 5.71 * threshold_factor
    # ρ * L² > target → A = N * L² / target
    area = num_fibers * fiber_length**2 / target
    box = np.sqrt(area)
    return max(box, fiber_length * 2)


def _compute_percolation_box_3d(num_fibers, fiber_length, threshold_factor=2.0):
    """Compute box size for 3D percolation.
    
    Percolation threshold for 3D sticks: ρ_c * L³ ≈ 2.53
    We target threshold_factor × threshold.
    """
    target = 2.53 * threshold_factor
    volume = num_fibers * fiber_length**3 / target
    box = volume ** (1/3)
    return max(box, fiber_length * 2)


def _count_components(net):
    """Count connected components in a FiberNetwork."""
    from collections import defaultdict
    adj = defaultdict(set)
    for cl in net.crosslinks:
        adj[cl.fiber_i].add(cl.fiber_j)
        adj[cl.fiber_j].add(cl.fiber_i)
    
    visited = set()
    n_comp = 0
    for s in range(net.num_fibers):
        if s not in visited:
            n_comp += 1
            q = [s]
            while q:
                n = q.pop(0)
                if n in visited: continue
                visited.add(n)
                q.extend(adj[n] - visited)
    
    return n_comp


def _ensure_connected(net, max_gap_factor=3.0, *, rng=None):
    """Ensure network is connected, bridging components if needed."""
    n_comp = _count_components(net)
    if n_comp > 1:
        max_gap = max_gap_factor * net.mean_fiber_length if net.mean_fiber_length > 0 else 50.0
        if rng is None:
            net.connect_components(max_gap=max_gap)
        else:
            net._connect_components(max_gap=max_gap, rng=rng)
    return net



def _segment_min_distance_3d(p1, p2, p3, p4):
    """Minimum distance between two 3D line segments (p1-p2 and p3-p4).
    
    Returns (min_dist, t1, t2) where t1, t2 are parametric positions
    on segments 1 and 2 respectively (0 to 1).
    """
    # The shared geometry kernel normalizes relative lengths before testing
    # degeneracy or near parallelism (no dimensional absolute epsilon).
    d1, d2 = p2 - p1, p4 - p3
    dist, closest1, closest2 = segment_distance(p1, p2, p3, p4)

    def parameter(point, origin, span):
        k = np.argmax(np.abs(span))
        return float(np.clip((point[k] - origin[k]) / span[k], 0., 1.)) if span[k] else 0.

    return dist, parameter(closest1, p1, d1), parameter(closest2, p3, d2)


def _detect_intersections_3d(fibers, threshold_factor=2.0):
    """Detect segment proximity using the existing radius-based rule.

    Preserve same-cell results, then search same and adjacent midpoint cells
    for previously unlinked pairs, adding at most one closest candidate per
    pair. Cell size bounds the maximum midpoint separation of all possible
    threshold contacts along any coordinate. Proximity is a modeling rule,
    not proof of physical contact or bonding. Dense cells can have quadratic
    candidate counts; the number of records per pair may depend on grouping.
    Returns (fiber_i, fiber_j, param_i, param_j, midpoint) records.
    """
    from collections import defaultdict
    
    crosslinks = []
    n = len(fibers)
    
    # Build spatial hash grid
    # Use cell size based on typical fiber length
    if n == 0:
        return crosslinks
    
    # Estimate cell size from fiber lengths
    avg_length = np.mean([f.length for f in fibers])
    # A contacting pair has midpoint separation along every axis bounded
    # by half the sum of the segment spans plus its contact threshold.
    # This bound removes the fixed length-unit floor and prevents contacts
    # falling more than one cell apart (including highly unequal lengths).
    max_span = max(float(np.max(np.abs(np.diff(f.centerline, axis=0))))
                   if f.num_points > 1 else 0. for f in fibers)
    max_threshold = 2. * max(f.radius for f in fibers) * threshold_factor
    cell_size = max(avg_length / 2, max_span + max_threshold)
    if not np.isfinite(cell_size):
        raise ValueError("3D proximity grid requires finite lengths and thresholds")
    if cell_size <= 0.:
        # There are no positive-distance-threshold pairs in this degenerate case.
        return crosslinks
    
    # Map segments to grid cells
    grid = defaultdict(list)  # cell_key -> [(fiber_idx, seg_idx)]
    
    for i, fiber in enumerate(fibers):
        for si in range(fiber.num_points - 1):
            p1 = fiber.centerline[si]
            p2 = fiber.centerline[si + 1]
            # Use midpoint for cell assignment
            mid = (p1 + p2) / 2
            cell_key = (int(mid[0] / cell_size), int(mid[1] / cell_size), int(mid[2] / cell_size))
            grid[cell_key].append((i, si))
    
    # Check pairs within nearby cells
    checked_pairs = set()
    
    for cell_key, segments in grid.items():
        # Check all segments in this cell
        for idx1 in range(len(segments)):
            i1, si1 = segments[idx1]
            for idx2 in range(idx1 + 1, len(segments)):
                i2, si2 = segments[idx2]
                
                # Skip same fiber
                if i1 == i2:
                    continue
                
                # Skip already checked pair
                pair_key = (i1, i2) if i1 < i2 else (i2, i1)
                if pair_key in checked_pairs:
                    continue
                
                fi = fibers[i1]
                fj = fibers[i2]
                
                p1 = fi.centerline[si1]
                p2 = fi.centerline[si1 + 1]
                p3 = fj.centerline[si2]
                p4 = fj.centerline[si2 + 1]
                
                dist, t1, t2 = _segment_min_distance_3d(p1, p2, p3, p4)
                
                # Check if close enough
                threshold = (fi.radius + fj.radius) * threshold_factor
                if dist < threshold:
                    param_i = (si1 + t1) / (fi.num_points - 1)
                    param_j = (si2 + t2) / (fj.num_points - 1)
                    
                    closest1 = p1 + t1 * (p2 - p1)
                    closest2 = p3 + t2 * (p4 - p3)
                    pos = (closest1 + closest2) / 2
                    
                    crosslinks.append((i1, i2, param_i, param_j, pos))
        
        # Mark pair as checked after processing this cell
        for idx1 in range(len(segments)):
            i1, _ = segments[idx1]
            for idx2 in range(idx1 + 1, len(segments)):
                i2, _ = segments[idx2]
                if i1 != i2:
                    pair_key = (i1, i2) if i1 < i2 else (i2, i1)
                    checked_pairs.add(pair_key)
    
    # Midpoints in neighboring cells may be close even though the existing
    # same-cell pass never compared them. Revisit same-cell candidates too:
    # the legacy pair-level cache can suppress a later contact in another cell.
    from itertools import product

    linked = {(i, j) if i < j else (j, i) for i, j, _, _, _ in crosslinks}
    bounds = {}
    for members in grid.values():
        for i, si in members:
            p, q = fibers[i].centerline[si:si + 2]
            bounds[(i, si)] = (np.minimum(p, q), np.maximum(p, q))
    best = {}
    for cell in sorted(grid):
        current = grid[cell]
        for offset in product((-1, 0, 1), repeat=3):
            neighbor = tuple(cell[d] + offset[d] for d in range(3))
            if neighbor < cell or neighbor not in grid:
                continue
            others = grid[neighbor]
            for index, (i, si) in enumerate(current):
                start = index + 1 if neighbor == cell else 0
                for other_index in range(start, len(others)):
                    j, sj = others[other_index]
                    if i == j:
                        continue
                    pair = (i, j) if i < j else (j, i)
                    if pair in linked or (pair in best and best[pair][0] == 0):
                        continue
                    fi, fj = fibers[i], fibers[j]
                    threshold = (fi.radius + fj.radius) * threshold_factor
                    if not threshold > 0:
                        continue
                    low_i, high_i = bounds[(i, si)]
                    low_j, high_j = bounds[(j, sj)]
                    if (low_i[0] > high_j[0] + threshold or low_j[0] > high_i[0] + threshold
                            or low_i[1] > high_j[1] + threshold or low_j[1] > high_i[1] + threshold
                            or low_i[2] > high_j[2] + threshold or low_j[2] > high_i[2] + threshold):
                        continue
                    p, q = fi.centerline[si:si + 2]
                    a, b = fj.centerline[sj:sj + 2]
                    distance, t, u = _segment_min_distance_3d(p, q, a, b)
                    if distance < threshold and (pair not in best or distance < best[pair][0]):
                        point = ((p + t * (q - p)) + (a + u * (b - a))) / 2
                        pi = (si + t) / (fi.num_points - 1)
                        pj = (sj + u) / (fj.num_points - 1)
                        best[pair] = ((distance, pi, pj, point) if i < j
                                      else (distance, pj, pi, point))
    for (i, j), (_, pi, pj, point) in sorted(best.items()):
        crosslinks.append((i, j, pi, pj, point))
    return crosslinks


def random_straight_2d(
    num_fibers: int = 100,
    fiber_length: float = 10.0,
    box_size: Optional[float] = None,
    radius: float = 0.1,
    material: Optional[Material] = None,
    seed: Optional[int] = None,
    ensure_connected: bool = True,
    **kwargs,
) -> FiberNetwork:
    """Generate random straight fibers in 2D with crosslinks at intersections.
    
    Parameters
    ----------
    num_fibers : int
        Number of fibers.
    fiber_length : float
        Length of each fiber.
    box_size : float
        Size of the square domain.
    radius : float
        Fiber radius.

    Count accepts Python and NumPy integers, excluding booleans and negatives;
    zero returns an empty network. Length, radius and effective box extents
    must be finite positive real scalars. A one-item box sequence uses the
    same extent on both axes; an empty sequence retains the 50-unit default.
    """
    if kwargs:
        raise TypeError("random_straight_2d does not support keyword options: "
                        + ", ".join(sorted(kwargs)))
    nonnegative_count(num_fibers, "num_fibers")
    positive_real(fiber_length, "fiber_length")
    positive_real(radius, "radius")
    
    # Auto-compute box_size for percolation if not specified
    if box_size is None:
        try:
            bx = by = _compute_percolation_box_2d(num_fibers, fiber_length)
        except (OverflowError, ValueError) as exc:
            raise ValueError("automatic box_size must be finite and positive") from exc
    elif isinstance(box_size, (list, tuple, np.ndarray)):
        try:
            bx = box_size[0] if len(box_size) > 0 else 50.0
            by = box_size[1] if len(box_size) > 1 else bx
        except TypeError as exc:
            raise ValueError("box_size must be a positive scalar or a sequence of extents") from exc
    else:
        positive_real(box_size, "box_size")
        bx = by = float(box_size)

    positive_real(bx, "box_size[0]")
    positive_real(by, "box_size[1]")
    mat = material or Material(name="random_2d")
    rng = np.random.RandomState(seed)
    
    net = FiberNetwork(
        dimension=2,
        box_size=np.array([bx, by, 0.0]),
        metadata={"generator": "random_2d", "num_fibers": num_fibers},
    )
    
    # Generate random fibers
    fibers = []
    for i in range(num_fibers):
        # Random center
        cx = rng.uniform(0, bx)
        cy = rng.uniform(0, by)
        # Random angle
        angle = rng.uniform(0, 2 * np.pi)
        
        # Fiber endpoints
        dx = fiber_length / 2 * np.cos(angle)
        dy = fiber_length / 2 * np.sin(angle)
        
        start = np.array([cx - dx, cy - dy, 0.0])
        end = np.array([cx + dx, cy + dy, 0.0])
        
        fiber = Fiber.straight(start, end, radius=radius, material=mat, fiber_id=i)
        net.add_fiber(fiber)
        fibers.append(fiber)
    
    # Keep at most one row of the all-pairs search in memory.
    if len(fibers) > 1:
        starts = np.array([fiber.centerline[0] for fiber in fibers])
        directions = np.array([fiber.centerline[-1] for fiber in fibers]) - starts
        for i, (p1, d1) in enumerate(zip(starts[:-1], directions[:-1])):
            d2 = directions[i + 1:]
            cross = d1[0] * d2[:, 1] - d1[1] * d2[:, 0]
            candidates = np.flatnonzero(~(np.abs(cross) < 1e-10))
            if candidates.size == 0:
                continue

            js = i + 1 + candidates
            d2 = d2[candidates]
            cross = cross[candidates]
            dp = starts[js] - p1
            t = (dp[:, 0] * d2[:, 1] - dp[:, 1] * d2[:, 0]) / cross
            u = (dp[:, 0] * d1[1] - dp[:, 1] * d1[0]) / cross
            hits = np.flatnonzero((0 <= t) & (t <= 1) & (0 <= u) & (u <= 1))
            for hit in hits:
                net.add_crosslink(Crosslink(
                    fiber_i=i, fiber_j=int(js[hit]),
                    param_i=t[hit], param_j=u[hit],
                    position=p1 + t[hit] * d1,
                    crosslink_type="welded",
                ))

    if ensure_connected:
        _ensure_connected(net, rng=rng)
    
    return net


def random_straight_3d(
    num_fibers: int = 100,
    fiber_length: float = 10.0,
    box_size: Optional[float] = None,
    radius: float = 0.5,
    material: Optional[Material] = None,
    seed: Optional[int] = None,
    threshold_factor: float = 2.0,
    ensure_connected: bool = True,
    **kwargs,
) -> FiberNetwork:
    """Generate random straight fibers in 3D with geometric intersection detection.
    
    Uses segment distance to find nearby fibers and places each detected
    link at the midpoint of the two closest points on the candidate segments.
    This radius-based proximity rule is not proof of physical contact or
    bonding. Candidate search covers same and adjacent midpoint-grid cells;
    cell widths account for the largest segment span and contact threshold.
    ``ensure_connected`` may add separate bridging links; additional detected
    links can change which bridges are subsequently added.
    
    Parameters
    ----------
    num_fibers : int
        Number of fibers.
    fiber_length : float
        Length of each fiber.
    box_size : float
        Size of the cubic domain.
    radius : float
        Fiber radius.
    threshold_factor : float
        Crosslink threshold as multiple of sum of radii.
    """
    if kwargs:
        raise TypeError("random_straight_3d does not support keyword options: "
                        + ", ".join(sorted(kwargs)))
    mat = material or Material(name="random_3d")
    rng = np.random.RandomState(seed)
    
    # Auto-compute box_size for percolation if not specified
    if box_size is None:
        box_size = _compute_percolation_box_3d(num_fibers, fiber_length, threshold_factor)
    box_size = float(box_size)
    
    net = FiberNetwork(
        dimension=3,
        box_size=np.array([box_size, box_size, box_size]),
        metadata={"generator": "random_3d", "num_fibers": num_fibers},
    )
    
    # Generate random fibers
    fibers = []
    for i in range(num_fibers):
        # Random center
        center = rng.uniform(0, box_size, size=3)
        # Random direction (uniform on sphere)
        theta = rng.uniform(0, 2 * np.pi)
        phi = np.arccos(rng.uniform(-1, 1))
        direction = np.array([
            np.sin(phi) * np.cos(theta),
            np.sin(phi) * np.sin(theta),
            np.cos(phi),
        ])
        
        start = center - direction * fiber_length / 2
        end = center + direction * fiber_length / 2
        
        fiber = Fiber.straight(start, end, radius=radius, material=mat, fiber_id=i)
        net.add_fiber(fiber)
        fibers.append(fiber)
    
    # Detect 3D intersections using segment proximity
    intersections = _detect_intersections_3d(fibers, threshold_factor)
    
    for (fi, fj, pi, pj, pos) in intersections:
        net.add_crosslink(Crosslink(
            fiber_i=fi, fiber_j=fj,
            param_i=pi, param_j=pj,
            position=pos,
            crosslink_type="welded",
        ))
    
    if ensure_connected:
        _ensure_connected(net, max_gap_factor=threshold_factor, rng=rng)
    
    return net


def random_walk_fibers(
    num_fibers: int = 50,
    num_steps: int = 30,
    step_size: float = 1.0,
    box_size: Optional[float] = None,
    radius: float = 0.1,
    material: Optional[Material] = None,
    seed: Optional[int] = None,
    threshold_factor: float = 2.0,
    ensure_connected: bool = True,
    **kwargs,
) -> FiberNetwork:
    """Generate random walk fibers with intersection detection.
    
    Each fiber is a random walk in a cubic 3D box. Step endpoints are
    reflected into the box, including when a step crosses multiple walls.
    The centerline stores the start and one endpoint per step, not intermediate
    wall-contact points; its chords therefore do not represent the full
    reflected path length or every wall contact.
    Crosslinks use radius-based segment proximity in the same or adjacent
    midpoint-grid cells, not a proof of physical contact. Cell widths account
    for the largest segment span and contact threshold. Additional
    detected links can change subsequent ``ensure_connected`` bridging.
    """
    if kwargs:
        raise TypeError("random_walk_fibers does not support keyword options: "
                        + ", ".join(sorted(kwargs)))
    mat = material or Material(name="random_walk")
    
    # Auto-compute box_size if not specified
    if box_size is None:
        # Estimate effective fiber length from random walk
        eff_length = step_size * np.sqrt(num_steps)
        box_size = max(_compute_percolation_box_3d(num_fibers, eff_length, threshold_factor), 
                       eff_length * 2)
    rng = np.random.RandomState(seed)
    
    net = FiberNetwork(
        dimension=3,
        box_size=np.array([box_size, box_size, box_size]),
        metadata={"generator": "random_walk", "num_fibers": num_fibers},
    )
    
    # Generate random walk fibers
    fibers = []
    for i in range(num_fibers):
        # Start position
        pos = rng.uniform(0, box_size, size=3)
        points = [pos.copy()]
        
        for _ in range(num_steps):
            # Random step
            direction = rng.randn(3)
            direction /= np.linalg.norm(direction) + 1e-12
            pos = pos + direction * step_size
            
            # Preserve the existing one-wall reflection exactly, then fold any
            # remaining overshoot for steps that cross more than one wall.
            for d in range(3):
                if pos[d] < 0:
                    pos[d] = -pos[d]
                elif pos[d] > box_size:
                    pos[d] = 2 * box_size - pos[d]
                if box_size > 0 and np.isfinite(pos[d]) and not 0 <= pos[d] <= box_size:
                    folded = pos[d] % (2 * box_size)
                    pos[d] = folded if folded <= box_size else 2 * box_size - folded
            
            points.append(pos.copy())
        
        centerline = np.array(points)
        fiber = Fiber(centerline=centerline, radius=radius, material=mat, fiber_id=i)
        net.add_fiber(fiber)
        fibers.append(fiber)
    
    # Detect intersections
    intersections = _detect_intersections_3d(fibers, threshold_factor)
    for (fi, fj, pi, pj, pos) in intersections:
        net.add_crosslink(Crosslink(
            fiber_i=fi, fiber_j=fj,
            param_i=pi, param_j=pj,
            position=pos,
            crosslink_type="welded",
        ))
    
    if ensure_connected:
        _ensure_connected(net, max_gap_factor=threshold_factor, rng=rng)
    
    return net


def oriented_random_2d(
    num_fibers: int = 100,
    fiber_length: float = 10.0,
    box_size: Optional[float] = None,
    mean_angle: float = 0.0,
    angle_std: float = 0.2,
    radius: float = 0.1,
    material: Optional[Material] = None,
    seed: Optional[int] = None,
    ensure_connected: bool = True,
    **kwargs,
) -> FiberNetwork:
    """Generate oriented random fibers in 2D.
    
    Fibers are aligned around a mean direction with some angular spread.
    """
    mat = material or Material(name="oriented_2d")
    rng = np.random.RandomState(seed)
    
    # Auto-compute box_size for percolation if not specified
    # Oriented fibers percolate easier, use factor 1.5
    if box_size is None:
        box_size = _compute_percolation_box_2d(num_fibers, fiber_length, threshold_factor=1.5)
    box_size = float(box_size)
    
    net = FiberNetwork(
        dimension=2,
        box_size=np.array([box_size, box_size, 0.0]),
        metadata={"generator": "oriented_2d", "num_fibers": num_fibers},
    )
    
    fibers = []
    for i in range(num_fibers):
        cx = rng.uniform(0, box_size)
        cy = rng.uniform(0, box_size)
        angle = mean_angle + rng.randn() * angle_std
        
        dx = fiber_length / 2 * np.cos(angle)
        dy = fiber_length / 2 * np.sin(angle)
        
        start = np.array([cx - dx, cy - dy, 0.0])
        end = np.array([cx + dx, cy + dy, 0.0])
        
        fiber = Fiber.straight(start, end, radius=radius, material=mat, fiber_id=i)
        net.add_fiber(fiber)
        fibers.append(fiber)
    
    # Detect 2D intersections
    for i in range(len(fibers)):
        fi = fibers[i]
        p1, p2 = fi.centerline[0], fi.centerline[-1]
        
        for j in range(i + 1, len(fibers)):
            fj = fibers[j]
            p3, p4 = fj.centerline[0], fj.centerline[-1]
            
            d1 = p2 - p1
            d2 = p4 - p3
            cross = d1[0] * d2[1] - d1[1] * d2[0]
            
            if abs(cross) < 1e-10:
                continue
            
            dp = p3 - p1
            t = (dp[0] * d2[1] - dp[1] * d2[0]) / cross
            u = (dp[0] * d1[1] - dp[1] * d1[0]) / cross
            
            if 0 <= t <= 1 and 0 <= u <= 1:
                pos = p1 + t * d1
                net.add_crosslink(Crosslink(
                    fiber_i=i, fiber_j=j,
                    param_i=t, param_j=u,
                    position=pos,
                    crosslink_type="welded",
                ))
    
    if ensure_connected:
        _ensure_connected(net, rng=rng)
    
    return net


def oriented_random_3d(
    num_fibers: int = 100,
    fiber_length: float = 10.0,
    box_size: Optional[float] = None,
    mean_direction: Optional[np.ndarray] = None,
    angle_std: float = 0.2,
    radius: float = 0.5,
    material: Optional[Material] = None,
    seed: Optional[int] = None,
    threshold_factor: float = 2.0,
    ensure_connected: bool = True,
    **kwargs,
) -> FiberNetwork:
    """Generate oriented random fibers in 3D with proximity-based crosslinks.

    Segment candidates use same or adjacent midpoint-grid cells sized to
    account for the largest segment span and contact threshold.
    Proximity is not proof of physical contact or bonding. When enabled,
    ``ensure_connected`` may add separate bridging links; additional detected
    links can change which bridges are subsequently added.
    """
    mat = material or Material(name="oriented_3d")
    rng = np.random.RandomState(seed)
    
    if mean_direction is None:
        mean_direction = np.array([1.0, 0.0, 0.0])
    mean_direction = np.array(mean_direction, dtype=float)
    mean_direction /= np.linalg.norm(mean_direction)
    
    # Auto-compute box_size for percolation if not specified
    if box_size is None:
        box_size = _compute_percolation_box_3d(num_fibers, fiber_length, threshold_factor)
    box_size = float(box_size)
    
    net = FiberNetwork(
        dimension=3,
        box_size=np.array([box_size, box_size, box_size]),
        metadata={"generator": "oriented_3d", "num_fibers": num_fibers},
    )
    
    fibers = []
    for i in range(num_fibers):
        center = rng.uniform(0, box_size, size=3)
        
        # Perturb direction
        perturbation = rng.randn(3) * angle_std
        direction = mean_direction + perturbation
        direction /= np.linalg.norm(direction) + 1e-12
        
        start = center - direction * fiber_length / 2
        end = center + direction * fiber_length / 2
        
        fiber = Fiber.straight(start, end, radius=radius, material=mat, fiber_id=i)
        net.add_fiber(fiber)
        fibers.append(fiber)
    
    # Detect 3D intersections
    intersections = _detect_intersections_3d(fibers, threshold_factor)
    for (fi, fj, pi, pj, pos) in intersections:
        net.add_crosslink(Crosslink(
            fiber_i=fi, fiber_j=fj,
            param_i=pi, param_j=pj,
            position=pos,
            crosslink_type="welded",
        ))
    
    if ensure_connected:
        _ensure_connected(net, max_gap_factor=threshold_factor, rng=rng)
    
    return net


def electrospun_random(
    num_fibers: int = 200,
    fiber_length_mean: float = 50.0,
    fiber_length_std: float = 10.0,
    box_size: float = 100.0,
    radius_mean: float = 0.1,
    radius_std: float = 0.03,
    material: Optional[Material] = None,
    seed: Optional[int] = None,
    **kwargs,
) -> FiberNetwork:
    """Generate electrospun-like random fiber mat in 2D."""
    mat = material or Material(name="electrospun")
    rng = np.random.RandomState(seed)
    
    net = FiberNetwork(
        dimension=2,
        box_size=np.array([box_size, box_size, 0.0]),
        metadata={"generator": "electrospun", "num_fibers": num_fibers},
    )
    
    fibers = []
    for i in range(num_fibers):
        flen = max(5.0, rng.normal(fiber_length_mean, fiber_length_std))
        frad = max(0.01, rng.normal(radius_mean, radius_std))
        
        cx = rng.uniform(0, box_size)
        cy = rng.uniform(0, box_size)
        angle = rng.uniform(0, 2 * np.pi)
        
        dx = flen / 2 * np.cos(angle)
        dy = flen / 2 * np.sin(angle)
        
        start = np.array([cx - dx, cy - dy, 0.0])
        end = np.array([cx + dx, cy + dy, 0.0])
        
        fiber = Fiber.straight(start, end, radius=frad, material=mat, fiber_id=i)
        net.add_fiber(fiber)
        fibers.append(fiber)
    
    # Detect 2D intersections
    for i in range(len(fibers)):
        fi = fibers[i]
        p1, p2 = fi.centerline[0], fi.centerline[-1]
        
        for j in range(i + 1, len(fibers)):
            fj = fibers[j]
            p3, p4 = fj.centerline[0], fj.centerline[-1]
            
            d1 = p2 - p1
            d2 = p4 - p3
            cross = d1[0] * d2[1] - d1[1] * d2[0]
            
            if abs(cross) < 1e-10:
                continue
            
            dp = p3 - p1
            t = (dp[0] * d2[1] - dp[1] * d2[0]) / cross
            u = (dp[0] * d1[1] - dp[1] * d1[0]) / cross
            
            if 0 <= t <= 1 and 0 <= u <= 1:
                pos = p1 + t * d1
                net.add_crosslink(Crosslink(
                    fiber_i=i, fiber_j=j,
                    param_i=t, param_j=u,
                    position=pos,
                    crosslink_type="welded",
                ))
    
    # Ensure connected
    from fibernet.gen.disordered import _ensure_connected
    _ensure_connected(net, max_gap_factor=5.0, rng=rng)
    
    return net


def voronoi_2d(
    num_seeds: int = 50,
    box_size: float = 50.0,
    radius: float = 0.1,
    material: Optional[Material] = None,
    seed: Optional[int] = None,
    **kwargs,
) -> FiberNetwork:
    """Generate 2D fiber network from Voronoi tessellation edges."""
    mat = material or Material(name="voronoi_2d")
    rng = np.random.RandomState(seed)
    
    # Generate random seed points
    points = rng.uniform(0, box_size, size=(num_seeds, 2))
    
    # Use scipy Voronoi
    try:
        from scipy.spatial import Voronoi
        vor = Voronoi(points)
    except ImportError:
        raise ImportError("scipy required for Voronoi tessellation")
    
    g = __import__('fibernet.gen._graph_builder', fromlist=['FiberGraph']).FiberGraph(
        dimension=2, tolerance=box_size * 0.001
    )
    
    # Add edges from Voronoi ridges
    for ridge_vertices in vor.ridge_vertices:
        if -1 in ridge_vertices:
            continue  # Skip infinite ridges
        p1 = vor.vertices[ridge_vertices[0]]
        p2 = vor.vertices[ridge_vertices[1]]
        
        # Check bounds
        if (0 <= p1[0] <= box_size and 0 <= p1[1] <= box_size and
            0 <= p2[0] <= box_size and 0 <= p2[1] <= box_size):
            g.add_edge_by_pos(
                np.array([p1[0], p1[1], 0.0]),
                np.array([p2[0], p2[1], 0.0]),
                radius=radius, material=mat,
            )
    
    return g.to_network(
        material=mat,
        box_size=np.array([box_size, box_size, 0.0]),
        metadata={"generator": "voronoi_2d", "num_seeds": num_seeds},
    )


def voronoi_3d(
    num_seeds: int = 50,
    box_size: float = 50.0,
    radius: float = 0.1,
    material: Optional[Material] = None,
    seed: Optional[int] = None,
    **kwargs,
) -> FiberNetwork:
    """Generate 3D fiber network from 3D Voronoi tessellation edges."""
    mat = material or Material(name="voronoi_3d")
    rng = np.random.RandomState(seed)
    
    points = rng.uniform(0, box_size, size=(num_seeds, 3))
    
    try:
        from scipy.spatial import Voronoi
        vor = Voronoi(points)
    except ImportError:
        raise ImportError("scipy required for Voronoi tessellation")
    
    g = __import__('fibernet.gen._graph_builder', fromlist=['FiberGraph']).FiberGraph(
        dimension=3, tolerance=box_size * 0.001
    )
    
    # Add edges from Voronoi ridges
    for ridge_vertices in vor.ridge_vertices:
        if -1 in ridge_vertices:
            continue
        for i in range(len(ridge_vertices)):
            for j in range(i + 1, len(ridge_vertices)):
                p1 = vor.vertices[ridge_vertices[i]]
                p2 = vor.vertices[ridge_vertices[j]]
                
                # Check bounds
                if (np.all(p1 >= 0) and np.all(p1 <= box_size) and
                    np.all(p2 >= 0) and np.all(p2 <= box_size)):
                    g.add_edge_by_pos(p1, p2, radius=radius, material=mat)
    
    return g.to_network(
        material=mat,
        box_size=np.array([box_size, box_size, box_size]),
        metadata={"generator": "voronoi_3d", "num_seeds": num_seeds},
    )


def _bridge_if_needed(net: FiberNetwork, max_gap_factor: float = 3.0):
    """Bridge disconnected components if needed."""
    from collections import defaultdict
    adj = defaultdict(set)
    for cl in net.crosslinks:
        adj[cl.fiber_i].add(cl.fiber_j)
        adj[cl.fiber_j].add(cl.fiber_i)
    
    visited = set()
    n_comp = 0
    for s in range(net.num_fibers):
        if s not in visited:
            n_comp += 1
            q = [s]
            while q:
                n = q.pop(0)
                if n in visited: continue
                visited.add(n)
                q.extend(adj[n] - visited)
    
    if n_comp > 1:
        max_gap = max_gap_factor * net.mean_fiber_length if net.mean_fiber_length > 0 else 50.0
        net.connect_components(max_gap=max_gap)


# ============================================================================
# Aliases and additional generators
# ============================================================================

def poisson_line_network_2d(
    intensity: float = 0.5,
    box_size: float = 50.0,
    radius: float = 0.1,
    material: Optional[Material] = None,
    seed: Optional[int] = None,
    **kwargs,
) -> FiberNetwork:
    """Generate a Poisson line process fiber network in 2D.
    
    The number of lines follows a Poisson distribution with parameter
    intensity * box_size^2.
    """
    rng = np.random.RandomState(seed)
    num_fibers = rng.poisson(intensity * box_size * box_size / (10.0 * 10.0))
    num_fibers = max(10, num_fibers)
    
    return random_straight_2d(
        num_fibers=num_fibers,
        fiber_length=10.0,
        box_size=box_size,
        radius=radius,
        material=material,
        seed=seed,
    )


def random_curved_fibers_3d(
    num_fibers: int = 50,
    fiber_length: float = 20.0,
    box_size: float = 50.0,
    curvature: float = 0.3,
    num_segments: int = 10,
    radius: float = 0.3,
    material: Optional[Material] = None,
    seed: Optional[int] = None,
    threshold_factor: float = 2.0,
    **kwargs,
) -> FiberNetwork:
    """Generate random curved fibers in 3D with proximity-based crosslinks.
    
    Each fiber is a random walk with controlled curvature. Segment candidates
    use same or adjacent midpoint-grid cells sized to account for the largest
    segment span and contact threshold. Proximity is not
    proof of physical contact; additional detected links can change subsequent
    component bridging.
    """
    mat = material or Material(name="curved_3d")
    rng = np.random.RandomState(seed)
    
    net = FiberNetwork(
        dimension=3,
        box_size=np.array([box_size, box_size, box_size]),
        metadata={"generator": "random_curved_fibers_3d", "num_fibers": num_fibers},
    )
    
    seg_len = fiber_length / num_segments
    fibers = []
    
    for i in range(num_fibers):
        # Start position
        pos = rng.uniform(0, box_size, size=3)
        # Initial direction
        theta = rng.uniform(0, 2 * np.pi)
        phi = np.arccos(rng.uniform(-1, 1))
        direction = np.array([
            np.sin(phi) * np.cos(theta),
            np.sin(phi) * np.sin(theta),
            np.cos(phi),
        ])
        
        points = [pos.copy()]
        for _ in range(num_segments):
            # Perturb direction (curvature control)
            perturbation = rng.randn(3) * curvature
            direction = direction + perturbation
            direction /= np.linalg.norm(direction) + 1e-12
            
            pos = pos + direction * seg_len
            
            # Reflect at boundaries
            for d in range(3):
                if pos[d] < 0: pos[d] = -pos[d]
                elif pos[d] > box_size: pos[d] = 2 * box_size - pos[d]
            
            points.append(pos.copy())
        
        centerline = np.array(points)
        fiber = Fiber(centerline=centerline, radius=radius, material=mat, fiber_id=i)
        net.add_fiber(fiber)
        fibers.append(fiber)
    
    # Detect intersections
    intersections = _detect_intersections_3d(fibers, threshold_factor)
    for (fi, fj, pi, pj, pos) in intersections:
        net.add_crosslink(Crosslink(
            fiber_i=fi, fiber_j=fj,
            param_i=pi, param_j=pj,
            position=pos,
            crosslink_type="welded",
        ))
    
    # Note: network may have multiple components. Use net.connect_components() to bridge if needed.
    # Ensure connected
    from fibernet.gen.disordered import _ensure_connected
    _ensure_connected(net, max_gap_factor=5.0, rng=rng)
    
    return net
