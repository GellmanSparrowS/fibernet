"""
Specialized Fiber Network Generators

Provides generators for specific applications:
- Carbon nanotube (CNT) networks
- Paper/cellulose fiber networks
- Textile weave structures
- Fiber-reinforced composites
- Electrospun nanofiber mats
"""

import math
import numpy as np
from typing import Optional, Tuple, List
from fibernet.core.network import FiberNetwork
from fibernet.core.fiber import Fiber, CrossSection
from fibernet.gen._input_contract import positive_real as _positive_real
from fibernet.core.material import Material


# The legacy endpoint-contact owner materializes a set of point pairs,
# including on platforms which use blocked dense distances. Bound worst-case
# candidate work before creating any Fiber objects. This is an algorithmic
# admission limit for this generator, not a package-wide network size or RSS cap.
_COMPOSITE_MAX_ENDPOINT_PAIRS = 1_000_000


def _require_resolved_polyline(points, requested_length):
    """Check the stored binary64 chord lengths, not just the requested length."""
    lengths = np.linalg.norm(np.diff(points,axis=0),axis=1)
    expected = requested_length / len(lengths)
    if (not np.isfinite(lengths).all() or np.any(lengths <= 0)
            or not np.all(np.isclose(lengths,expected,rtol=1e-8,atol=0.0))
            or not math.isclose(math.fsum(lengths),requested_length,rel_tol=1e-8,abs_tol=0.0)):
        raise ValueError("fiber centerline length is not resolved at the requested coordinate scale")


def _composite_count(value):
    if not math.isfinite(value):
        raise MemoryError("requested composite fiber count exceeds representable contact work")
    return int(value)


def _require_composite_contact_budget(count):
    # Two endpoints per primary fiber, even if the actual geometry is sparse.
    samples = 2*count
    pair_bound = samples*(samples-1)//2
    if pair_bound > _COMPOSITE_MAX_ENDPOINT_PAIRS:
        raise MemoryError(f"requested {count:,} primary composite fibers may require "
                          f"{pair_bound:,} endpoint pairs; legacy contact budget is "
                          f"{_COMPOSITE_MAX_ENDPOINT_PAIRS:,}; use a lower count or a scalable graph generator")



def cnt_network_2d(
    num_tubes: int = 100,
    tube_length: float = 5.0,
    box_size: Tuple[float, float] = (50, 50),
    diameter: float = 0.01,
    bundle_size: int = 1,
    orientation_bias: float = 0.0,
    seed: Optional[int] = None,
) -> FiberNetwork:
    """Generate 2D carbon nanotube network.
    
    Parameters
    ----------
    num_tubes : int
        Number of CNTs.
    tube_length : float
        CNT length.
    box_size : tuple
        Box dimensions (Lx, Ly).
    diameter : float
        CNT diameter (typically 1-10 nm).
    bundle_size : int
        Number of tubes per bundle (1 = individual tubes).
    orientation_bias : float
        Orientation bias (0 = random, 1 = fully aligned).
    seed : int, optional
        Random seed.
    
    Returns
    -------
    FiberNetwork
        CNT network.
    """
    rng = np.random.RandomState(seed)
    
    # CNT material properties
    cnt = Material(
        name="CNT",
        youngs_modulus=1e12,  # 1 TPa
        density=2200,  # kg/m³
        poissons_ratio=0.2,
    )
    
    net = FiberNetwork(dimension=2)
    
    for i in range(num_tubes):
        # Random position
        x = rng.uniform(0, box_size[0])
        y = rng.uniform(0, box_size[1])
        
        # Orientation with optional bias
        if orientation_bias > 0:
            theta = rng.normal(0, np.pi * (1 - orientation_bias))
        else:
            theta = rng.uniform(0, 2 * np.pi)
        
        # Create tube
        dx = tube_length * np.cos(theta) / 2
        dy = tube_length * np.sin(theta) / 2
        
        start = np.array([x - dx, y - dy, 0.0])
        end = np.array([x + dx, y + dy, 0.0])
        
        # Add individual tube or bundle
        for j in range(bundle_size):
            offset = rng.normal(0, diameter * 2, size=2)
            s = start.copy()
            e = end.copy()
            s[:2] += offset
            e[:2] += offset
            
            tube = Fiber(
                centerline=np.array([s, e]),
                radius=diameter / 2,
                material=cnt,
                fiber_id=len(net.fibers),
            )
            net.add_fiber(tube)
    
    net.auto_crosslink(threshold=max(diameter * 50, 2.0))
    from fibernet.gen.disordered import _ensure_connected
    _ensure_connected(net, max_gap_factor=5.0)
    return net


def cnt_network_3d(
    num_tubes: int = 100,
    tube_length: float = 5.0,
    box_size: Tuple[float, float, float] = (50, 50, 50),
    diameter: float = 0.01,
    bundle_size: int = 1,
    seed: Optional[int] = None,
) -> FiberNetwork:
    """Generate 3D carbon nanotube network.
    
    Parameters
    ----------
    num_tubes : int
        Number of CNTs.
    tube_length : float
        CNT length.
    box_size : tuple
        Box dimensions (Lx, Ly, Lz).
    diameter : float
        CNT diameter.
    bundle_size : int
        Number of tubes per bundle.
    seed : int, optional
        Random seed.
    
    Returns
    -------
    FiberNetwork
        3D CNT network.
    """
    rng = np.random.RandomState(seed)
    
    cnt = Material(
        name="CNT",
        youngs_modulus=1e12,
        density=2200,
        poissons_ratio=0.2,
    )
    
    net = FiberNetwork(dimension=3)
    
    for i in range(num_tubes):
        # Random position in 3D
        pos = rng.uniform([0, 0, 0], box_size)
        
        # Random 3D orientation
        theta = rng.uniform(0, 2 * np.pi)
        phi = rng.uniform(0, np.pi)
        
        direction = np.array([
            np.sin(phi) * np.cos(theta),
            np.sin(phi) * np.sin(theta),
            np.cos(phi),
        ])
        
        half_len = tube_length / 2
        start = pos - half_len * direction
        end = pos + half_len * direction
        
        for j in range(bundle_size):
            offset = rng.normal(0, diameter * 2, size=3)
            s = start + offset
            e = end + offset
            
            tube = Fiber(
                centerline=np.array([s, e]),
                radius=diameter / 2,
                material=cnt,
                fiber_id=len(net.fibers),
            )
            net.add_fiber(tube)
    
    net.auto_crosslink(threshold=max(diameter * 50, 2.0))
    from fibernet.gen.disordered import _ensure_connected
    _ensure_connected(net, max_gap_factor=5.0)
    return net


def paper_network(
    num_fibers: int = 200,
    fiber_length: float = 10.0,
    box_size: Tuple[float, float] = (50, 50),
    fiber_width: float = 0.05,
    fiber_thickness: float = 0.01,
    curliness: float = 0.3,
    seed: Optional[int] = None,
) -> FiberNetwork:
    """Generate paper/cellulose fiber network.
    
    Parameters
    ----------
    num_fibers : int
        Number of cellulose fibers.
    fiber_length : float
        Fiber length (typically 1-5 mm).
    box_size : tuple
        Box dimensions.
    fiber_width : float
        Fiber width (typically 20-50 µm).
    fiber_thickness : float
        Rectangular fiber thickness (typically 5-10 µm). Width and thickness
        define the Fiber section area and second moments; radius remains
        half-width for the existing proximity-based contact rule.
    curliness : float
        Curl factor (0 = straight, 1 = very curly).
    seed : int, optional
        Random seed.
    
    Returns
    -------
    FiberNetwork
        Paper fiber network.
    """
    _positive_real(fiber_length, "fiber_length")
    _positive_real(fiber_width, "fiber_width")
    _positive_real(fiber_thickness, "fiber_thickness")
    rng = np.random.RandomState(seed)
    
    cellulose = Material(
        name="Cellulose",
        youngs_modulus=10e9,  # 10 GPa
        density=1500,  # kg/m³
        poissons_ratio=0.3,
    )
    
    net = FiberNetwork(dimension=2)
    
    for i in range(num_fibers):
        # Random position and orientation
        x = rng.uniform(0, box_size[0])
        y = rng.uniform(0, box_size[1])
        theta = rng.uniform(0, 2 * np.pi)
        
        # Generate curved fiber path
        num_segments = max(3, int(fiber_length / 1.0))
        pts = []
        
        current_pos = np.array([x, y, 0.0])
        current_dir = np.array([np.cos(theta), np.sin(theta), 0.0])
        
        pts.append(current_pos.copy())
        
        for j in range(num_segments - 1):
            # Add some curl
            if curliness > 0:
                curl_angle = rng.normal(0, np.pi * curliness / 2)
                cos_c = np.cos(curl_angle)
                sin_c = np.sin(curl_angle)
                new_dir = np.array([
                    current_dir[0] * cos_c - current_dir[1] * sin_c,
                    current_dir[0] * sin_c + current_dir[1] * cos_c,
                    0.0,
                ])
            else:
                new_dir = current_dir
            
            step = fiber_length / (num_segments - 1)
            current_pos = current_pos + step * new_dir
            pts.append(current_pos.copy())
            current_dir = new_dir
        
        pts = np.array(pts)
        _require_resolved_polyline(pts,fiber_length)

        fiber = Fiber(
            centerline=pts,
            radius=fiber_width / 2,
            cross_section=CrossSection.RECTANGULAR,
            cross_section_params={"width": fiber_width, "height": fiber_thickness},
            material=cellulose,
            fiber_id=len(net.fibers),
        )
        net.add_fiber(fiber)
    
    net.auto_crosslink(threshold=fiber_width * 2)
    return net


def textile_weave(
    warp_count: int = 10,
    weft_count: int = 10,
    spacing: float = 2.0,
    fiber_diameter: float = 0.1,
    weave_pattern: str = "plain",
    crimp_amplitude: float = 0.5,
    seed: Optional[int] = None,
) -> FiberNetwork:
    """Generate textile weave structure.
    
    Parameters
    ----------
    warp_count : int
        Number of warp (lengthwise) fibers.
    weft_count : int
        Number of weft (crosswise) fibers.
    spacing : float
        Spacing between fibers.
    fiber_diameter : float
        Fiber diameter.
    weave_pattern : str
        Weave pattern: "plain", "twill", "satin".
    crimp_amplitude : float
        Amplitude of fiber crimp (waviness).
    seed : int, optional
        Random seed.
    
    Returns
    -------
    FiberNetwork
        Textile weave network.
    """
    rng = np.random.RandomState(seed)
    
    textile = Material(
        name="Textile",
        youngs_modulus=5e9,  # 5 GPa (typical for cotton/polyester)
        density=1400,
        poissons_ratio=0.35,
    )
    
    net = FiberNetwork(dimension=2)
    
    # Warp fibers (vertical)
    for i in range(warp_count):
        x = i * spacing
        num_pts = 20
        
        pts = []
        for j in range(num_pts):
            y = j * spacing * weft_count / num_pts
            
            # Add crimp based on weave pattern
            if weave_pattern == "plain":
                # Alternate up/down every crossing
                crimp = crimp_amplitude * np.sin(np.pi * y / spacing)
            elif weave_pattern == "twill":
                # Diagonal pattern
                crimp = crimp_amplitude * np.sin(np.pi * y / (2 * spacing))
            else:  # satin
                crimp = crimp_amplitude * 0.5 * np.sin(np.pi * y / spacing)
            
            pts.append([x, y, crimp])
        
        pts = np.array(pts)
        fiber = Fiber(
            centerline=pts,
            radius=fiber_diameter / 2,
            material=textile,
            fiber_id=len(net.fibers),
        )
        net.add_fiber(fiber)
    
    # Weft fibers (horizontal)
    for i in range(weft_count):
        y = i * spacing
        num_pts = 20
        
        pts = []
        for j in range(num_pts):
            x = j * spacing * warp_count / num_pts
            
            # Crimp for weft
            if weave_pattern == "plain":
                crimp = -crimp_amplitude * np.sin(np.pi * x / spacing)
            elif weave_pattern == "twill":
                crimp = -crimp_amplitude * np.sin(np.pi * x / (2 * spacing))
            else:
                crimp = -crimp_amplitude * 0.5 * np.sin(np.pi * x / spacing)
            
            pts.append([x, y, crimp])
        
        pts = np.array(pts)
        fiber = Fiber(
            centerline=pts,
            radius=fiber_diameter / 2,
            material=textile,
            fiber_id=len(net.fibers),
        )
        net.add_fiber(fiber)
    
    # Auto-detect and add crosslinks with larger threshold
    net.auto_crosslink(threshold=2.0)

    return net


def electrospun_mat(
    num_fibers: int = 500,
    fiber_diameter: float = 0.001,
    box_size: Tuple[float, float] = (50, 50),
    fiber_length_mean: float = 20.0,
    fiber_length_std: float = 5.0,
    alignment: float = 0.0,
    seed: Optional[int] = None,
) -> FiberNetwork:
    """Generate electrospun nanofiber mat.
    
    Parameters
    ----------
    num_fibers : int
        Number of electrospun fibers.
    fiber_diameter : float
        Fiber diameter (typically 100 nm - 1 µm).
    box_size : tuple
        Mat dimensions.
    fiber_length_mean : float
        Mean fiber length.
    fiber_length_std : float
        Standard deviation of fiber length.
    alignment : float
        Alignment degree (0 = random, 1 = fully aligned).
    seed : int, optional
        Random seed.
    
    Returns
    -------
    FiberNetwork
        Electrospun fiber mat.
    """
    rng = np.random.RandomState(seed)
    
    polymer = Material(
        name="Polymer",
        youngs_modulus=2e9,  # 2 GPa (typical for PCL/PLA)
        density=1200,
        poissons_ratio=0.35,
    )
    
    net = FiberNetwork(dimension=2)
    
    for i in range(num_fibers):
        # Random position
        x = rng.uniform(0, box_size[0])
        y = rng.uniform(0, box_size[1])
        
        # Orientation with alignment
        if alignment > 0:
            theta = rng.normal(0, np.pi * (1 - alignment) / 2)
        else:
            theta = rng.uniform(0, 2 * np.pi)
        
        # Random length
        length = max(1.0, rng.normal(fiber_length_mean, fiber_length_std))
        
        # Create slightly curved fiber
        num_pts = max(5, int(length / 2.0))
        pts = []
        
        start = np.array([x, y, 0.0])
        direction = np.array([np.cos(theta), np.sin(theta), 0.0])
        
        for j in range(num_pts):
            t = j / (num_pts - 1)
            pos = start + t * length * direction
            
            # Add small random curvature
            if j > 0 and j < num_pts - 1:
                curl = rng.normal(0, 0.1)
                perp = np.array([-direction[1], direction[0], 0.0])
                pos = pos + curl * perp
            
            pts.append(pos)
        
        pts = np.array(pts)
        
        fiber = Fiber(
            centerline=pts,
            radius=fiber_diameter / 2,
            material=polymer,
            fiber_id=len(net.fibers),
        )
        net.add_fiber(fiber)
    
    net.auto_crosslink(threshold=max(fiber_diameter * 50, 1.0))
    return net


def fiber_reinforced_composite(
    matrix_size: Tuple[float, float, float] = (50, 50, 10),
    fiber_volume_fraction: float = 0.6,
    fiber_diameter: float = 0.01,
    fiber_length: float = None,
    fiber_orientation: str = "unidirectional",
    seed: Optional[int] = None,
) -> FiberNetwork:
    """Generate fiber-reinforced composite structure.
    
    Parameters
    ----------
    matrix_size : tuple
        Composite dimensions (Lx, Ly, Lz).
    fiber_volume_fraction : float
        Volume fraction of fibers (typically 0.3-0.7).
    fiber_diameter : float
        Fiber diameter.
    fiber_length : float, optional
        Fiber length. Unidirectional fibers run along x and may have
        any length up to Lx (None spans Lx). Woven fibers span the box
        in alternating x/y directions; an explicit common length is
        allowed only for an equal-width box. The legacy random placement
        uses the given length (None = maximum box extent); it is not clipped.
    fiber_orientation : str
        Fiber orientation: "unidirectional", "random", "woven".
    seed : int, optional
        Random seed.
    
    Notes
    -----
    The legacy contact/repair route materializes endpoint pairs. Requests
    with a worst-case pair count over 1,000,000 are rejected before fiber
    allocation, rather than silently reducing the requested material.
    This is a conservative gate, not an actual RSS or contact-count estimate.

    Returns
    -------
    FiberNetwork
        Composite fiber network.
    """
    if fiber_orientation not in ("unidirectional", "random", "woven"):
        raise ValueError("fiber_orientation must be unidirectional, random or woven")
    if len(matrix_size) != 3:
        raise ValueError("matrix_size must contain three positive dimensions")
    Lx, Ly, Lz = (_positive_real(v, "matrix_size dimension") for v in matrix_size)
    diameter = _positive_real(fiber_diameter, "fiber_diameter")
    if (isinstance(fiber_volume_fraction, (bool, np.bool_))
            or not isinstance(fiber_volume_fraction, (int, float, np.integer, np.floating))
            or not np.isfinite(fiber_volume_fraction)
            or not 0 <= fiber_volume_fraction <= 1):
        raise ValueError("fiber_volume_fraction must be a finite real scalar in [0, 1]")
    if fiber_length is not None:
        _positive_real(fiber_length, "fiber_length")
    if fiber_orientation == "woven":
        if fiber_length is not None and (fiber_length != Lx or fiber_length != Ly):
            raise ValueError("explicit woven fiber_length requires both box spans to equal that length")
    elif fiber_length is None:
        fiber_length = Lx if fiber_orientation == "unidirectional" else max(Lx, Ly, Lz)
    if fiber_orientation == "unidirectional" and fiber_length > Lx:
        raise ValueError("unidirectional fiber_length cannot exceed the matrix x span")
    rng = np.random.RandomState(seed)

    # Fiber material (carbon or glass)
    fiber_mat = Material(
        name="Carbon_Fiber",
        youngs_modulus=230e9,  # 230 GPa
        density=1800,
        poissons_ratio=0.2,
    )
    
    # Count actual primary-fiber volumes before allocating any geometry.
    fiber_area = math.pi * (diameter / 2)**2
    total_volume = Lx * Ly * Lz
    fiber_volume = total_volume * fiber_volume_fraction
    if not (math.isfinite(total_volume) and total_volume > 0 and
            math.isfinite(fiber_area) and fiber_area > 0):
        raise ValueError("matrix volume and fiber area must remain finite and positive")
    if fiber_orientation == "woven":
        pair_volume = fiber_area * (Lx + Ly)
        if not math.isfinite(pair_volume) or pair_volume <= 0:
            raise ValueError("woven pair volume must remain finite and positive")
        pairs = _composite_count(fiber_volume / pair_volume)
        num_fibers = 2 * pairs + int(fiber_volume - pairs * pair_volume >= fiber_area * Lx)
        count_x, count_y = (num_fibers + 1) // 2, num_fibers // 2
    else:
        unit_volume = fiber_area * fiber_length
        if not math.isfinite(unit_volume) or unit_volume <= 0:
            raise ValueError("fiber volume must remain finite and positive")
        num_fibers = _composite_count(fiber_volume / unit_volume)
    _require_composite_contact_budget(num_fibers)

    net = FiberNetwork(dimension=3)
    
    for i in range(num_fibers):
        if fiber_orientation == "unidirectional":
            # All fibers along x-axis
            y = rng.uniform(0, Ly)
            z = rng.uniform(0, Lz)
            # A full-length request keeps the historical y/z draws exactly.
            x = 0.0 if fiber_length == Lx else rng.uniform(0, Lx - fiber_length)
            start = np.array([x, y, z])
            end = np.array([x + fiber_length, y, z])
        
        elif fiber_orientation == "random":
            # Random 3D orientation
            pos = rng.uniform([0, 0, 0], matrix_size)
            theta = rng.uniform(0, 2 * np.pi)
            phi = rng.uniform(0, np.pi)
            
            direction = np.array([
                np.sin(phi) * np.cos(theta),
                np.sin(phi) * np.sin(theta),
                np.cos(phi),
            ])
            
            half_len = fiber_length / 2
            start = pos - half_len * direction
            end = pos + half_len * direction
        
        else:  # woven
            # Alternate between x and y directions
            if i % 2 == 0:
                y = (i // 2) * (Ly / count_x)
                z = Lz / 2
                start = np.array([0, y, z])
                end = np.array([Lx, y, z])
            else:
                x = (i // 2) * (Lx / count_y)
                z = Lz / 2
                start = np.array([x, 0, z])
                end = np.array([x, Ly, z])
        
        centerline = np.array([start,end])
        requested_length = (Lx if i%2==0 else Ly) if fiber_orientation=="woven" else fiber_length
        _require_resolved_polyline(centerline,requested_length)
        fiber = Fiber(
            centerline=centerline,
            radius=fiber_diameter / 2,
            material=fiber_mat,
            fiber_id=len(net.fibers),
        )
        net.add_fiber(fiber)
    
    # Auto-detect crosslinks
    net.auto_crosslink(threshold=1.0)
    
    # Ensure connected
    from fibernet.gen.disordered import _ensure_connected
    _ensure_connected(net, max_gap_factor=5.0)
    actual_volume = math.fsum(f.cross_section_area * f.length for f in net.fibers)
    if actual_volume > fiber_volume and not math.isclose(
            actual_volume, fiber_volume, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError("Connectivity repair exceeds the requested nominal fiber volume; "
                         "choose a geometry/fraction with sufficient repair budget")
    net.metadata["composite_volume_budget"] = {
        "target_nominal_fraction": float(fiber_volume_fraction),
        "actual_nominal_fraction": float(actual_volume / total_volume),
        "primary_fiber_count": num_fibers,
        "repair_fiber_count": net.num_fibers - num_fibers,
    }
    return net
