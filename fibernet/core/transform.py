"""
Network transformation operations.

Provides powerful tools for manipulating fiber networks:
- Mirror/reflect
- Rotate (arbitrary axis)
- Scale
- Merge/combine with anchor alignment
- Tile/repeat (periodic structures)
- Trim to bounding box
- Duplicate with transformations
"""

import numpy as np
from typing import List, Tuple, Optional, Union
from copy import copy, deepcopy
from fibernet.core.fiber import CrossSection, Fiber
from fibernet.core.network import FiberNetwork, Crosslink
from fibernet.utils.geometry import rotation_matrix_axis_angle


def _unique_entities(entities):
    """Visit object identities once without altering network list order."""
    seen = set()
    for entity in entities:
        identity = id(entity)
        if identity not in seen:
            seen.add(identity)
            yield entity


def _copy_crosslink_position(position):
    if isinstance(position, memoryview):
        return memoryview(np.asarray(position).copy())
    return copy(position)


def mirror(
    network: FiberNetwork,
    axis: Union[int, str] = 0,
    origin: Optional[np.ndarray] = None,
    inplace: bool = False,
) -> FiberNetwork:
    """Mirror/reflect network about a plane.
    
    Parameters
    ----------
    network : FiberNetwork
        Input network.
    axis : int or str
        Normal axis of mirror plane: 0=x, 1=y, 2=z, or 'x', 'y', 'z'.
    origin : np.ndarray, optional
        Point on the mirror plane. Defaults to network center.
    inplace : bool
        If True, modify network in place. Geometry arrays may be replaced. Otherwise return new network.
    
    Returns
    -------
    FiberNetwork
        Mirrored network.
    """
    net = network if inplace else deepcopy(network)
    
    if isinstance(axis, str):
        axis = {'x': 0, 'y': 1, 'z': 2}[axis.lower()]
    
    if origin is None:
        bb_min, bb_max = net.bounding_box()
        origin = 0.5 * (bb_min + bb_max)
    
    origin = np.asarray(origin).copy()
    
    for fiber in _unique_entities(net.fibers):
        reflected = fiber.centerline.copy()
        reflected[:, axis] = 2 * origin[axis] - reflected[:, axis]
        fiber.centerline = reflected
    
    for cl in _unique_entities(net.crosslinks):
        reflected = _copy_crosslink_position(cl.position)
        reflected[axis] = 2 * origin[axis] - reflected[axis]
        cl.position = reflected
    
    return net


def rotate(
    network: FiberNetwork,
    angle: float,
    axis: np.ndarray,
    origin: Optional[np.ndarray] = None,
    inplace: bool = False,
) -> FiberNetwork:
    """Rotate network around arbitrary axis.
    
    Parameters
    ----------
    network : FiberNetwork
        Input network.
    angle : float
        Rotation angle in radians.
    axis : np.ndarray
        Rotation axis (3D vector).
    origin : np.ndarray, optional
        Rotation center. Defaults to network center.
    inplace : bool
        If True, modify network in place.
    
    Returns
    -------
    FiberNetwork
        Rotated network.
    """
    net = network if inplace else deepcopy(network)
    
    if origin is None:
        bb_min, bb_max = net.bounding_box()
        origin = 0.5 * (bb_min + bb_max)
    
    origin = np.asarray(origin).copy()
    R = rotation_matrix_axis_angle(axis, angle)
    
    for fiber in _unique_entities(net.fibers):
        centered = fiber.centerline - origin
        fiber.centerline = (R @ centered.T).T + origin
    
    for cl in _unique_entities(net.crosslinks):
        centered = cl.position - origin
        cl.position = (R @ centered.T) + origin
    
    return net


def scale(
    network: FiberNetwork,
    factor: Union[float, np.ndarray],
    origin: Optional[np.ndarray] = None,
    inplace: bool = False,
) -> FiberNetwork:
    """Scale network uniformly or anisotropically.
    
    Parameters
    ----------
    network : FiberNetwork
        Input network.
    factor : float or np.ndarray
        Scale factor(s). Scalar for uniform, array for anisotropic.
        Radii and explicit section lengths use the scalar factor or the
        mean of the array factors.
    origin : np.ndarray, optional
        Scaling center. Defaults to network center.
    inplace : bool
        If True, modify network in place.
    
    Returns
    -------
    FiberNetwork
        Scaled network.
    """
    net = network if inplace else deepcopy(network)
    
    if origin is None:
        bb_min, bb_max = net.bounding_box()
        origin = 0.5 * (bb_min + bb_max)
    
    origin = np.asarray(origin).copy()
    factor = np.asarray(factor).copy()
    section_dtype = np.result_type(factor.dtype, np.float64)
    section_lengths = {
        CrossSection.RECTANGULAR: ('width', 'height'),
        CrossSection.ELLIPTICAL: ('semi_minor',),
        CrossSection.HOLLOW_CIRCULAR: ('inner_radius',),
    }

    for fiber in _unique_entities(net.fibers):
        centered = fiber.centerline - origin
        fiber.centerline = centered * factor + origin
        # Keep dimension products out of low-precision scalar arithmetic.
        section_factor = np.mean(factor, dtype=section_dtype)
        # A radius can itself be a NumPy scalar view into shared geometry.
        radius = copy(fiber.radius)
        radius *= section_factor
        fiber.radius = radius
        params = fiber.cross_section_params
        scaled_lengths = {
            key: params[key] * section_factor
            for key in section_lengths.get(fiber.cross_section, ()) if key in params
        }
        if scaled_lengths:
            # Different fibers can use the same parameter mapping.
            fiber.cross_section_params = {**params, **scaled_lengths}
    
    for cl in _unique_entities(net.crosslinks):
        centered = cl.position - origin
        cl.position = centered * factor + origin
    
    if net.box_size is not None:
        net.box_size = net.box_size * factor
    
    return net


def translate(
    network: FiberNetwork,
    offset: np.ndarray,
    inplace: bool = False,
) -> FiberNetwork:
    """Translate network by offset vector.
    
    Parameters
    ----------
    network : FiberNetwork
        Input network.
    offset : np.ndarray
        Translation vector.
    inplace : bool
        If True, modify network in place. Geometry arrays may be replaced.
    
    Returns
    -------
    FiberNetwork
        Translated network.
    """
    net = network if inplace else deepcopy(network)
    offset = np.asarray(offset).copy()
    
    for fiber in _unique_entities(net.fibers):
        translated = fiber.centerline.copy()
        translated += offset
        fiber.centerline = translated
    
    for cl in _unique_entities(net.crosslinks):
        translated = _copy_crosslink_position(cl.position)
        translated += offset
        cl.position = translated
    
    return net


def merge(
    networks: List[FiberNetwork],
    offsets: Optional[List[np.ndarray]] = None,
    merge_crosslinks: bool = True,
    proximity_threshold: float = None,
) -> FiberNetwork:
    """Merge multiple networks into one.
    
    Parameters
    ----------
    networks : list of FiberNetwork
        Networks to merge.
    offsets : list of np.ndarray, optional
        Translation offset for each network before merging.
    merge_crosslinks : bool
        If True, detect and add crosslinks between networks.
    proximity_threshold : float, optional
        Distance threshold for crosslink detection.
    
    Returns
    -------
    FiberNetwork
        Merged network.
    """
    if not networks:
        return FiberNetwork()
    
    merged = FiberNetwork(
        dimension=networks[0].dimension,
        periodic=any(n.periodic for n in networks),
    )
    
    detect_new_contacts = bool(merge_crosslinks and proximity_threshold)
    fiber_sources = []
    fiber_offset = 0
    
    for i, net in enumerate(networks):
        offset = offsets[i] if offsets and i < len(offsets) else np.zeros(3)
        
        for fiber in net.fibers:
            new_fiber = deepcopy(fiber)
            new_fiber.centerline += offset
            new_fiber.fiber_id = fiber_offset + fiber.fiber_id
            merged.add_fiber(new_fiber)
        
        for cl in net.crosslinks:
            new_cl = Crosslink(
                fiber_i=fiber_offset + cl.fiber_i,
                fiber_j=fiber_offset + cl.fiber_j,
                param_i=cl.param_i,
                param_j=cl.param_j,
                position=cl.position + offset,
                crosslink_type=cl.crosslink_type,
                strength=cl.strength,
                stiffness=cl.stiffness,
            )
            merged.add_crosslink(new_cl)
        
        if detect_new_contacts:
            fiber_sources.extend([i] * net.num_fibers)
        fiber_offset += net.num_fibers
    
    if detect_new_contacts:
        for contact in merged.detect_contacts(threshold=proximity_threshold):
            if fiber_sources[contact.fiber_i] != fiber_sources[contact.fiber_j]:
                contact.crosslink_type = "welded"
                merged.add_crosslink(contact)
    
    return merged


def tile(
    network: FiberNetwork,
    repeats: Tuple[int, int, int] = (2, 2, 2),
    spacing: Optional[np.ndarray] = None,
) -> FiberNetwork:
    """Tile/repeat network to create periodic structure.
    
    Parameters
    ----------
    network : FiberNetwork
        Base unit cell.
    repeats : tuple of int
        Number of repetitions in x, y, z directions.
    spacing : np.ndarray, optional
        Spacing between tiles. Defaults to network bounding box size.
    
    Returns
    -------
    FiberNetwork
        Tiled network.
    """
    if spacing is None:
        bb_min, bb_max = network.bounding_box()
        spacing = bb_max - bb_min + 0.1
    
    spacing = np.asarray(spacing)
    
    tiled_networks = []
    offsets = []
    
    for i in range(repeats[0]):
        for j in range(repeats[1]):
            for k in range(repeats[2]):
                offset = np.array([i, j, k]) * spacing
                tiled_networks.append(deepcopy(network))
                offsets.append(offset)
    
    result = merge(tiled_networks, offsets=offsets, merge_crosslinks=True, proximity_threshold=0.5)
    result.periodic = True
    
    if network.box_size is not None:
        result.box_size = network.box_size * np.array(repeats)
    
    return result


def trim_to_box(
    network: FiberNetwork,
    box_min: np.ndarray,
    box_max: np.ndarray,
    remove_outside: bool = True,
) -> FiberNetwork:
    """Trim network to bounding box.
    
    Parameters
    ----------
    network : FiberNetwork
        Input network.
    box_min : np.ndarray
        Minimum corner of trim box.
    box_max : np.ndarray
        Maximum corner of trim box.
    remove_outside : bool
        If True, keep each whole fiber with at least one sampled point inside
        the inclusive box. If False, retain only its inside sampled points,
        and omit fibers with fewer than two such points. This legacy operation
        does not insert intersections or split disjoint retained runs.
    
    Returns
    -------
    FiberNetwork
        Trimmed network with surviving crosslinks in their original order.
        Crosslink fiber indices are remapped to the result's dense list order.
        With ``remove_outside=True``, links between retained whole fibers keep
        their parameters, even if the link position is outside the box.
        Otherwise, normalized sample-index parameters are remapped only when
        both attachment vertices or original bracketing segments survive.
        Links on removed geometry are omitted, including across gaps between
        retained runs. Link positions and other fields are copied unchanged.
        The source network is not modified.
    """
    box_min = np.asarray(box_min)
    box_max = np.asarray(box_max)
    
    result = FiberNetwork(
        dimension=network.dimension,
        box_size=box_max - box_min,
        periodic=network.periodic,
    )
    
    fiber_map = {}
    retained_samples = {}
    for old_index, fiber in enumerate(network.fibers):
        pts = fiber.centerline
        inside = np.all((pts >= box_min) & (pts <= box_max), axis=1)
        
        if remove_outside:
            if np.any(inside):
                new_fiber = deepcopy(fiber)
                new_fiber.fiber_id = result.num_fibers
                fiber_map[old_index] = result.add_fiber(new_fiber)
        else:
            inside_pts = pts[inside]
            if len(inside_pts) >= 2:
                new_fiber = Fiber(
                    centerline=inside_pts,
                    radius=fiber.radius,
                    material=fiber.material,
                    cross_section=fiber.cross_section,
                    cross_section_params=fiber.cross_section_params,
                    fiber_id=result.num_fibers,
                )
                fiber_map[old_index] = result.add_fiber(new_fiber)
                retained_samples[old_index] = (np.flatnonzero(inside), len(pts))

    for crosslink in network.crosslinks:
        if crosslink.fiber_i not in fiber_map or crosslink.fiber_j not in fiber_map:
            continue
        param_i, param_j = crosslink.param_i, crosslink.param_j
        if not remove_outside:
            param_i = _trim_crosslink_parameter(
                param_i, *retained_samples[crosslink.fiber_i]
            )
            param_j = _trim_crosslink_parameter(
                param_j, *retained_samples[crosslink.fiber_j]
            )
            if param_i is None or param_j is None:
                continue
        new_crosslink = deepcopy(crosslink)
        new_crosslink.fiber_i = fiber_map[crosslink.fiber_i]
        new_crosslink.fiber_j = fiber_map[crosslink.fiber_j]
        new_crosslink.param_i = param_i
        new_crosslink.param_j = param_j
        result.add_crosslink(new_crosslink)

    return result


def _trim_crosslink_parameter(parameter, retained, num_points):
    """Map sample-index coordinates only along surviving original geometry."""
    if not np.isfinite(parameter) or not 0 <= parameter <= 1:
        return None
    sample = parameter * (num_points - 1)
    nearest = int(round(sample))
    # Normalized sample indices may not multiply back to an exact integer.
    tolerance = 8 * np.finfo(float).eps * max(1, num_points - 1)
    if abs(sample - nearest) <= tolerance:
        sample = nearest
    right = int(np.searchsorted(retained, sample))
    if right < len(retained) and retained[right] == sample:
        return right / (len(retained) - 1)
    if right == 0 or right == len(retained):
        return None
    left = right - 1
    if retained[right] != retained[left] + 1:
        return None
    return (left + sample - retained[left]) / (len(retained) - 1)


def duplicate_and_transform(
    network: FiberNetwork,
    num_copies: int,
    transform_func: callable,
) -> FiberNetwork:
    """Create multiple transformed copies and merge.
    
    Parameters
    ----------
    network : FiberNetwork
        Base network.
    num_copies : int
        Number of copies to create.
    transform_func : callable
        Function(index, network) -> transformed_network.
    
    Returns
    -------
    FiberNetwork
        Merged network with all copies.
    """
    copies = []
    for i in range(num_copies):
        copy = deepcopy(network)
        transformed = transform_func(i, copy)
        copies.append(transformed)
    
    return merge(copies, merge_crosslinks=True, proximity_threshold=0.5)


def align_by_anchor(
    network1: FiberNetwork,
    network2: FiberNetwork,
    anchor1: np.ndarray,
    anchor2: np.ndarray,
) -> Tuple[FiberNetwork, FiberNetwork]:
    """Align two networks by matching anchor points.
    
    Parameters
    ----------
    network1 : FiberNetwork
        First network (reference, not modified).
    network2 : FiberNetwork
        Second network (will be translated).
    anchor1 : np.ndarray
        Anchor point in network1.
    anchor2 : np.ndarray
        Anchor point in network2 (will be moved to anchor1).
    
    Returns
    -------
    tuple of FiberNetwork
        (network1, translated_network2)
    """
    offset = np.asarray(anchor1) - np.asarray(anchor2)
    net2_aligned = translate(network2, offset)
    return network1, net2_aligned


def create_pattern(
    base_network: FiberNetwork,
    pattern_type: str,
    num_units: int = 4,
    radius: float = 10.0,
    **kwargs,
) -> FiberNetwork:
    """Create patterned structures from base network.
    
    Parameters
    ----------
    base_network : FiberNetwork
        Base unit to pattern.
    pattern_type : str
        'circular', 'linear', 'grid', 'spiral'.
    num_units : int
        Number of units in pattern.
    radius : float
        Pattern radius (for circular/spiral).
    **kwargs
        Additional pattern parameters.
    
    Returns
    -------
    FiberNetwork
        Patterned network.
    """
    if (isinstance(num_units, (bool, np.bool_)) or
            not isinstance(num_units, (int, np.integer)) or num_units < 1):
        raise ValueError("num_units must be a positive integer")
    if pattern_type not in ("circular", "linear", "grid", "spiral"):
        raise ValueError("unknown pattern_type")
    copies = []
    offsets = []
    
    if pattern_type == "circular":
        for i in range(num_units):
            angle = 2 * np.pi * i / num_units
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)
            offsets.append(np.array([x, y, 0]))
            
            copy = deepcopy(base_network)
            rotated = rotate(copy, angle, np.array([0, 0, 1]), origin=np.zeros(3))
            copies.append(rotated)
    
    elif pattern_type == "linear":
        spacing = kwargs.get("spacing", 10.0)
        for i in range(num_units):
            offsets.append(np.array([i * spacing, 0, 0]))
            copies.append(deepcopy(base_network))
    
    elif pattern_type == "grid":
        nx, ny = kwargs.get("nx"), kwargs.get("ny")
        for count in (nx, ny):
            if count is not None and (isinstance(count, (bool, np.bool_))
                    or not isinstance(count, (int, np.integer)) or count < 1):
                raise ValueError("grid counts must be positive integers")
        if nx is None and ny is None:
            nx = int(np.sqrt(num_units))
        if nx is None:
            nx = (num_units + ny - 1)//ny
        if ny is None:
            ny = (num_units + nx - 1)//nx
        if nx*ny < num_units or (nx-1)*ny >= num_units:
            raise ValueError("grid dimensions conflict with num_units")
        spacing = kwargs.get("spacing", 10.0)
        for k in range(num_units):
            i, j = divmod(k, ny)
            offsets.append(np.array([i * spacing, j * spacing, 0]))
            copies.append(deepcopy(base_network))
    
    elif pattern_type == "spiral":
        turns = kwargs.get("turns", 2.0)
        for i in range(num_units):
            t = i / num_units
            angle = turns * 2 * np.pi * t
            r = radius * t
            x = r * np.cos(angle)
            y = r * np.sin(angle)
            z = radius * t * 0.5
            
            offsets.append(np.array([x, y, z]))
            copy = deepcopy(base_network)
            rotated = rotate(copy, angle, np.array([0, 0, 1]), origin=np.zeros(3))
            copies.append(rotated)
    
    if not copies:
        return base_network
    
    return merge(copies, offsets=offsets, merge_crosslinks=True, proximity_threshold=0.5)
