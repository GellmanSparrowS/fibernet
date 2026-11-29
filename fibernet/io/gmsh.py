"""
GMSH mesh file export.

Exports fiber networks as beam element meshes for FEM solvers.
"""

from array import array
from typing import Optional

import numpy as np

from fibernet.core.network import FiberNetwork


def to_gmsh(
    network: FiberNetwork,
    filename: str,
    segments_per_fiber: Optional[int] = 5,
    dimension: int = 2,
) -> str:
    """Export fiber network to GMSH .msh format (v2 ASCII).
    
    Only exactly coincident sampled positions share a mesh node. Coordinates
    are written with round-trip float64 precision; previously a fixed decimal
    tolerance could merge nearby fibers or collapse short line elements.
    This does not search for intersections or apply declared crosslinks.
    A segment with identical output endpoints is rejected before writing.
    This is a geometry export, not a stable-ID or material format.

    Parameters
    ----------
    network : FiberNetwork
        Fiber network.
    filename : str
        Output .msh file path.
    segments_per_fiber : int or None
        Number of beam elements per fiber using cubic resampling, or None
        to export each original polyline segment without resampling.
    dimension : int
        Coordinate dimension (2 or 3), retained for compatibility. The file
        always stores XYZ coordinates and the fibers form a 1D physical group.
    """
    # Build mesh
    # Dict insertion order is mesh-node ID order; its keys also hold the coordinates.
    node_map = {}
    # Keep packed line endpoints until validation finishes, before opening the file.
    connectivity = array("Q")
    fiber_segment_counts = array("Q")
    
    nid = 1
    
    for fiber in network.fibers:
        if segments_per_fiber is None:
            pts = fiber.centerline
            if len(pts) < 2 or not np.isfinite(pts).all():
                raise ValueError('Gmsh polyline export requires two or more finite points per fiber')
        else:
            resampled = fiber.resample(segments_per_fiber + 1)
            pts = resampled.centerline
            # The interpolation endpoint can round differently on adjacent fibers.
            # Use the authoritative coordinates on both ends.
            if len(pts) > 1:
                pts[[0, -1]] = fiber.centerline[[0, -1]]
        
        fiber_nids = []
        for pt in pts:
            key = tuple(pt)
            if key not in node_map:
                node_map[key] = nid
                nid += 1
            fiber_nids.append(node_map[key])
        
        for i in range(len(fiber_nids) - 1):
            if fiber_nids[i] == fiber_nids[i + 1]:
                if segments_per_fiber is None:
                    raise ValueError('Gmsh polyline export found a zero-length line')
                raise ValueError('Gmsh resampling produced a zero-length line; '
                                 'use fewer segments or check the centerline')
            connectivity.append(fiber_nids[i])
            connectivity.append(fiber_nids[i + 1])
        fiber_segment_counts.append(max(0, len(fiber_nids) - 1))

    with open(filename, 'w') as f:
        f.write("$MeshFormat\n")
        f.write("2.2 0 8\n")
        f.write("$EndMeshFormat\n")
        
        # Physical groups
        f.write("$PhysicalNames\n")
        f.write(f"{1}\n")
        f.write('1 1 "fibers"\n')
        f.write("$EndPhysicalNames\n")
        
        # Nodes
        f.write("$Nodes\n")
        f.write(f"{len(node_map)}\n")
        for i, pt in enumerate(node_map):
            f.write(f"{i+1} {pt[0]:.17g} {pt[1]:.17g} {pt[2]:.17g}\n")
        f.write("$EndNodes\n")
        
        # Elements
        f.write("$Elements\n")
        f.write(f"{len(connectivity)//2}\n")
        eid = 1
        pairs = iter(connectivity)
        for fiber_tag, count in enumerate(fiber_segment_counts, 1):
            for _ in range(count):
                f.write(f"{eid} 1 2 1 {fiber_tag} {next(pairs)} {next(pairs)}\n")
                eid += 1
        f.write("$EndElements\n")
    
    return filename
