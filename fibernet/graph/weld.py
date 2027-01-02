"""
Weld graph operations for fiber networks.

Implements edge intersection detection and node insertion to create
proper weld graphs from overlapping fiber networks.

Uses pure numpy for intersection detection (no Shapely dependency).
"""

import copy
import itertools
from typing import Tuple, Dict, List, Optional

import numpy as np

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False


def _planar_positions(G, pos_attr):
    """Admit only simple, finite graphs in a single XY-parallel plane."""
    if not isinstance(G, nx.Graph) or G.is_multigraph() or G.is_directed():
        raise ValueError("welding requires a simple undirected planar graph")
    positions = {}
    for node, attrs in G.nodes(data=True):
        pos = np.asarray(attrs.get(pos_attr), dtype=float)
        if pos.shape not in ((2,), (3,)) or not np.all(np.isfinite(pos)):
            raise ValueError(f"node {node!r} requires a finite 2D or 3D position")
        positions[node] = pos
    dimensions = {len(pos) for pos in positions.values()}
    heights = {float(pos[2]) for pos in positions.values() if len(pos) == 3}
    if len(dimensions) > 1 or len(heights) > 1:
        raise ValueError("welding accepts only a single XY-parallel plane; "
                         "nonplanar graphs require explicit 3D junction geometry")
    return positions, next(iter(heights), None)


def _line_segment_intersection(p1, p2, p3, p4):
    """Find a proper interior crossing using dimensionless coordinates."""
    p1, p2, p3, p4 = (np.asarray(p, dtype=float)[:2] for p in (p1, p2, p3, p4))
    a, b, r = p2 - p1, p4 - p3, p3 - p1
    scale = max(np.max(np.abs(a)), np.max(np.abs(b)), np.max(np.abs(r)))
    if scale == 0.:
        return None
    a, b, r = a / scale, b / scale, r / scale
    cross = a[0] * b[1] - a[1] * b[0]
    if cross == 0.:
        return None  # Parallel or collinear, not a proper interior crossing.
    t = (r[0] * b[1] - r[1] * b[0]) / cross
    u = (r[0] * a[1] - r[1] * a[0]) / cross
    if 0. < t < 1. and 0. < u < 1.:
        return p1 + t * (p2 - p1)
    return None



def find_intersections(G: "nx.Graph", pos_attr: str = "pos") -> Dict[Tuple, List[Tuple]]:
    """Find proper interior crossing points in a simple planar graph.

    Positions must be 2D or 3D in a single XY-parallel plane.
    
    Parameters
    ----------
    G : nx.Graph
        Graph with position attributes on nodes.
    pos_attr : str
        Name of position attribute.
    
    Returns
    -------
    dict
        Mapping from edge (u, v) to list of intersection points [(x, y), ...].
        Only includes intersections between non-adjacent edges.
    """
    if not HAS_NETWORKX:
        raise ImportError("networkx is required: pip install networkx")
    
    pos, _ = _planar_positions(G, pos_attr)
    edges = list(G.edges())
    intersections = {}
    
    for (u1, v1), (u2, v2) in itertools.combinations(edges, 2):
        # Skip adjacent edges
        if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
            continue
        
        p1 = pos[u1]
        p2 = pos[v1]
        p3 = pos[u2]
        p4 = pos[v2]
        
        ix = _line_segment_intersection(p1, p2, p3, p4)
        if ix is not None:
            ipt = tuple(ix)
            intersections.setdefault((u1, v1), []).append(ipt)
            intersections.setdefault((u2, v2), []).append(ipt)
    
    return intersections


def weld_graph(G: "nx.Graph", 
               pos_attr: str = "pos",
               tolerance: float = 1e-8,
               remove_self_loops: bool = True) -> "nx.Graph":
    """Detect edge intersections and insert weld nodes.
    
    This operation accepts a simple undirected graph in one XY-parallel plane,
    rejecting nonplanar inputs rather than projecting them. Uniform section
    and material attributes are inherited by each split segment. Other
    attributes on split edges require an explicit projection.
    For every pair of crossing edges,
    a new node is inserted at the intersection point, splitting both
    edges into sub-segments. This creates a proper "welded" graph where
    all fiber crossings are connected nodes.
    
    Algorithm:
    1. Find all pairwise edge intersections (non-adjacent edges only)
    2. Insert new nodes at intersection points
    3. Split original edges at intersection points (sorted by projection)
    4. Optionally remove self-loops (zero-length edges)
    
    Parameters
    ----------
    G : nx.Graph
        Input graph with 'pos' attribute on nodes.
    pos_attr : str
        Name of position attribute.
    tolerance : float
        Distance used to coalesce inserted intersection coordinates, not a
        threshold for deleting nonzero physical segments.
    remove_self_loops : bool
        If True, remove only edges whose endpoints are the same node.
        Distinct coincident nodes require an explicit merge; nonzero short
        segments are never removed merely because they are below tolerance.
    
    Returns
    -------
    nx.Graph
        Welded graph with intersection nodes inserted.
    
    Examples
    --------
    >>> import networkx as nx
    >>> G = nx.Graph()
    >>> G.add_node(0, pos=(0, 0))
    >>> G.add_node(1, pos=(10, 10))
    >>> G.add_node(2, pos=(0, 10))
    >>> G.add_node(3, pos=(10, 0))
    >>> G.add_edge(0, 1)  # diagonal
    >>> G.add_edge(2, 3)  # crosses first diagonal
    >>> G_welded = weld_graph(G)
    >>> G_welded.number_of_nodes()  # 5 (4 original + 1 intersection)
    5
    """
    if not HAS_NETWORKX:
        raise ImportError("networkx is required: pip install networkx")
    
    if not np.isfinite(tolerance) or tolerance < 0.:
        raise ValueError("weld tolerance must be finite and nonnegative")
    pos, height = _planar_positions(G, pos_attr)
    G = copy.deepcopy(G)
    edges = list(G.edges(data=True))

    # IDs are generated independently of coordinate decimal precision and
    # existing user-defined node names. Tolerance is a physical distance.
    intersections = {}
    new_nodes = []
    for (u1, v1, d1), (u2, v2, d2) in itertools.combinations(edges, 2):
        if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
            continue
        ix = _line_segment_intersection(pos[u1], pos[v1], pos[u2], pos[v2])
        if ix is None:
            continue
        # Splitting changes geometric/path-integrated quantities and edge IDs.
        # Only uniform section/material properties have defined inheritance.
        supported = {"radius", "material", "youngs_modulus", "poissons_ratio",
                     "density", "cross_section", "cross_section_params"}
        if (set(d1) | set(d2)) - supported:
            raise ValueError("cannot split edges with attributes lacking defined "
                             "weld inheritance; project section/material attributes explicitly")
        node_name = None
        for name, point in new_nodes:
            if np.linalg.norm(ix - point) <= tolerance:
                node_name = name
                break
        if node_name is None:
            serial = len(new_nodes)
            node_name = f"IX_{serial}"
            while node_name in G:
                serial += 1
                node_name = f"IX_{serial}"
            new_nodes.append((node_name, ix))
            point = tuple(ix) if height is None else (*ix, height)
            G.add_node(node_name, **{pos_attr: point})
        for key in ((u1, v1), (u2, v2)):
            intersections.setdefault(key, set()).add(node_name)

    positions = nx.get_node_attributes(G, pos_attr)
    # Keep parent uniform section/material records on both child segments.
    G.remove_edges_from(list(G.edges()))
    for u, v, data in edges:
        direction = pos[v][:2] - pos[u][:2]
        def project(node):
            k = int(np.argmax(np.abs(direction)))
            return (positions[node][k] - pos[u][k]) / direction[k]
        mids = sorted(intersections.get((u, v), ()), key=project)
        for first, second in zip([u] + mids, mids + [v]):
            if remove_self_loops and first == second:
                continue
            if first != second and np.array_equal(positions[first], positions[second]):
                raise ValueError("welding produced coincident distinct nodes; "
                                 "explicitly merge or resolve the geometry")
            if G.has_edge(first, second):
                raise ValueError("welding would collapse distinct physical segments "
                                 "in a simple graph")
            G.add_edge(first, second)
            G.edges[first, second].update(copy.deepcopy(data))
    return G


def merge_coincident_nodes(G: "nx.Graph", 
                          tolerance: float = 0.5,
                          pos_attr: str = "pos") -> "nx.Graph":
    """Merge nodes that are within tolerance distance of each other.
    
    This implements the "weld threshold" behavior where nearby nodes
    are merged into a single node.
    
    Parameters
    ----------
    G : nx.Graph
        Input graph.
    tolerance : float
        Distance threshold for merging.
    pos_attr : str
        Name of position attribute.
    
    Returns
    -------
    nx.Graph
        Graph with coincident nodes merged.
    """
    if not HAS_NETWORKX:
        raise ImportError("networkx is required: pip install networkx")
    
    from scipy.spatial import cKDTree
    from fibernet.core.structure_graph import _reject_masked_coordinates
    from fibernet.core.tiling import _known_equal

    if isinstance(tolerance, (bool, np.bool_)) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    nodes = list(G.nodes())
    if not nodes:
        return copy.deepcopy(G)
    pos = []
    for node in nodes:
        if pos_attr not in G.nodes[node]:
            raise ValueError(f"Node {node} missing '{pos_attr}'")
        value = G.nodes[node][pos_attr]
        _reject_masked_coordinates(value, pos_attr)
        p = np.asarray(value, dtype=float)
        if p.shape not in ((2,), (3,)) or not np.isfinite(p).all():
            raise ValueError("node positions must be finite 2D or 3D coordinates")
        pos.append(np.r_[p, 0.] if p.shape == (2,) else p)
    pos = np.asarray(pos)
    # Preserve the original greedy first-representative (nontransitive)
    # policy but query a spatial tree instead of scanning every remaining
    # node. At exact zero tolerance hash exact coordinates directly.
    representative = np.arange(len(nodes))
    if tolerance == 0:
        first = {}
        for i, p in enumerate(pos):
            representative[i] = first.setdefault(tuple(p), i)
    else:
        tree = cKDTree(pos)
        for i, p in enumerate(pos):
            if representative[i] != i:
                continue
            for j in tree.query_ball_point(p, np.nextafter(float(tolerance), np.inf)):
                if (j > i and representative[j] == j
                        and np.linalg.norm(pos[j] - p) <= tolerance):
                    representative[j] = i
    targets = dict(zip(nodes, (nodes[i] for i in representative)))
    if np.array_equal(representative, np.arange(len(nodes))):
        return copy.deepcopy(G)

    new_G = G.__class__()
    new_G.graph.update(copy.deepcopy(G.graph))
    for node, target in targets.items():
        attrs = G.nodes[node]
        if node == target:
            new_G.add_node(target, **copy.deepcopy(attrs))
            continue
        for key, value in attrs.items():
            if key == pos_attr:
                continue
            current = new_G.nodes[target]
            if key not in current:
                current[key] = copy.deepcopy(value)
            elif not _known_equal(current[key], value):
                raise ValueError(f"merged nodes have conflicting attribute {key!r}")
    # Remapping can turn two simple edges into parallel physical fibers. Use
    # a multigraph for those collisions instead of discarding either edge.
    if not G.is_multigraph():
        pairs = set()
        parallel = False
        for u, v in G.edges():
            a, b = targets[u], targets[v]
            if a == b and u != v:
                raise ValueError("node merge would collapse a physical edge")
            key = (a, b) if G.is_directed() else frozenset((a, b))
            if key in pairs:
                parallel = True
            pairs.add(key)
        if parallel:
            typed = nx.MultiDiGraph() if G.is_directed() else nx.MultiGraph()
            typed.graph.update(new_G.graph)
            typed.add_nodes_from(new_G.nodes(data=True))
            new_G = typed
        for u, v, data in G.edges(data=True):
            new_G.add_edge(targets[u], targets[v], **copy.deepcopy(data))
    else:
        for u, v, key, data in G.edges(keys=True, data=True):
            a, b = targets[u], targets[v]
            if a == b and u != v:
                raise ValueError("node merge would collapse a physical edge")
            if new_G.has_edge(a, b, key):
                raise ValueError(f"merged parallel edge key conflict: {key!r}")
            new_G.add_edge(a, b, key=key, **copy.deepcopy(data))
    if "fibernet_merge_map" in new_G.graph:
        raise ValueError("existing fibernet_merge_map conflicts with merge provenance")
    new_G.graph["fibernet_merge_map"] = targets
    return new_G
