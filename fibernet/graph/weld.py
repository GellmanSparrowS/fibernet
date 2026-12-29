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


def _line_segment_intersection(p1, p2, p3, p4, eps=1e-10):
    """Find intersection point of two line segments.
    
    Parameters
    ----------
    p1, p2 : array-like
        Endpoints of first segment.
    p3, p4 : array-like
        Endpoints of second segment.
    eps : float
        Tolerance for parallel lines.
    
    Returns
    -------
    tuple or None
        Intersection point (x, y) if segments cross, None otherwise.
    """
    p1 = np.asarray(p1, dtype=np.float64)[:2]
    p2 = np.asarray(p2, dtype=np.float64)[:2]
    p3 = np.asarray(p3, dtype=np.float64)[:2]
    p4 = np.asarray(p4, dtype=np.float64)[:2]
    
    d1 = p2 - p1
    d2 = p4 - p3
    
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    
    if abs(cross) < eps:
        return None  # Parallel or collinear
    
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / cross
    s = ((p3[0] - p1[0]) * d1[1] - (p3[1] - p1[1]) * d1[0]) / cross
    
    if 0 < t < 1 and 0 < s < 1:
        return p1 + t * d1
    
    return None


def find_intersections(G: "nx.Graph", pos_attr: str = "pos") -> Dict[Tuple, List[Tuple]]:
    """Find all edge-edge intersection points in a graph.
    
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
    
    pos = nx.get_node_attributes(G, pos_attr)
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
    
    This is the core weld operation. For every pair of crossing edges,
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
        Minimum distance to consider two points as distinct.
    remove_self_loops : bool
        If True, remove edges where both endpoints have same position.
    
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
    
    G = copy.deepcopy(G)
    pos = nx.get_node_attributes(G, pos_attr)
    edges = list(G.edges(data=True))
    
    new_nodes = {}
    intersections = {}
    
    # Step 1: Find all edge-edge intersections
    for (u1, v1, d1), (u2, v2, d2) in itertools.combinations(edges, 2):
        if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
            continue
        
        p1 = np.array(pos[u1])
        p2 = np.array(pos[v1])
        p3 = np.array(pos[u2])
        p4 = np.array(pos[v2])
        
        ix = _line_segment_intersection(p1, p2, p3, p4, eps=tolerance)
        if ix is not None:
            ipt = tuple(ix)
            node_name = f"IX_{ipt[0]:.8f}_{ipt[1]:.8f}"
            if node_name not in G.nodes:
                if len(p1) == 3:
                    new_nodes[node_name] = {pos_attr: (ipt[0], ipt[1], 0.0)}
                else:
                    new_nodes[node_name] = {pos_attr: ipt}
            intersections.setdefault((u1, v1), []).append(ipt)
            intersections.setdefault((u2, v2), []).append(ipt)
    
    # Step 2: Add intersection nodes
    for node_name, attrs in new_nodes.items():
        G.add_node(node_name, **attrs)
    
    # Step 3: Split edges at intersection points
    new_edges = []
    for u, v, data in edges:
        points = intersections.get((u, v), [])
        if not points:
            new_edges.append((u, v, data))
            continue
        
        p_u = np.array(pos[u])[:2]
        p_v = np.array(pos[v])[:2]
        direction = p_v - p_u
        
        # Sort by projection along edge
        def proj_dist(pt):
            pt = np.array(pt)
            return np.dot(pt - p_u, direction) / np.dot(direction, direction)
        
        sorted_points = sorted(points, key=proj_dist)
        
        prev_node = u
        for pt in sorted_points:
            ix_name = f"IX_{pt[0]:.8f}_{pt[1]:.8f}"
            new_edges.append((prev_node, ix_name, {}))
            prev_node = ix_name
        new_edges.append((prev_node, v, {}))
    
    # Step 4: Rebuild graph
    G.remove_edges_from(list(G.edges()))
    for u, v, data in new_edges:
        G.add_edge(u, v, **data)
    
    # Step 5: Remove self-loops
    if remove_self_loops:
        pos_updated = nx.get_node_attributes(G, pos_attr)
        edges_to_remove = []
        for u, v in G.edges():
            pu = np.array(pos_updated[u])
            pv = np.array(pos_updated[v])
            if np.linalg.norm(pu - pv) < tolerance:
                edges_to_remove.append((u, v))
        G.remove_edges_from(edges_to_remove)
    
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
