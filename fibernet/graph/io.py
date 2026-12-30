"""
Graph I/O for fiber networks.

Supports:
- NetworkX Graph ↔ FiberNetwork conversion
- JSON format: {nodes: [{id, pos}], links: [{source, target}]}
- NetworkX node_link_data format

The JSON format is compatible with the weld graph format used in
fiber network research workflows.
"""

import json
from pathlib import Path
from typing import Optional, Dict, Any, Union

import numpy as np

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False

from fibernet.core.network import FiberNetwork
from fibernet.core.fiber import Fiber
from fibernet.core.material import Material


def to_networkx(network: FiberNetwork, include_material: bool = True) -> "nx.Graph":
    """Project FiberNetwork crosslink intervals to a NetworkX Graph or MultiGraph.

    This is not a full physical network roundtrip: fiber ends outside the
    first/last crosslink and unlinked fibers are omitted, and pairwise weld
    positions are not a validated many-way junction reconstruction. Use
    StructureGraph native/lossless interchange for a complete physical model.
    Distinct crosslink intervals between the same row pair are retained.
    
    Parameters
    ----------
    network : FiberNetwork
        Input fiber network.
    include_material : bool
        If True, store material properties as node/edge attributes.
    
    Returns
    -------
    nx.Graph or nx.MultiGraph
        Crosslink positions and projected intervals; a MultiGraph is used
        when two or more physical intervals share endpoint rows. Material
        attributes retain their existing optional scope.
    """
    if not HAS_NETWORKX:
        raise ImportError("networkx is required: pip install networkx")
    
    G = nx.Graph()
    
    # Add nodes at crosslink positions
    for i, cl in enumerate(network.crosslinks):
        G.add_node(i, pos=tuple(cl.position))
    
    # Build fiber crosslink mapping
    fiber_cls = {}  # fiber_idx -> [(cl_idx, param), ...]
    for cl_idx, cl in enumerate(network.crosslinks):
        for fi, param in [(cl.fiber_i, cl.param_i), (cl.fiber_j, cl.param_j)]:
            if fi not in fiber_cls:
                fiber_cls[fi] = []
            fiber_cls[fi].append((cl_idx, param))
    
    # Sort and add edges along each fiber
    for fi, cls_list in fiber_cls.items():
        cls_list.sort(key=lambda x: x[1])
        fiber = network.fibers[fi]
        
        for k in range(len(cls_list) - 1):
            ni, _ = cls_list[k]
            nj, _ = cls_list[k + 1]
            if ni != nj:
                edge_data = {}
                if include_material and fiber.material:
                    edge_data['youngs_modulus'] = fiber.material.youngs_modulus
                    edge_data['radius'] = fiber.radius
                # Promote only on the first duplicate; retaining the simple
                # graph type for nonparallel cases is backward-compatible.
                if not G.is_multigraph() and G.has_edge(ni, nj):
                    G = nx.MultiGraph(G)
                G.add_edge(ni, nj, **edge_data)

    return G


def from_networkx(G: "nx.Graph", 
                  material: Optional[Material] = None,
                  pos_attr: str = "pos") -> FiberNetwork:
    """Project NetworkX edges and shared endpoints into a FiberNetwork.

    Each edge becomes one straight, two-point Fiber; parallel edges remain
    separate fibers. At each source node, all incident fiber pairs receive a
    welded Crosslink, including degree-2 junctions. Connectivity follows node
    identity, not coincident positions. Maximal paths are not combined.

    This is a legacy, lossy projection, not a graph roundtrip. Isolated nodes
    have no FiberNetwork representation; degree-1 nodes remain fiber endpoints
    without crosslinks. Directed inputs are treated as undirected incidences.
    Only node positions and edge ``radius``/``youngs_modulus`` are read; curves,
    IDs, other metadata and edge material records are not transferred. The
    default material contributes only name, modulus, Poisson ratio and density.
    Self-loops and zero-length edges retain legacy degenerate-fiber behavior;
    this importer does not validate them for simulation. ``to_networkx`` is a
    separate crosslink-only projection and does not reconstruct source nodes.

    Keep a StructureGraph and use its ``to_networkx_lossless`` /
    ``from_networkx_lossless`` methods for native-record preservation (including
    isolates, curves, full materials and metadata), not this compatibility API.
    
    Parameters
    ----------
    G : nx.Graph or nx.MultiGraph
        Graph with 2D or 3D positions in the ``pos_attr`` node attribute.
    material : Material, optional
        Default material fields described above. If None, uses generic polymer.
    pos_attr : str
        Name of the position attribute on nodes.
    
    Returns
    -------
    FiberNetwork
        Converted fiber network.
    """
    if not HAS_NETWORKX:
        raise ImportError("networkx is required: pip install networkx")
    
    if material is None:
        material = Material(name="generic", youngs_modulus=1e9, poissons_ratio=0.3, density=1000)
    
    from fibernet.core.network import Crosslink
    
    # Get node positions
    positions = {}
    for node in G.nodes():
        pos = G.nodes[node].get(pos_attr)
        if pos is None:
            raise ValueError(f"Node {node} missing '{pos_attr}' attribute")
        pos = np.array(pos, dtype=np.float64)
        if len(pos) == 2:
            pos = np.append(pos, 0.0)
        positions[node] = pos
    
    # Keep legacy edge fibers, collecting every endpoint incidence by node ID.
    fibers = []
    crosslinks = []
    node_to_fibers = {node: [] for node in G.nodes()}
    
    # Create fibers along edges
    for u, v, data in G.edges(data=True):
        pos_u = positions[u]
        pos_v = positions[v]
        centerline = np.array([pos_u, pos_v])
        
        # Get radius from edge data if available
        radius = data.get('radius', 0.1)
        E = data.get('youngs_modulus', material.youngs_modulus)
        
        fiber_mat = Material(name=material.name, youngs_modulus=E, 
                            poissons_ratio=material.poissons_ratio, 
                            density=material.density)
        
        fi = len(fibers)
        fiber = Fiber(centerline=centerline, radius=radius, material=fiber_mat)
        fibers.append(fiber)
        
        node_to_fibers[u].append((fi, 0.0))
        node_to_fibers[v].append((fi, 1.0))

    # Match StructureGraph.to_fiber_network's pairwise junction convention,
    # without changing this legacy importer's centerlines or material defaults.
    for node, incidences in node_to_fibers.items():
        for i, (fi, pi) in enumerate(incidences):
            for fj, pj in incidences[i + 1:]:
                crosslinks.append(Crosslink(
                    position=positions[node].copy(), fiber_i=fi, fiber_j=fj,
                    param_i=pi, param_j=pj,
                ))

    return FiberNetwork(fibers=fibers, crosslinks=crosslinks)


def save_graph_json(network_or_graph: Union[FiberNetwork, "nx.Graph"],
                    path: Union[str, Path],
                    indent: int = 2) -> None:
    """Save fiber network as JSON graph.
    
    Output format:
    {
        "nodes": [{"id": 0, "pos": [x, y, z]}, ...],
        "links": [{"source": 0, "target": 1}, ...]
    }
    
    Parameters
    ----------
    network_or_graph : FiberNetwork or nx.Graph
        Simple undirected geometry graph. A FiberNetwork or multigraph requires
        native/lossless serialization; edge attributes are not stored here.
    path : str or Path
        Output file path.
    indent : int
        JSON indentation.
    """
    import warnings
    if not HAS_NETWORKX:
        raise ImportError("networkx is required: pip install networkx")
    if isinstance(network_or_graph, FiberNetwork):
        raise ValueError("FiberNetwork cannot be stored losslessly by the crosslink-only "
                         "JSON projection; use FiberNetwork.save_json()")
    G = network_or_graph
    if not isinstance(G, nx.Graph):
        raise TypeError("expected a simple NetworkX geometry graph")
    if G.is_multigraph() or G.is_directed():
        raise ValueError("simple graph JSON cannot preserve parallel edges or direction; "
                         "use StructureGraph native or lossless NetworkX interchange")
    if any(degree == 0 for _, degree in G.degree):
        raise ValueError("isolated nodes cannot be reconstructed as fibers by this JSON format")
    from fibernet.core.structure_graph import _reject_masked_coordinates
    def json_id(value):
        if isinstance(value, (np.integer, np.floating, np.bool_)):
            value = value.item()
        if type(value) not in (str, int, float, bool) or isinstance(value, float) and not np.isfinite(value):
            raise ValueError("simple graph JSON requires finite scalar node IDs")
        return value

    nodes = []
    for nid, attrs in G.nodes(data=True):
        if "pos" not in attrs:
            raise ValueError(f"Node {nid} missing 'pos' attribute")
        _reject_masked_coordinates(attrs["pos"], "pos")
        p = np.asarray(attrs["pos"], dtype=float)
        if p.shape not in ((2,), (3,)) or not np.isfinite(p).all():
            raise ValueError("node positions must be finite 2D or 3D coordinates")
        nodes.append({"id": json_id(nid), "pos": p.tolist()})
    if (G.graph or any(set(d) - {"pos"} for _, d in G.nodes(data=True))
            or any(d for _, _, d in G.edges(data=True))):
        warnings.warn("simple graph JSON is geometry-only; graph/material/edge "
                      "attributes are omitted; use native storage for physical records",
                      UserWarning, stacklevel=2)
    data = {"nodes": nodes, "links": [{"source": json_id(u), "target": json_id(v)} for u, v in G.edges()]}
    # Validate serialization before touching existing destination bytes.
    payload = json.dumps(data, indent=indent, allow_nan=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding='utf-8')


def load_graph_json(path: Union[str, Path],
                    material: Optional[Material] = None) -> FiberNetwork:
    """Load fiber network from JSON graph.
    
    Accepts formats:
    1. Simple: {"nodes": [{"id", "pos"}], "links": [{"source", "target"}]}
    2. NetworkX: nx.node_link_data output
    
    Parameters
    ----------
    path : str or Path
        Input JSON file.
    material : Material, optional
        Default material for fibers.
    
    Returns
    -------
    FiberNetwork
        Loaded fiber network.
    """
    if not HAS_NETWORKX:
        raise ImportError("networkx is required: pip install networkx")
    
    path = Path(path)
    from fibernet.core.structure_graph import _unique_json_object_pairs
    with open(path, encoding='utf-8') as f:
        data = json.load(f, object_pairs_hook=_unique_json_object_pairs)
    
    if not isinstance(data, dict):
        raise ValueError("expected a JSON graph object")
    # The native node-link variant carries explicit graph type and keys. The
    # small legacy format has no such contract, so duplicates must fail rather
    # than collapse to one physical edge.
    if "nodes" in data and "links" in data and not (
            "multigraph" in data or "directed" in data):
        if not isinstance(data["nodes"], list) or not isinstance(data["links"], list):
            raise ValueError("simple graph JSON requires nodes and links arrays")
        G = nx.Graph()
        for node in data["nodes"]:
            if not isinstance(node, dict) or "id" not in node or "pos" not in node:
                raise ValueError("each node requires explicit id and pos")
            nid = node["id"]
            if type(nid) not in (str, int, float, bool) or isinstance(nid, float) and not np.isfinite(nid):
                raise ValueError("simple graph JSON requires finite scalar node IDs")
            if nid in G:
                raise ValueError("duplicate node ID in graph JSON")
            pos = np.asarray(node["pos"], dtype=float)
            if pos.shape not in ((2,), (3,)) or not np.isfinite(pos).all():
                raise ValueError("node positions must be finite 2D or 3D coordinates")
            G.add_node(nid, pos=tuple(pos))
        for link in data["links"]:
            if not isinstance(link, dict) or "source" not in link or "target" not in link:
                raise ValueError("each link requires source and target")
            u, v = link["source"], link["target"]
            if type(u) not in (str, int, float, bool) or type(v) not in (str, int, float, bool):
                raise ValueError("graph JSON link requires scalar node IDs")
            if u not in G or v not in G:
                raise ValueError("graph JSON link references a missing node")
            if G.has_edge(u, v):
                raise ValueError("parallel edges cannot be represented by simple graph JSON")
            G.add_edge(u, v)
        if (set(data) - {"nodes", "links"} or any(set(n)-{"id","pos"} for n in data["nodes"])
                or any(set(e)-{"source","target"} for e in data["links"])):
            import warnings
            warnings.warn("simple graph JSON ignores non-geometric attributes",
                          UserWarning, stacklevel=2)
    else:
        from inspect import signature
        parameter = "edges" if "edges" in signature(nx.node_link_graph).parameters else "link"
        kwargs = {parameter: "links" if "links" in data else "edges"}
        # Validate before calling NetworkX, whose constructors deliberately
        # replace existing nodes/edges on repeated identities. This exchange
        # cannot silently interpret two archived physical rods as one.
        if "links" in data and "edges" in data:
            raise ValueError("ambiguous node-link JSON contains both links and edges")
        edge_field = "links" if "links" in data else "edges"
        nodes, links = data.get("nodes"), data.get(edge_field)
        directed, multi = data.get("directed", False), data.get("multigraph", True)
        if (type(directed) is not bool or type(multi) is not bool
                or not isinstance(nodes, list) or not isinstance(links, list)):
            raise ValueError("node-link JSON requires graph type and node/edge arrays")

        def identity(value):
            # NetworkX supports tuple node IDs serialized as JSON arrays.
            if isinstance(value, list):
                value = tuple(identity(item) for item in value)
            elif type(value) not in (str, int, float, bool) or (
                    isinstance(value, float) and not np.isfinite(value)):
                raise ValueError("node-link JSON requires finite hashable node IDs")
            return value

        known = set()
        for node in nodes:
            if not isinstance(node, dict) or "id" not in node or "pos" not in node:
                raise ValueError("node-link JSON node requires explicit id and pos")
            nid = identity(node["id"])
            if nid in known:
                raise ValueError("duplicate node ID in node-link JSON")
            known.add(nid)
            pos = np.asarray(node["pos"], dtype=float)
            if pos.shape not in ((2,), (3,)) or not np.isfinite(pos).all():
                raise ValueError("node positions must be finite 2D or 3D coordinates")

        pairs = {}
        simple_pairs = set()
        for link in links:
            if not isinstance(link, dict) or "source" not in link or "target" not in link:
                raise ValueError("node-link JSON edge requires source and target")
            u, v = identity(link["source"]), identity(link["target"])
            if u not in known or v not in known:
                raise ValueError("node-link JSON edge references a missing node")
            pair = (u, v) if directed else frozenset((u, v))
            if not multi:
                if pair in simple_pairs:
                    raise ValueError("parallel edges cannot be represented by simple node-link JSON")
                simple_pairs.add(pair)
                continue
            keys = pairs.setdefault(pair, set())
            key = link.get("key")
            if key is None:
                # Match NetworkX's implicit integer key allocation. A later
                # explicit copy of this key would otherwise replace its rod.
                key = len(keys)
                while key in keys:
                    key += 1
            elif type(key) not in (str, int, float, bool) or (
                    isinstance(key, float) and not np.isfinite(key)):
                raise ValueError("node-link edge key must be a finite scalar")
            if key in keys:
                raise ValueError("duplicate parallel edge key in node-link JSON")
            keys.add(key)
        G = nx.node_link_graph(data, **kwargs)
    if any(degree == 0 for _, degree in G.degree):
        raise ValueError("isolated nodes cannot be reconstructed as fibers")
    return from_networkx(G, material=material)
