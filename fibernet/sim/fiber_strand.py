# SPDX-License-Identifier: MIT
"""Prepare selected straight fiber spans for cohesive strand rupture."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import numpy as np
from ..core.structure_graph import StructureGraph
from .affine_sphere_contact import _id, _number
from .fiber_adhesion import MAX_NODES, MAX_EDGES


@dataclass(frozen=True)
class SeamSpan:
    parent_edge_id: int
    stencil: tuple
    physical_edges: tuple


def split_straight_spans(graph, sites):
    """Copy a graph and split declared straight spans at interior fractions.

    The second return value maps each old edge ID to its two new IDs and
    four-node seam stencil. New coincident tips remain distinct nodes.
    Callers must transfer edge-indexed material fields and assign masses
    to the new tips; the input graph is not modified.
    """
    if not isinstance(graph,StructureGraph) or graph.dimension!=3:
        raise TypeError("seam splitting requires a three-dimensional graph")
    if not isinstance(sites,Mapping) or not sites:
        raise ValueError("select stable physical edge IDs and interior fractions")
    if graph.num_nodes+2*len(sites)>MAX_NODES or graph.num_edges+len(sites)>MAX_EDGES:
        raise ValueError("split network exceeds the solver budget")
    plan=[]
    seen=set()
    for raw,fraction in sites.items():
        key=_id(raw,"seam edge ID")
        if key not in graph.edges or key in seen:
            raise ValueError("missing or repeated seam edge ID")
        seen.add(key)
        e=graph.edges[key]
        if e.internal_points is not None and len(e.internal_points):
            raise ValueError("seam input edge must be a straight span without internal points")
        t=_number(fraction,"seam fraction",lower=.1,upper=.9)
        u,v=[graph.nodes[n].position for n in (e.node_i,e.node_j)]
        x=u+t*(v-u)
        if not np.isfinite(x).all() or min(np.linalg.norm(x-u),np.linalg.norm(v-x))<1e-9:
            raise ValueError("seam tips must leave two resolved physical segments")
        plan.append((key,x))
    out=graph.copy()
    result=[]
    for key,x in sorted(plan,key=lambda row:row[0]):
        e=out.edges[key]
        left,right=e.node_i,e.node_j
        tip_l=out.add_node(x,merge=False)
        tip_r=out.add_node(x,merge=False)
        out.remove_edge(key)
        a=out.add_edge(left,tip_l,radius=e.radius,material=e.material,segments=e.segments)
        b=out.add_edge(tip_r,right,radius=e.radius,material=e.material,segments=e.segments)
        out.edges[a].metadata.update(deepcopy(e.metadata))
        out.edges[b].metadata.update(deepcopy(e.metadata))
        result.append(SeamSpan(key,(left,tip_l,tip_r,right),(a,b)))
    return out,tuple(result)
