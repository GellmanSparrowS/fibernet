"""Dense reference cell calculation for linear, axial-only periodic trusses."""
from collections.abc import Mapping
from numbers import Integral, Real
from fractions import Fraction

import numpy as np

from fibernet.core.structure_graph import StructureGraph, _reject_temporal_values
from fibernet.units import LENGTH_FACTORS


def _exact_geometric_rank(graph, nodes, edge_arcs, box_input, d):
    """Bounded exact rank of represented binary coordinates (not measured geometry)."""
    if len(edge_arcs)>64 or d*len(nodes)>192:
        raise ValueError("rank certification exceeds reference size")
    F=lambda z: Fraction(float(z))
    columns = {v:i*d for i,v in enumerate(nodes)}
    b = [F(v) for v in box_input]
    pivots = {}
    for a,c,shift in edge_arcs:
        delta = [F(graph.nodes[c].position[k])-F(graph.nodes[a].position[k])+b[k]*int(shift[k])
                 for k in range(d)]
        row = [Fraction(0)]*(d*len(nodes))
        for k,x in enumerate(delta):
            row[columns[a]+k]-=x
            row[columns[c]+k]+=x
        for j,normalized in sorted(pivots.items()):
            if row[j]:
                q=row[j]
                for k in range(j,len(row)):
                    row[k]-=q*normalized[k]
        j=next((k for k,z in enumerate(row) if z),None)
        if j is not None:
            v=row[j]
            row=[z/v for z in row]
            if max((abs(z.numerator).bit_length()+z.denominator.bit_length() for z in row),default=0)>4096:
                raise ValueError("rank certificate arithmetic exceeds reference budget")
            pivots[j]=row
    return len(pivots)


def periodic_truss_stiffness(graph, box, axial_rigidity_N, image_shift, *, length_unit):
    """Solve periodic microscopic equilibrium under engineering Voigt strain.

    Image shifts translate node_j relative to node_i in the orthogonal cell.
    The edge IDs are stable and the cell/positions share length_unit.
    Returns relaxed stiffness, stress-derived stiffness, rank and diagnostics.
    Two-dimensional values are in N/m, three-dimensional values are in Pa.
    """
    if not isinstance(graph, StructureGraph) or graph.dimension not in (2, 3):
        raise ValueError("expected a 2D or 3D StructureGraph")
    d = graph.dimension
    if not isinstance(length_unit, str) or length_unit not in LENGTH_FACTORS:
        raise ValueError("explicit length unit required")
    scale = LENGTH_FACTORS[length_unit]
    if np.ma.isMaskedArray(box) or (isinstance(box, (list, tuple))
            and any(np.ma.isMaskedArray(row) for row in box)):
        raise ValueError("unmasked box periods required")
    _reject_temporal_values(box, "periodic truss box")
    raw_box = np.asarray(box, dtype=object)
    if raw_box.shape != (d,) or any(not isinstance(v,Real) or isinstance(v,(bool,np.bool_,np.datetime64,np.timedelta64)) for v in raw_box):
        raise ValueError("box must contain real periods")
    box_input = raw_box.astype(float)
    box = box_input * scale
    if box.shape != (d,) or not np.all(np.isfinite(box)) or np.any(box <= 0.):
        raise ValueError("box must give positive SI periods")
    if np.any(box < 1e-12) or np.any(box > 1e6):
        raise ValueError("cell periods outside supported SI range")
    volume = float(np.prod(box))
    if not isinstance(axial_rigidity_N, Mapping) or not isinstance(image_shift, Mapping):
        raise TypeError("expected stable edge-ID mappings")
    edges, nodes = sorted(graph.edges), sorted(graph.nodes)
    if any(not isinstance(k, Integral) or isinstance(k, (bool, np.bool_, np.datetime64, np.timedelta64))
           for m in (axial_rigidity_N, image_shift) for k in m):
        raise ValueError("edge IDs must be exact integers")
    if not edges or set(axial_rigidity_N) != set(edges) or set(image_shift) - set(edges):
        raise ValueError("edge mappings do not match graph")
    m, n = len(edges), d * len(nodes)
    if max(m, n) > 2048 or m*n > 262144 or m*n*min(m,n) > 5e7:
        raise ValueError("dense reference problem exceeds supported size")
    rows = {k: i*d for i, k in enumerate(nodes)}
    B = np.zeros((m, n))
    topology = {node: [] for node in nodes}
    weights = np.empty(m)
    directions = np.empty((m,d))
    edge_arcs = []
    order = ((0, 0), (1, 1), (0, 1)) if d == 2 else (
        (0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    G = np.zeros((m, len(order)))
    for row, k in enumerate(edges):
        e = graph.edges[k]
        if e.internal_points is not None and np.size(e.internal_points):
            raise ValueError("use explicit straight edges")
        try:
            shift = tuple(image_shift.get(k, (0,)*d))
        except TypeError as exc:
            raise ValueError("expected integer image shift") from exc
        if len(shift) != d or any(not isinstance(i, Integral) or
                isinstance(i, (bool, np.bool_, np.datetime64, np.timedelta64)) or abs(i)>2**30 for i in shift):
            raise ValueError("expected bounded integer image shift")
        _reject_temporal_values(graph.nodes[e.node_i].position, "periodic truss node position")
        _reject_temporal_values(graph.nodes[e.node_j].position, "periodic truss node position")
        pi = np.asarray(graph.nodes[e.node_i].position, float)
        pj = np.asarray(graph.nodes[e.node_j].position, float)
        if (pi.shape != (3,) or pj.shape != (3,) or not np.isfinite(pi).all()
                or not np.isfinite(pj).all() or (d == 2 and pi[2] != pj[2])):
            raise ValueError("invalid coordinates for cell dimension")
        # Cancel integer cell re-representations before converting
        # to SI, using exact represented coordinates to retain small edges.
        delta = np.array([float(Fraction(float(pj[k]))-Fraction(float(pi[k]))
                      + Fraction(float(box_input[k]))*int(shift[k]))*scale for k in range(d)])
        L = float(np.linalg.norm(delta))
        raw = axial_rigidity_N[k]
        if not isinstance(raw, Real) or isinstance(raw, (bool, np.bool_, np.datetime64, np.timedelta64)):
            raise ValueError("EA must be positive and finite")
        EA = float(raw)
        if not 1e-12 <= L <= 1e6 or not 1e-24 <= EA <= 1e24:
            raise ValueError("length or EA outside supported SI range")
        t = delta / L
        alpha = np.sqrt(EA) / np.sqrt(L)
        i, j = rows[e.node_i], rows[e.node_j]
        weights[row] = alpha
        directions[row] = t
        edge_arcs.append((e.node_i,e.node_j,tuple(int(v) for v in shift)))
        topology[e.node_i].append((e.node_j,row,tuple(int(v) for v in shift)))
        topology[e.node_j].append((e.node_i,row,tuple(-int(v) for v in shift)))
        B[row, i:i+d] -= alpha*t
        B[row, j:j+d] += alpha*t
        G[row] = np.sqrt(EA)*np.sqrt(L)*np.array([t[p]*t[q] for p,q in order])
    if not np.isfinite(B).all() or not np.isfinite(G).all():
        raise ValueError("weighted truss operators outside numeric range")
    # Decompose quotient-graph components: a floating stiff component
    # cannot determine the numerical scale of a separate soft load path.
    C = np.zeros((len(order),len(order)))
    S = C.copy()
    rank = 0
    eq = hm = 0.
    remaining = set(nodes)
    while remaining:
        root = min(remaining)
        lifts = {root:(0,)*d}
        stack = [root]
        members = set()
        winding = False
        while stack:
            u = stack.pop()
            for v,row,shift in topology[u]:
                members.add(row)
                proposed = tuple(a+b for a,b in zip(lifts[u],shift))
                if v not in lifts:
                    lifts[v] = proposed
                    stack.append(v)
                elif lifts[v] != proposed:
                    winding = True
        remaining.difference_update(lifts)
        if not members:
            continue
        ii = sorted(members)
        jj = [rows[v]+k for v in sorted(lifts) for k in range(d)]
        b = B[np.ix_(ii,jj)]
        g = G[ii]
        unweighted = b/weights[ii,None]
        sigma0 = np.linalg.svd(unweighted,compute_uv=False)
        # Rank ambiguity is a rejected input rather than a silently lost
        # soft mode. For a truly free component, no winding means exactly
        # zero effective response irrespective of its absolute rigidity.
        if sigma0.size and sigma0[0]:
            ratios = sigma0/sigma0[0]
            r = int(np.count_nonzero(ratios>=1e-8))
        else:
            r = 0
        exact_rank = _exact_geometric_rank(graph,sorted(lifts),
                                           [edge_arcs[i] for i in ii],box_input,d)
        rank += exact_rank
        if not winding or exact_rank == len(ii):
            # For full row rank, there is an admissible first-order relaxed
            # displacement for any strain; this does not imply finite-strain
            # compliance or reliable microscopic displacements near a mechanism.
            continue
        if exact_rank != r:
            raise ValueError("geometric rank is numerically unresolved")
        U,sigma,_ = np.linalg.svd(b,full_matrices=True)
        if r and (sigma[r-1] < 1e-8*sigma[0] or
                (r<len(sigma) and sigma[r] > 1e-12*sigma[0])):
            raise ValueError("weighted equilibrium rank is numerically unresolved")
        # A node-representative gauge can move the imposed macrostrain
        # to non-tree winding edges without changing the cell minimum.
        # This avoids cancelling the affine displacement of a dangling
        # stiff member against the unconstrained microscopic response.
        boundary = np.empty_like(g)
        for local,row in enumerate(ii):
            u,v,shift = edge_arcs[row]
            jump = box*np.array([s+a-b for s,a,b in zip(shift,lifts[u],lifts[v])])
            t = directions[row]
            boundary[local] = weights[row]*np.array([
                t[p]*jump[q] if p==q else .5*(t[p]*jump[q]+t[q]*jump[p])
                for p,q in order])
        null = U[:,r:]
        projected = null.T@boundary
        residual = null@projected
        ci = projected.T@projected/volume
        si = boundary.T@residual/volume
        eq_scale = np.linalg.norm(b)*np.linalg.norm(boundary)
        ei = np.linalg.norm(b.T@residual)/eq_scale if eq_scale else 0.
        ci_scale = np.linalg.norm(ci)
        # Test stress and energy on this component's relaxed scale, while
        # allowing exactly zero projection. Near-zero unresolved modes fail.
        hi = np.linalg.norm(si-ci)/ci_scale if ci_scale else 0.
        if ei > 1e-10 or hi > 1e-7:
            raise ValueError("cell equilibrium or energy consistency unresolved")
        C += ci
        S += si
        eq,hm=max(eq,ei),max(hm,hi)
    if not np.isfinite(C).all() or not np.isfinite(S).all() or not np.isfinite(eq+hm):
        raise FloatingPointError("unrepresentable stiffness or residual")
    return C, S, rank, {"equilibrium_relative":float(eq),"hill_mandel_relative":float(hm),
                       "rank":int(rank),"affine_stiffness":G.T@G/volume}
