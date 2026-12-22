# SPDX-License-Identifier: MIT
"""Candidate geometry adapter for orthogonal periodic voxel pores."""
from collections.abc import Mapping
from itertools import product
from fractions import Fraction
from numbers import Integral, Real

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.units import LENGTH_FACTORS


def rasterize_periodic_fiber_pore(graph, cell_lengths, image_shift, *, length_unit,
                                  resolution, sample_offset=(.5,.5,.5)):
    """Rasterize the union of straight circular fiber capsules (True is fluid).

    All nodes must be in the primary half-open orthogonal cell. Coordinates,
    radii and cell lengths share length_unit. Shifts are explicit signed
    lattice integers by stable edge ID, from node_i to the image of node_j;
    omitted entries are zero. Curved edges must be explicitly sampled as
    straight segments before rasterization. This is a center-inclusion mask,
    not a cut-cell, fitted-surface, or exact pore-volume calculation.
    Ambiguous near-wall sample comparisons are recomputed using exact
    rational arithmetic on the admitted binary64 geometry. The method is
    bounded to 128 million candidate samples and 200,000 exact comparisons.

    resolution is the same integer number of cells per axis (4–64).
    sample_offset specifies the fractional sampling location in each voxel
    axis, normally the center (0.5); vary it to check geometric sensitivity.
    Returns an immutable bool ndarray for solve_periodic_voxel_permeability.
    """
    if not isinstance(graph,StructureGraph) or graph.dimension!=3:
        raise TypeError("expected a 3D StructureGraph")
    if not 1<=len(graph.edges)<=2500 or not 1<=len(graph.nodes)<=2500:
        raise ValueError("raster requires 1–2500 nodes and edges")
    if type(resolution) is not int or not 4<=resolution<=64:
        raise ValueError("resolution must be an integer in 4–64")
    if not isinstance(length_unit,str) or length_unit not in LENGTH_FACTORS:
        raise ValueError("explicit length_unit required")

    def vector(value,label):
        if np.ma.isMaskedArray(value):
            raise ValueError(f"{label} cannot be masked")
        raw=np.asarray(value,dtype=object)
        if raw.shape!=(3,) or any(not isinstance(v,Real) or isinstance(v,(bool,np.bool_)) for v in raw):
            raise ValueError(f"{label} must contain three real numbers")
        try:
            out=np.asarray(raw,dtype=float)
        except (ValueError,TypeError,OverflowError) as exc:
            raise ValueError(f"{label} is not representable") from exc
        if not np.isfinite(out).all():
            raise ValueError(f"{label} must be finite")
        return out

    box=vector(cell_lengths,"cell lengths")
    offset=vector(sample_offset,"sample offset")
    if np.any(box<=0) or np.any(offset<0) or np.any(offset>=1):
        raise ValueError("positive lengths and offsets in [0,1) required")
    scale=float(max(box))
    cell=box/scale
    units=scale*LENGTH_FACTORS[length_unit]
    if min(cell)<.05 or not np.isfinite(units*units) or units*units<=0:
        raise ValueError("unrepresentable cell scale or aspect ratio over 20:1")
    if not isinstance(image_shift,Mapping):
        raise TypeError("image_shift must be an edge-ID mapping")
    shifts={}
    for key,value in image_shift.items():
        if not isinstance(key,Integral) or isinstance(key,(bool,np.bool_)) or int(key) not in graph.edges:
            raise ValueError("unknown shifted edge ID")
        if np.ma.isMaskedArray(value):
            raise ValueError("masked image shifts")
        try:
            offset_ijk=tuple(value)
        except TypeError as exc:
            raise ValueError("expected three signed image integers") from exc
        if len(offset_ijk)!=3 or any(not isinstance(s,Integral) or isinstance(s,(bool,np.bool_)) or abs(int(s))>2 for s in offset_ijk):
            raise ValueError("image shifts must be three integers in [-2,2]")
        shifts[int(key)]=tuple(map(int,offset_ijk))

    positions={}
    exact_positions={}
    for key,node in graph.nodes.items():
        position=vector(node.position,"node position")
        if np.any(position<0) or np.any(position>=box):
            raise ValueError("all nodes must be in the primary half-open cell")
        positions[key]=position/scale
        exact_positions[key]=tuple(Fraction(float(v)) for v in position)

    N=resolution
    axes=[(np.arange(N)+offset[k])*cell[k]/N for k in range(3)]
    fluid=np.ones((N,)*3,bool)
    sampled_points=0
    exact_count=0
    exact_box=tuple(Fraction(float(v)) for v in box)
    exact_offset=tuple(Fraction(float(v)) for v in offset)
    padding=256*np.finfo(float).eps

    def exact_inside(index,image,edge,shift):
        a=tuple(x+i*L for x,i,L in zip(exact_positions[edge.node_i],image,exact_box))
        b=tuple(x+(i+j)*L for x,i,j,L in zip(exact_positions[edge.node_j],image,shift,exact_box))
        v=tuple((i+o)*L/N-x for i,o,L,x in zip(index,exact_offset,exact_box,a))
        d=tuple(y-x for x,y in zip(a,b))
        dd=sum(x*x for x in d)
        dot=sum(x*y for x,y in zip(v,d))
        if dd==0:
            raise ValueError("zero-length exact capsule")
        t=min(Fraction(1),max(Fraction(0),dot/dd))
        distance2=sum((x-t*y)**2 for x,y in zip(v,d))
        return distance2<=Fraction(float(edge.radius))**2
    for key,edge in graph.edges.items():
        if edge.internal_points is not None and np.size(edge.internal_points):
            raise ValueError("subdivide curved fibers into explicit straight edges")
        a=positions[edge.node_i]
        shift=shifts.get(key,(0,0,0))
        b=positions[edge.node_j]+np.asarray(shift)*cell
        d=b-a
        d2=float(d@d)
        raw_radius=edge.radius
        if not isinstance(raw_radius,Real) or isinstance(raw_radius,(bool,np.bool_)):
            raise ValueError("radius must be a positive real number")
        radius=float(raw_radius)/scale
        if not np.isfinite(radius) or not 0<radius<=.25*min(cell) or radius*radius<=0 or not np.isfinite(d2) or d2<=0:
            raise ValueError("unresolved capsule or radius above one quarter of minimum period")
        # Consider all periodic images whose inflated bounding boxes intersect
        # sampled coordinates. Evaluate only the overlapping Cartesian block.
        lower=np.ceil((np.array([x[0] for x in axes])-np.maximum(a,b)-radius-padding)/cell).astype(int)
        upper=np.floor((np.array([x[-1] for x in axes])-np.minimum(a,b)+radius+padding)/cell).astype(int)
        for image in product(*(range(lower[k],upper[k]+1) for k in range(3))):
            start=a+np.asarray(image)*cell
            end=b+np.asarray(image)*cell
            low=np.minimum(start,end)-radius-padding
            high=np.maximum(start,end)+radius+padding
            region=tuple(slice(np.searchsorted(x,low[k],side="left"),
                               np.searchsorted(x,high[k],side="right")) for k,x in enumerate(axes))
            if any(s.start>=s.stop for s in region):
                continue
            sampled_points+=int(np.prod([s.stop-s.start for s in region],dtype=np.int64))
            if sampled_points>128_000_000:
                raise MemoryError("periodic capsule raster sample budget exceeded")
            xyz=np.stack(np.meshgrid(*(axis[s] for axis,s in zip(axes,region)),indexing="ij"),axis=-1)
            v=xyz-start
            t=np.clip(np.einsum("...k,k->...",v,d)/d2,0.,1.)
            residual=v-t[...,None]*d
            distance2=np.einsum("...k,...k->...",residual,residual)
            solid=distance2<=radius*radius
            uncertain=np.argwhere(abs(distance2-radius*radius)<=padding*(1+distance2))
            exact_count+=len(uncertain)
            if exact_count>200_000:
                raise MemoryError("periodic capsule exact-comparison budget exceeded")
            for index in uncertain:
                grid_index=tuple(s.start+int(i) for s,i in zip(region,index))
                solid[tuple(index)]=exact_inside(grid_index,image,edge,shift)
            fluid[region]&=~solid
    return np.frombuffer(fluid.tobytes(),dtype=bool).reshape(fluid.shape)
