"""Private fixed-charge Graph-to-nodal-force candidate; not contact simulation."""
from dataclasses import dataclass
from numbers import Integral,Real
from collections.abc import Mapping
import numpy as np
from fibernet.core.structure_graph import StructureGraph
from fibernet.units import LENGTH_FACTORS
from ._electrostatic_pairs import interactions
from ._electrostatic_collector import EPS0, sheet_load, segment_rectangle_distance

@dataclass(frozen=True)
class ElectrostaticLoads:
    node_ids: tuple
    forces_N: np.ndarray
    potential_J: float
    collector_reaction_N: np.ndarray

def integer(x):
    if isinstance(x,(bool,np.bool_)) or not isinstance(x,Integral) or int(x)<0:
        raise ValueError('identifiers must be exact nonnegative integers')
    return int(x)

def finite(x):
    if isinstance(x,(bool,np.bool_)) or not isinstance(x,Real):raise ValueError('expected a real number')
    try:
        y=float(x)
    except OverflowError as exc:
        raise ValueError('scalar is outside float64 range') from exc
    if not np.isfinite(y):raise ValueError('nonfinite scalar')
    return y

def electrostatic_loads(graph, charges_C, fiber_ids, *, length_unit, sheet=None, eps_r=1.):
    """Evaluate fixed charge on distinct stable-ID fibers at one geometry.

    Charge is total C per straight material segment, not C/m or DC current.
    `sheet` is (half_width_m, half_length_m, surface_C_m2), centered in XY
    at z=0. Same-parent direct terms are omitted. The graph geometry uses
    `length_unit`; output uses N and J. No contact history or geometry update.
    """
    if not isinstance(graph,StructureGraph) or graph.dimension!=3:raise ValueError('requires a 3D StructureGraph')
    if not isinstance(length_unit,str) or length_unit not in {'m','cm','mm','um','nm'}:raise ValueError('explicit length_unit required')
    if not isinstance(charges_C,Mapping) or not isinstance(fiber_ids,Mapping):raise ValueError('edge mappings required')
    charges={integer(k):finite(v) for k,v in charges_C.items()}
    if any(abs(c)>1.e100 or 0<abs(c)<1.e-100 for c in charges.values()):
        raise ValueError("charge outside supported SI numerical range")
    parent={integer(k):integer(v) for k,v in fiber_ids.items()}
    if charges.keys()!=parent.keys() or any(i not in graph.edges for i in charges):
        raise ValueError('charge and fiber ID maps must cover same known edges')
    eps=finite(eps_r)
    if not 1.e-6<=eps<=1.e6:raise ValueError('relative permittivity outside supported SI numerical range')
    if len(charges)>128:raise ValueError('candidate supports at most 128 specified edges')
    ids=tuple(sorted(integer(k) for k in graph.nodes)); rows={k:i for i,k in enumerate(ids)}
    scale=LENGTH_FACTORS[length_unit]
    x=np.asarray([graph.nodes[k].position for k in ids],float).reshape(len(ids),3)*scale
    if not np.isfinite(x).all() or np.max(np.abs(x),initial=0.)>1.e6:raise ValueError('node positions outside supported SI numerical range')
    force=np.zeros_like(x);reaction=np.zeros(3);U=0.
    e=[];q=[];r=[];fid=[]
    for key in sorted(charges):
        edge=graph.edges[key];i,j=rows[integer(edge.node_i)],rows[integer(edge.node_j)]
        if i==j or np.linalg.norm(x[j]-x[i])<=0:raise ValueError('degenerate geometry')
        if edge.internal_points is not None and np.size(edge.internal_points):
            raise ValueError('subdivide curved edges explicitly before using the straight-line model')
        rad=finite(edge.radius)*scale
        if not 1.e-12<=rad<=1.e6:raise ValueError('radius outside supported SI numerical range')
        if charges[key]:
            e.append((i,j));r.append(rad);q.append(charges[key]);fid.append(parent[key])
    e=np.asarray(e,dtype=int).reshape(-1,2);q=np.asarray(q);rad=np.asarray(r)
    if sheet is not None:
        if not isinstance(sheet,(tuple,list)) or len(sheet)!=3:raise ValueError('expected rectangular prescribed charge sheet')
        w,h,s=map(finite,sheet)
        if not 1.e-12<=min(w,h)<=max(w,h)<=1.e6 or abs(s)>1.e100 or 0<abs(s)<1.e-100:
            raise ValueError('sheet dimensions or charge outside supported SI numerical range')
        if len(e) and np.any(x[e,2]<1.e-12):
            raise ValueError('charged segment below supported sheet height')
        pad=24*np.finfo(float).eps*max(w,h,np.max(np.abs(x[e]),initial=0.))
        for ab,radius in zip(e,rad):
            if pad>1.e-4*radius:raise ValueError('coordinate precision cannot resolve sheet clearance')
            if segment_rectangle_distance(*x[ab],(w,h))<radius-pad:raise ValueError('fiber overlaps the finite sheet')
        if len(e) and s:
            force,U=sheet_load(x,e,q,(w,h),s,eps_r=eps);reaction=-force.sum(0)
    f,u,_,_=interactions(x,e,q,rad,fid,1/(4*np.pi*EPS0*eps))
    force+=f;U+=u
    if not np.isfinite(U) or not np.isfinite(force).all():raise FloatingPointError('unrepresentable electrostatic result')
    force.setflags(write=False);reaction.setflags(write=False)
    return ElectrostaticLoads(ids,force,float(U),reaction)
