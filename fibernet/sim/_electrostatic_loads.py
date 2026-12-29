"""Private fixed-charge Graph-to-nodal-force candidate; not contact simulation."""
from numbers import Integral,Real
from collections.abc import Mapping
import numpy as np
from fibernet.core.structure_graph import StructureGraph
from fibernet.units import LENGTH_FACTORS
from ._electrostatic_pairs import interactions
from ._electrostatic_ground import ground_load
from ._electrostatic_collector import EPS0, sheet_load, segment_rectangle_distance

from .electrostatics import ElectrostaticLoads, ElectrostaticApproximationDiagnostics, _ApproximateElectrostaticLoads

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

def _node_positions(graph, ids, scale):
    rows=[]
    for key in ids:
        value=graph.nodes[key].position
        if np.ma.isMaskedArray(value) and np.any(np.ma.getmaskarray(value)):
            raise ValueError('masked electrostatic node position')
        raw=np.asarray(value)
        if raw.shape!=(3,) or raw.dtype.kind not in 'iuf':raise ValueError('real 3D electrostatic node position required')
        rows.append(raw)
    x=np.asarray(rows,dtype=float).reshape(len(ids),3)*scale
    if not np.isfinite(x).all() or np.max(np.abs(x),initial=0.)>1.e6:raise ValueError('node positions outside supported SI numerical range')
    return x


def electrostatic_loads(graph, charges_C, fiber_ids, *, length_unit, sheet=None, eps_r=1., grounded_slab=None, approximation_opening_angle=None):
    """Evaluate fixed charge on distinct stable-ID fibers at one geometry.

    Charge is total C per straight material segment, not C/m or DC current.
    `sheet` is (half_width_m, half_length_m, surface_C_m2), centered in XY
    at z=0. Alternatively, `grounded_slab` is (depth_m, slab_eps_r) for a
    planar dielectric over an infinite grounded conductor. Its top is z=0;
    depth zero is bare ground. The surrounding dielectric uses `eps_r`.
    Same-parent direct terms are omitted; induced terms include every image.
    The graph geometry uses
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
    charged_count=sum(c != 0.0 for c in charges.values())
    opening=None if approximation_opening_angle is None else finite(approximation_opening_angle)
    if opening is None:
        if charged_count>128:
            raise ValueError('fixed-charge evaluation supports at most 128 nonzero-charge edges')
    else:
        if not .1<=opening<=.45:raise ValueError('approximation opening angle must be in [0.1, 0.45]')
        if sheet is not None and grounded_slab is not None:raise ValueError('choose a prescribed sheet or grounded slab, not both')
        if grounded_slab is not None:
            if not isinstance(grounded_slab,(tuple,list)) or len(grounded_slab)!=2 or finite(grounded_slab[0])!=0.:raise ValueError('approximation supports only bare grounded collector')
            if not 1/6<=finite(grounded_slab[1])/eps<=6:raise ValueError('grounded slab dielectric contrast outside supported range')
            if charged_count>8192:raise ValueError('approximate grounded collector supports at most 8192 charged edges')
        elif charged_count>100000:raise ValueError('approximate free-space evaluation supports at most 100000 charged edges')
    ids=tuple(sorted(integer(k) for k in graph.nodes)); rows={k:i for i,k in enumerate(ids)}
    scale=LENGTH_FACTORS[length_unit]
    x=_node_positions(graph,ids,scale)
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
    if opening is not None:
        from ._electrostatic_tree import hierarchical,grounded
        sheet_force=None;sheet_energy=0.;sheet_stats=dict(collector_adaptive_segments=0,collector_quadrature_segments=0)
        if sheet is not None:
            if not isinstance(sheet,(tuple,list)) or len(sheet)!=3:raise ValueError('expected rectangular prescribed charge sheet')
            w,h,s=map(finite,sheet)
            if not 1.e-12<=min(w,h)<=max(w,h)<=1.e6 or abs(s)>1.e100 or 0<abs(s)<1.e-100:raise ValueError('sheet dimensions or charge outside supported SI range')
            if len(e):
                from ._electrostatic_sheet_batch import sheet_load_batch
                sheet_force,sheet_energy,sheet_stats=sheet_load_batch(x,e,q,rad,(w,h),s,eps)
        if len(e):
            # Preserve integer identities without narrowing unsafe raw IDs.
            rank={key:i for i,key in enumerate(sorted(set(fid)))}
            parent_rows=np.asarray([rank[key] for key in fid],dtype=np.int64)
            sid=np.arange(len(e),dtype=np.int64) # original edge keys sorted exactly above
            coefficient=1/(4*np.pi*EPS0*eps)
            lengths=np.linalg.norm(x[e[:,1]]-x[e[:,0]],axis=1)
            if np.any(lengths<1e-12):raise ValueError('charged segment length below supported SI range')
            if grounded_slab is None:
                z,U,stats=hierarchical(x[e],q,parent_rows,rad,coefficient,opening,segment_ids=sid)
            else:
                depth,slab_eps=map(finite,grounded_slab)
                if not 1/6<=slab_eps/eps<=6:raise ValueError('grounded slab dielectric contrast outside supported range')
                pad=24*np.finfo(float).eps*np.max(np.abs(x[e]),initial=0.)
                if np.any(pad>1e-4*rad) or np.any(x[e,2].min(axis=1)<rad):raise ValueError('fiber overlaps grounded collector or clearance cannot be resolved')
                z,U,reaction,stats=grounded(x[e],q,parent_rows,rad,coefficient,opening,segment_ids=sid)
            np.add.at(force,e.ravel(),z.reshape(-1,3))
            if sheet_force is not None:
                force+=sheet_force;U+=sheet_energy;reaction=-sheet_force.sum(0)
        else:
            stats=dict(exact_line_pairs=0,adaptive_line_pairs=0,approximate_line_pairs=0,far_cluster_pairs=0,abs_energy_error_bound_J=0.)
        if not np.isfinite(U) or not np.isfinite(force).all() or not np.isfinite(stats['abs_energy_error_bound_J']):raise FloatingPointError('unrepresentable approximate electrostatics')
        diag=ElectrostaticApproximationDiagnostics(opening,stats['exact_line_pairs'],stats['adaptive_line_pairs'],stats['approximate_line_pairs'],stats['far_cluster_pairs'],stats['abs_energy_error_bound_J'],sheet_stats['collector_adaptive_segments'],sheet_stats['collector_quadrature_segments'])
        force.setflags(write=False);reaction.setflags(write=False)
        return _ApproximateElectrostaticLoads(ids,force,float(U),reaction,diag)
    if sheet is not None and grounded_slab is not None:
        raise ValueError('choose a prescribed sheet or grounded slab, not both')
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
    if grounded_slab is not None:
        if not isinstance(grounded_slab,(tuple,list)) or len(grounded_slab)!=2:
            raise ValueError('expected grounded slab depth and relative permittivity')
        depth, slab_eps = map(finite,grounded_slab)
        contrast=slab_eps/eps
        if not (depth==0. or 1.e-12<=depth<=1.e3) or not 1/6<=contrast<=6:
            raise ValueError('grounded slab thickness or dielectric contrast outside supported range')
        if len(e):
            pad=24*np.finfo(float).eps*np.max(np.abs(x[e]),initial=0.)
            low=x[e,2].min(axis=1)
            if np.any(low<1.e-12) or np.any(pad>1.e-4*rad) or np.any(low<rad-pad):
                raise ValueError('fiber overlaps grounded slab or clearance cannot be resolved')
            force,U=ground_load(x,e,q,depth,contrast,1/(4*np.pi*EPS0*eps))
            reaction=-force.sum(0)
    f,u,_,_=interactions(x,e,q,rad,fid,1/(4*np.pi*EPS0*eps))
    force+=f;U+=u
    if not np.isfinite(U) or not np.isfinite(force).all():raise FloatingPointError('unrepresentable electrostatic result')
    force.setflags(write=False);reaction.setflags(write=False)
    return ElectrostaticLoads(ids,force,float(U),reaction)
