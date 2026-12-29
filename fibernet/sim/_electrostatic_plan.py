"""Private prepared straight-line charge approximation; frozen geometry
decisions preserve an energy derivative inside a guarded deformation window."""
from dataclasses import dataclass,field
from typing import Tuple
import numpy as np
from fibernet.core.structure_graph import StructureGraph
from fibernet.units import LENGTH_FACTORS
from ._electrostatic_collector import EPS0
from ._electrostatic_loads import integer,finite,_node_positions
from .electrostatics import (
    GroundedPlanarCollector,PrescribedChargeSheet,ElectrostaticLoads,ElectrostaticApproximationDiagnostics,
    _ApproximateElectrostaticLoads,
)
from ._electrostatic_frozen_tree import hierarchical

def _geometry(graph,ids,edge_spec,scale):
    if not isinstance(graph,StructureGraph) or graph.dimension!=3:
        raise ValueError("requires a 3D StructureGraph")
    if tuple(sorted(integer(k) for k in graph.nodes))!=ids:raise ValueError("prepared electrostatics node IDs changed")
    x=_node_positions(graph,ids,scale)
    for key,a,b,rad in edge_spec:
        if key not in graph.edges:raise ValueError("prepared electrostatics charged edge removed")
        edge=graph.edges[key]
        if integer(edge.node_i)!=a or integer(edge.node_j)!=b or finite(edge.radius)*scale!=rad:raise ValueError("prepared electrostatics charged edge identity changed")
        if edge.internal_points is not None and np.size(edge.internal_points):raise ValueError("prepared electrostatics requires straight edges")
    return x

def _assemble_result(ids,x,edges,q,rad,bare,sheet,opening,F,U,stats):
    n=len(edges);reflection=np.array([1.,1.,-1.])
    if bare:
        z=.5*(F[:n]+F[n:]*reflection);U*=.5;reaction=-z.sum((0,1));energy_bound=.5*stats['abs_energy_error_bound_J']
    else:z=F;reaction=np.zeros(3);energy_bound=stats['abs_energy_error_bound_J']
    force=np.zeros_like(x);np.add.at(force,edges.ravel(),z.reshape(-1,3))
    sheet_stats=dict(collector_adaptive_segments=0,collector_quadrature_segments=0)
    if sheet is not None:
        from ._electrostatic_sheet_batch import sheet_load_batch
        w,h,s,eps=sheet;sf,su,sheet_stats=sheet_load_batch(x,edges,q,rad,(w,h),s,eps);force+=sf;U+=su;reaction=-sf.sum(0)
    force=np.frombuffer(force.tobytes(),dtype=np.float64).reshape(force.shape);reaction=np.frombuffer(reaction.tobytes(),dtype=np.float64).reshape(reaction.shape)
    if not np.isfinite(force).all() or not np.isfinite(U) or not np.isfinite(energy_bound):raise FloatingPointError("unrepresentable prepared electrostatics")
    diag=ElectrostaticApproximationDiagnostics(opening,stats['exact_line_pairs'],stats.get('adaptive_line_pairs',0),stats['approximate_line_pairs'],stats['far_cluster_pairs'],energy_bound,sheet_stats['collector_adaptive_segments'],sheet_stats['collector_quadrature_segments'])
    return _ApproximateElectrostaticLoads(ids,force,float(U),reaction,diag)


@dataclass(frozen=True)
class PreparedElectrostaticLoads:
    """Caller-owned fixed-charge plan; reprepare if the geometry guard rejects."""
    node_ids: Tuple[int,...]
    _edge_spec: tuple=field(repr=False)
    _edges: np.ndarray=field(repr=False)
    _scale: float
    _charge: np.ndarray=field(repr=False)
    _parents: np.ndarray=field(repr=False)
    _radius: np.ndarray=field(repr=False)
    _collector: bool
    _sheet: object=field(repr=False)
    _coefficient: float
    _opening: float
    _plan: dict=field(repr=False)
    _reference_seg: np.ndarray=field(repr=False)
    _reference_result: ElectrostaticLoads=field(repr=False)

    def evaluate(self, graph):
        """Evaluate on the same charged-edge topology, with frozen tree decisions."""
        x=_geometry(graph,self.node_ids,self._edge_spec,self._scale)
        seg=x[self._edges]
        if np.array_equal(seg,self._reference_seg):return self._reference_result
        if len(seg)==0:raise ValueError("prepared plan requires nonzero charge")
        if np.any(np.linalg.norm(seg[:,1]-seg[:,0],axis=1)<1e-12):raise ValueError("charged segment length below supported SI range")
        n=len(seg);q=self._charge;parents=self._parents;rad=self._radius
        reflection=np.array([1.,1.,-1.])
        if self._collector:
            if np.any(seg[:,:,2].min(1)<rad):raise ValueError("prepared graph overlaps grounded collector")
            total_parent=int(parents.max())+1
            xyz=np.concatenate((seg,seg*reflection));qq=np.r_[q,-q];pp=np.r_[parents,parents+total_parent];rr=np.r_[rad,rad]
        else:xyz=seg;qq=q;pp=parents;rr=rad
        try:F,U,stats=hierarchical(xyz,qq,pp,rr,self._coefficient,segment_ids=np.arange(len(xyz),dtype=np.int64),plan=self._plan)
        except ValueError as exc:raise ValueError("prepared electrostatics deformation or work guard; reprepare or check geometry: "+str(exc)) from exc
        return _assemble_result(self.node_ids,x,self._edges,q,rad,self._collector,self._sheet,self._opening,F,U,stats)

def prepare(graph,charges,parents,*,length_unit,collector,eps_r,opening):
    from collections.abc import Mapping
    if not isinstance(graph,StructureGraph) or graph.dimension!=3:raise ValueError("requires a 3D StructureGraph")
    if not isinstance(length_unit,str) or length_unit not in {'m','cm','mm','um','nm'}:raise ValueError("explicit length_unit required")
    if not isinstance(charges,Mapping) or not isinstance(parents,Mapping):raise ValueError("edge mappings required")
    qmap={integer(k):finite(v) for k,v in charges.items()};fmap={integer(k):integer(v) for k,v in parents.items()}
    if qmap.keys()!=fmap.keys() or any(k not in graph.edges for k in qmap):raise ValueError("same known edge IDs required")
    if any(abs(v)>1e100 or 0<abs(v)<1e-100 for v in qmap.values()):raise ValueError("charge outside supported SI range")
    opening=finite(opening);eps=finite(eps_r)
    if not .1<=opening<=.45 or not 1e-6<=eps<=1e6:raise ValueError("invalid approximation opening angle or permittivity")
    bare=isinstance(collector,GroundedPlanarCollector);sheet=None
    if isinstance(collector,PrescribedChargeSheet):
        w=finite(collector.half_width_m);h=finite(collector.half_length_m);s=finite(collector.surface_charge_C_per_m2)
        if not 1e-12<=min(w,h)<=max(w,h)<=1e6 or abs(s)>1e100 or 0<abs(s)<1e-100:raise ValueError("invalid prepared charge sheet")
        sheet=(w,h,s,eps)
    elif collector is not None and not bare:raise ValueError("unsupported prepared collector")
    if bare and (finite(collector.dielectric_thickness_m)!=0 or not 1/6<=finite(collector.dielectric_relative_permittivity)/eps<=6):raise ValueError("prepared approximation supports only bare grounded collector")
    scale=LENGTH_FACTORS[length_unit];ids=tuple(sorted(integer(k) for k in graph.nodes));rows={i:j for j,i in enumerate(ids)}
    spec=[];edges=[];charges=[];owners=[];rad=[]
    for key in sorted(qmap):
        e=graph.edges[key];a,b=integer(e.node_i),integer(e.node_j);r=finite(e.radius)*scale
        if a==b or not 1e-12<=r<=1e6:raise ValueError("invalid charged edge")
        if e.internal_points is not None and np.size(e.internal_points):raise ValueError("prepared electrostatics requires straight edges")
        if qmap[key]:
            spec.append((key,a,b,r));edges.append((rows[a],rows[b]));charges.append(qmap[key]);owners.append(fmap[key]);rad.append(r)
    n=len(charges)
    if not 1<=n<=8192:raise ValueError("prepared approximation supports 1 to 8192 charged edges")
    rank={x:i for i,x in enumerate(sorted(set(owners)))};owners=np.array([rank[x] for x in owners],dtype=np.int64);edges=np.asarray(edges,dtype=np.int64);charges=np.asarray(charges);rad=np.asarray(rad)
    x=_geometry(graph,ids,spec,scale);seg=x[edges];reflection=np.array([1.,1.,-1.])
    if bare:
        if np.any(seg[:,:,2].min(1)<rad):raise ValueError("prepared graph overlaps grounded collector")
        xyz=np.concatenate((seg,seg*reflection));qq=np.r_[charges,-charges];pp=np.r_[owners,owners+int(owners.max())+1];rr=np.r_[rad,rad]
    else:xyz=seg;qq=charges;pp=owners;rr=rad
    coefficient=1/(4*np.pi*EPS0*eps)
    F,U,stats,plan=hierarchical(xyz,qq,pp,rr,coefficient,.8*opening,segment_ids=np.arange(len(xyz),dtype=np.int64),return_plan=True)
    plan['max_eval_opening']=opening;plan['max_leaf_opening']=.14
    ref=_assemble_result(ids,x,edges,charges,rad,bare,sheet,opening,F,U,stats)
    for a in (edges,charges,owners,rad,seg):a.setflags(write=False)
    return PreparedElectrostaticLoads(ids,tuple(spec),edges,scale,charges,owners,rad,bare,sheet,coefficient,opening,plan,seg,ref)
