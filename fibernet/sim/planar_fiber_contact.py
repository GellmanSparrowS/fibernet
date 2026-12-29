# SPDX-License-Identifier: MIT
"""Conservative distributed soft contact of straight fibers with an infinite plane.

This is a fixed-pose force evaluator, not a time integrator or a hard-contact
constraint. The cohesive density matches the existing quintic interface law.
"""
from dataclasses import dataclass
from collections.abc import Mapping
from numbers import Integral,Real
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from fibernet.core.structure_graph import StructureGraph
from fibernet.units import LENGTH_FACTORS
from ._roundoff import _require_gradual_underflow

_MAX_EDGES=1_100_000
_X,_W=leggauss(3)

@dataclass(frozen=True)
class PlanarContactResult:
    """Conservative surface force/energy in stable sorted node-ID order (SI).

    Length diagnostics are integrated over reference line length, not surface
    area. Positive within-range length does not imply penalty penetration.
    """
    node_ids: tuple[int,...]
    forces_N: np.ndarray
    plane_reaction_N: np.ndarray
    energy_J: float
    repulsive_energy_J: float
    cohesive_energy_J: float
    minimum_surface_gap_m: float
    contact_reference_length_m: float
    adhesive_reference_length_m: float

def _scalar(v,name,lo,hi):
    if type(v) is float:
        if not math.isfinite(v) or not lo<=v<=hi:raise ValueError(f"{name} outside admitted range")
        return v
    if np.ma.isMaskedArray(v) or np.ma.is_masked(v) or (isinstance(v,np.generic) and v.dtype.kind not in "iuf") or isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,float,np.integer,np.floating)):raise ValueError(f'{name} must be a real scalar')
    try:x=float(v)
    except (OverflowError,ValueError) as exc:raise ValueError(f'{name} outside float64') from exc
    if not np.isfinite(x) or not lo<=x<=hi or (v!=0 and x==0) or (isinstance(v,Integral) and int(x)!=int(v)):raise ValueError(f'{name} outside admitted range')
    return x

def _id(v):
    if type(v) is int:
        if v<0:raise ValueError("stable IDs must be nonnegative exact integers")
        return v
    if np.ma.isMaskedArray(v) or np.ma.is_masked(v) or (isinstance(v,np.generic) and v.dtype.kind not in "iu") or isinstance(v,(bool,np.bool_)) or not isinstance(v,Integral) or int(v)<0:raise ValueError('stable IDs must be nonnegative exact integers')
    return int(v)

def _vector(v,name,scale=1.):
    if np.ma.isMaskedArray(v):raise ValueError(f'{name} cannot be masked')
    if not isinstance(v,(tuple,list,np.ndarray)):raise ValueError(f'{name} requires an ordered vector')
    if isinstance(v,np.ndarray) and v.shape!=(3,):raise ValueError(f'{name} requires three components')
    try: valid=len(v)==3 and not isinstance(v,(str,bytes))
    except TypeError:valid=False
    if not valid:raise ValueError(f'{name} requires three components')
    a=np.array([_scalar(x,name,-1/scale,1/scale) for x in v])*scale
    if not np.isfinite(a).all():raise ValueError(f'{name} invalid coordinates')
    return a

def _positions(values,name,scale=1.):
    # StructureGraph's ordinary positions are exact ndarray binary64 rows.
    # Validate their shape/type first, then check bounds in one vectorized
    # operation. Any other representation takes the existing strict route.
    rows=list(values)
    if all(type(v) is np.ndarray and v.dtype==np.float64 and v.shape==(3,) for v in rows):
        a=np.asarray(rows,dtype=np.float64).reshape(-1,3)
        if not np.isfinite(a).all() or np.any(abs(a)>1/scale):raise ValueError(f'{name} invalid coordinates')
        a=a*scale
        if not np.isfinite(a).all():raise ValueError(f'{name} invalid coordinates')
        return a
    return np.asarray([_vector(v,name,scale) for v in rows])

def _map_parameter(value,edges,name,lo,hi):
    if isinstance(value,Mapping):
        values={_id(k):_scalar(v,name,lo,hi) for k,v in value.items()}
        if values.keys()!=set(edges):raise ValueError(f'{name} mapping must exactly cover snapshotted edge IDs')
        return np.array([values[k] for k in edges])
    return np.full(len(edges),_scalar(value,name,lo,hi))

def _seal(a):
    return np.frombuffer(np.ascontiguousarray(a).tobytes(),dtype=a.dtype).reshape(a.shape)

def _plane_terms(g0,g1,reach,work,stiffness,*,tangent=False):
    """Exact-in-real-arithmetic 3-point GL on each polynomial interval.

    Existing cohesive_interface.cohesive_density quintic, plus quadratic
    penalty density. Derivatives are densities with respect to gap. Split at
    both boundaries to avoid integrating across a branch with a fixed rule.
    """
    dg=g1-g0;roots=[]
    for level in (np.zeros_like(reach),reach):
        roots.append(np.clip(np.divide(level-g0,dg,out=np.zeros_like(dg),where=dg!=0),0.,1.))
    knots=np.sort(np.column_stack((np.zeros_like(g0),*roots,np.ones_like(g0))),axis=1);lo=knots[:,:-1];width=np.diff(knots,axis=1)
    x=lo[:,:,None]+.5*(1+_X)*width[:,:,None];weight=.5*_W*width[:,:,None];g=g0[:,None,None]+dg[:,None,None]*x
    t=np.clip(g/reach[:,None,None],0.,1.);w=work[:,None,None];ell=reach[:,None,None];k=stiffness[:,None,None];gc=np.minimum(g,0.)
    rp=.5*k*gc**2;co=-w*(1-t)**3*(1+3*t+6*t*t)
    d=k*gc+30*w/ell*t*t*(1-t)**2
    f=-np.stack((np.sum(weight*d*(1-x),axis=(1,2)),np.sum(weight*d*x,axis=(1,2))),axis=1)
    midpoint=g0[:,None]+dg[:,None]*(lo+.5*width)
    out=(np.sum(weight*rp,axis=(1,2)),np.sum(weight*co,axis=(1,2)),f,np.sum(width*(midpoint<0),axis=1),np.sum(width*(midpoint<reach[:,None])*(work[:,None]>0),axis=1))
    if tangent:
        # Work-dual local gap tangent; not a global stability certificate.
        curvature=np.where(g<0.,k,np.where(g<ell,60*w/ell**2*t*(1-t)*(1-2*t),0.))
        shape=np.stack((1-x,x),axis=-1);H=np.einsum('eij,eij,eija,eijb->eab',weight,curvature,shape,shape)
        return (*out,H)
    return out

class PlanarFiberContact:
    """Detached reference geometry and conservative plane surface parameters.

    Plane is n·x=offset_m in global SI. Supply unit normal n pointing to the
    admissible side. Graph positions/radii use explicit length_unit. The
    current pose is a stable-ID mapping in metres, or an unmasked binary64
    (N,3) array in node_ids order. Parameters are scalars or complete stable
    edge-ID maps, not area adhesion: work_per_length_J_per_m multiplies the
    undeformed line length; repulsion_stiffness_J_per_m3 multiplies squared
    negative gap per unit reference length. The quintic cohesive branch
    uses the existing experimental interface density. No tangential friction,
    beam rotations, collision sweep, finite plate edges, adhesion kinetics,
    charge or constitutive temperature dependence is implied.
    """
    def __init__(self,graph,*,length_unit,normal=(0.,0.,1.),offset_m=0.,repulsion_stiffness_J_per_m3,work_per_length_J_per_m=0.,interaction_range_m=1e-6):
        if not isinstance(graph,StructureGraph) or graph.dimension!=3:raise ValueError('requires a 3D StructureGraph')
        if not isinstance(length_unit,str) or length_unit not in ('m','cm','mm','um','nm'):raise ValueError('explicit length_unit required')
        if not 1<=len(graph.edges)<=_MAX_EDGES or not 2<=len(graph.nodes)<=2*_MAX_EDGES:raise ValueError('plane contact graph exceeds resource domain')
        scale=LENGTH_FACTORS[length_unit];self._node_ids=tuple(sorted(_id(k) for k in graph.nodes));self._edge_ids=tuple(sorted(_id(k) for k in graph.edges));row={k:i for i,k in enumerate(self._node_ids)}
        n=_vector(normal,'plane normal');norm=np.linalg.norm(n)
        if abs(norm-1.)>1e-12:raise ValueError('normal must be a unit vector')
        self._normal=_seal(n/norm);self._offset=_scalar(offset_m,'plane offset',-1.,1.)
        if any(_id(graph.nodes[k].node_id)!=k for k in self._node_ids):raise ValueError('graph node identity mismatch')
        self._reference=_seal(_positions((graph.nodes[k].position for k in self._node_ids),'graph position',scale))
        ep=[];rad=[]
        for k in self._edge_ids:
            edge=graph.edges[k]
            if _id(edge.edge_id)!=k:raise ValueError('graph edge identity mismatch')
            if edge.internal_points is not None and np.size(edge.internal_points):raise ValueError('subdivide curved edges explicitly')
            a,b=_id(edge.node_i),_id(edge.node_j)
            if a==b or a not in row or b not in row:raise ValueError('invalid segment endpoints')
            ep.append((row[a],row[b]));rad.append(_scalar(edge.radius,'radius',1e-9/scale,.025/scale)*scale)
        self._edges=_seal(np.asarray(ep,dtype=np.intp));self._radii=_seal(np.asarray(rad));seg=self._reference[self._edges];self._length=_seal(np.linalg.norm(seg[:,1]-seg[:,0],axis=1))
        if np.any(self._length<1e-8) or np.any(self._length>.5):raise ValueError('reference length outside admitted domain')
        self._k=_seal(_map_parameter(repulsion_stiffness_J_per_m3,self._edge_ids,'repulsion stiffness',1e-9,1e12));self._w=_seal(_map_parameter(work_per_length_J_per_m,self._edge_ids,'work per length',0.,1.));self._reach=_seal(_map_parameter(interaction_range_m,self._edge_ids,'interaction range',1e-9,.01))
        if np.any((self._w>0.)&(self._w<1e-100)):raise ValueError('work per length too small for the supported numerical domain')
    @property
    def node_ids(self):return self._node_ids
    @property
    def edge_ids(self):return self._edge_ids
    def evaluate(self,positions_m=None):
        _require_gradual_underflow()
        if positions_m is None:x=self._reference
        elif isinstance(positions_m,Mapping):
            if {_id(k) for k in positions_m}!=set(self._node_ids):raise ValueError('pose must exactly map snapshotted node IDs')
            x=_positions((positions_m[k] for k in self._node_ids),'pose position')
        elif isinstance(positions_m,np.ndarray):
            if (positions_m.dtype!=np.float64 or positions_m.shape!=(len(self._node_ids),3) or np.ma.isMaskedArray(positions_m)):raise ValueError('expected unmasked binary64 pose in node_ids order')
            x=np.asarray(positions_m)
        else:raise ValueError('expected stable-ID mapping or binary64 pose array')
        if not np.isfinite(x).all() or np.max(abs(x),initial=0.)>1.:raise ValueError('pose outside SI domain')
        f=np.zeros_like(x);rp=co=cl=al=0.;min_gap=np.inf
        signed=x@self._normal-self._offset
        for at in range(0,len(self._edges),4096):
            sl=slice(at,min(at+4096,len(self._edges)));e=self._edges[sl];L=self._length[sl];seg=x[e];r=self._radii[sl];reach=self._reach[sl];w=self._w[sl];k=self._k[sl]
            # A conservative represented-coordinate scale guard, plus length
            # /penetration domain checks. No silent clamping of physical gap.
            pad=32*np.finfo(float).eps*max(abs(self._offset),np.max(abs(seg),initial=0.),np.max(r))
            if np.any(pad>1e-6*np.minimum(reach,r)):raise ValueError('coordinate precision cannot resolve surface range')
            ratio=np.linalg.norm(seg[:,1]-seg[:,0],axis=1)/L
            if np.any(ratio<.66) or np.any(ratio>1.25):raise ValueError('current/reference edge length outside [0.66,1.25]')
            g=signed[e]-r[:,None]
            if np.any(g<-.5*r[:,None]):raise ValueError('soft penetration exceeded admitted half-radius')
            u,v,fn,c,a=_plane_terms(g[:,0],g[:,1],reach,w,k);forces=(L[:,None]*fn)[:,:,None]*self._normal
            np.add.at(f,e.ravel(),forces.reshape(-1,3));rp+=float(L@u);co+=float(L@v);cl+=float(L@c);al+=float(L@a);min_gap=min(min_gap,float(np.min(g)))
        reaction=-f.sum(0);energy=rp+co
        if not np.isfinite([energy,rp,co,cl,al,min_gap]).all() or not np.isfinite(f).all() or not np.isfinite(reaction).all():raise FloatingPointError('unresolved plane contact result')
        return PlanarContactResult(self._node_ids,_seal(f),_seal(reaction),energy,rp,co,min_gap,cl,al)

__all__=['PlanarFiberContact','PlanarContactResult']
