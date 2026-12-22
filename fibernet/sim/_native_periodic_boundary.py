# SPDX-License-Identifier: MIT
"""Private pilot periodic boundary for the existing GE assembly owner."""
from collections.abc import Mapping
from numbers import Integral, Real
import numpy as np
from exudyn.itemInterface import NodePointGround, MarkerNodeRigid, MarkerNodeCoordinate, ObjectConnectorCoordinate, ObjectJointGeneric

def _real_matrix(value, label):
    if np.ma.isMaskedArray(value) or (isinstance(value, (list, tuple)) and
                                      any(np.ma.isMaskedArray(row) for row in value)):
        raise ValueError(f"{label} must not be a masked array")
    try:
        raw = np.asarray(value, dtype=object)
        if raw.shape != (3, 3) or any(
            isinstance(x, (bool, np.bool_)) or not isinstance(x, Real) for x in raw.flat
        ):
            raise ValueError
        result = np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite real 3×3 matrix") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{label} must be a finite real 3×3 matrix")
    return result


def prepare(g, spec, scale):
    cell0, shifts, F0 = spec
    with np.errstate(over="ignore", invalid="ignore"):
        cell = _real_matrix(cell0, "cell") * scale
    F = _real_matrix(F0, "deformation_gradient")
    if not np.isfinite(cell).all():
        raise ValueError("cell geometry is not representable in SI")
    H = F - np.eye(3)
    if np.linalg.det(cell) <= 0 or np.linalg.cond(cell) > 1e4 or np.linalg.norm(H, 2) > .15:
        raise ValueError("unresolved lattice or deformation outside near-identity pilot")
    if not isinstance(shifts, Mapping):
        raise ValueError("image shifts must map stable edge IDs to integer triples")
    for k in shifts:
        if not isinstance(k, Integral) or isinstance(k, (bool, np.bool_)) or k not in g.edges:
            raise ValueError("unknown or invalid stable image edge ID")
    adj = {k: [] for k in g.nodes}
    lifts = {}
    for k,e in g.edges.items():
        r = shifts.get(k, (0,0,0))
        if np.ma.isMaskedArray(r) or not isinstance(r, (tuple, list, np.ndarray)) or np.ndim(r) != 1 or len(r) != 3 or any(
            not isinstance(x, Integral) or isinstance(x, (bool,np.bool_)) or abs(int(x))>16 for x in r):
            raise ValueError("image shifts must be bounded signed integer triples")
        u = tuple(int(x) for x in r)
        adj[e.node_i].append((e.node_j,u))
        adj[e.node_j].append((e.node_i,tuple(-x for x in u)))
        lifts[k] = cell @ np.array(u)
    root = min(adj)
    seen = {root:(0,0,0)}; stack=[root]; loops=[]
    while stack:
        a=stack.pop()
        for b,r in adj[a]:
            u=tuple(x+y for x,y in zip(seen[a],r))
            if b in seen:
                loops.append(tuple(x-y for x,y in zip(u,seen[b])))
            else:
                seen[b]=u;stack.append(b)
    a=next((u for u in loops if any(u)),(0,0,0))
    if len(seen)!=len(adj) or not any(any(a[i]*b[j]-a[j]*b[i] for i,j in ((0,1),(0,2),(1,2))) for b in loops):
        raise ValueError("pilot needs one connected component with winding rank ≥2")
    return cell,H,lifts

class Boundary:
    def __init__(self,m,ex,U,reps,images,H,cell,length_ref,force_ref):
        self.m,self.U,self.H = m,U,H
        self.length_ref,self.force_ref=length_ref,force_ref
        self.volume=float(np.linalg.det(cell))
        if not np.isfinite(self.volume) or self.volume<=0:
            raise ValueError("invalid physical cell volume")
        self.pairs=[];self.path=[]
        anchor=reps[min(reps)][0][0]
        base=m.AddMarker(MarkerNodeCoordinate(nodeNumber=m.AddNode(NodePointGround()),coordinate=0))
        self.anchor=[m.AddObject(ObjectConnectorCoordinate(markerNumbers=[base,m.AddMarker(
          MarkerNodeCoordinate(nodeNumber=anchor,coordinate=c))])) for c in range(3)]
        for group in reps.values():
            n0,_,R0=group[0]
            for n,_,R in group[1:]:
                jump=images[n]-images[n0]
                joints=[]
                for c,v in enumerate(H@jump):
                    a=m.AddMarker(MarkerNodeCoordinate(nodeNumber=n0,coordinate=c))
                    b=m.AddMarker(MarkerNodeCoordinate(nodeNumber=n,coordinate=c))
                    def off(m,t,item,value,v=float(v)):return t*v
                    def vel(m,t,item,value,v=float(v)):return v
                    joints.append(m.AddObject(ObjectConnectorCoordinate(markerNumbers=[a,b],
                                    offsetUserFunction=off,offsetUserFunction_t=vel,offset=float(v))))
                ma=m.AddMarker(MarkerNodeRigid(nodeNumber=n0,localHT=ex.HT(rotation=R0.T,translation=[0,0,0])))
                mb=m.AddMarker(MarkerNodeRigid(nodeNumber=n,localHT=ex.HT(rotation=R.T,translation=[0,0,0])))
                m.AddObject(ObjectJointGeneric(markerNumbers=[ma,mb],constrainedAxes=[0,0,0,1,1,1]))
                self.pairs.append((n0,n,R0,R,jump,joints))
    def scalar(self,j):
        return float(np.asarray(self.m.GetObjectOutput(j,self.U.Force)).ravel()[0])
    def observe(self,t):
        m,U=self.m,self.U
        F=np.eye(3)+t*self.H
        du=dr=0.;virial=np.zeros((3,3))
        for a,b,R,S,jump,joints in self.pairs:
            delta=np.asarray(m.GetNodeOutput(b,U.Position))-m.GetNodeOutput(a,U.Position)-F@jump
            qa=m.GetNodeOutput(a,U.RotationMatrix).reshape(3,3)@R.T
            qb=m.GetNodeOutput(b,U.RotationMatrix).reshape(3,3)@S.T
            if not (np.isfinite(delta).all() and np.isfinite([qa,qb]).all()):
                raise ValueError("nonfinite periodic weld residual")
            du=max(du,float(np.linalg.norm(delta)));dr=max(dr,float(np.linalg.norm(qb-qa)))
            virial-=np.outer([self.scalar(j) for j in joints],jump)
        if du>1e-9 or dr>1e-8 or not np.isfinite(virial).all():
            raise ValueError("unresolved accepted periodic weld")
        self.path.append((float(t),float(np.sum(virial*self.H)),du,dr))
        return virial
    def result(self,energy):
        V=self.observe(1.);ef=self.force_ref*self.length_ref
        P=V*ef/self.volume
        tt,ww,du,dr=np.array(self.path[:-1]).T
        work=float(np.sum(.5*(ww[1:]+ww[:-1])*np.diff(tt)))*ef
        a=self.force_ref*np.linalg.norm([self.scalar(j) for j in self.anchor])
        F=np.eye(3)+self.H
        asym=np.linalg.norm(P@F.T-F@P.T)
        if not np.isfinite(P).all() or not np.isfinite([work,a,asym,energy]).all() or a>1e-7*self.force_ref or asym>1e-7*max(np.linalg.norm(P),ef/self.volume):
            raise ValueError("unresolved periodic force or moment balance")
        return dict(first_piola_Pa=P,reference_volume_m3=self.volume,macro_work_J=work,
            macro_work_error_J=abs(work-energy),translation_gauge_reaction_N=float(a),
            periodic_angular_balance_residual_Pa=float(asym),periodic_translation_error_m=float(max(du)*self.length_ref),
            periodic_rotation_error=float(max(dr)))
