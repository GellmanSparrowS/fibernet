# SPDX-License-Identifier: MIT
"""Experimental graph analysis for streamed, linear-elastic pair criticality.

The sole topology is StructureGraph. This is prescribed member removal, not
fracture propagation. Six-DOF straight welded circular Euler–Bernoulli beams,
dead loads with zero-displacement clamps, SI output load-work Gram (J). The
objective is the trace of the specified absolute work Gram; load cases with
different intensities contribute accordingly.
"""
from __future__ import annotations

from typing import Optional

from dataclasses import dataclass, field
from collections.abc import Mapping
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.fem import BeamFrameFEM
from fibernet.sim.nodal_controls import prepare_nodal_controls
from fibernet.units import LENGTH_FACTORS
from ._frame_pair_downdate import screen_pair_compliance, _readonly

__all__ = ["FramePairCompliance", "analyze_frame_pair_compliance"]


@dataclass(frozen=True)
class FramePairCompliance:
    node_ids: tuple
    removable_edge_ids: tuple
    fixed_only_edge_ids: tuple
    baseline_work_gram_J: np.ndarray
    worst_resolved_pair: Optional[tuple]
    worst_resolved_work_gram_J: Optional[np.ndarray]
    worst_resolved_relative_trace_increase: Optional[float]
    unresolved_count: int
    first_unresolved_pair: Optional[tuple]
    scanned_pairs: int
    explicit_pair_solves: int
    smallest_evaluated_pair_margin: Optional[float]
    selected_inverse_relative_residual: float
    schema: str = field(default="fibernet.frame_pair_compliance/1", init=False)


def analyze_frame_pair_compliance(graph, *, length_unit, fixed_node_ids, load_cases):
    """Screen simultaneous removal of two straight welded 3-D beam members.

    The reference geometry, isotropic circular sections and support conditions
    remain fixed. Specify stable node IDs for zero-displacement clamps and
    one to eight cases of SI nodal forces and moments, each with nonzero
    loading on free DOFs. Work Gram rows and columns follow case order. The work Gram contains
    actual joules, and the objective is the trace (not the average of per-case
    relative changes). Edges between two clamped nodes do no work.

    Each individual deletion must have a resolved positive stiffness before
    pair analysis. Unresolved pair counts and the first such edge pair are
    reported separately; the highest *resolved* compliance need not represent
    the risk of a mechanism. The screening bound is exact in exact arithmetic,
    with numerical guards rather than a floating-point interval certificate.
    This is not crack growth, contact, geometric nonlinearity, or material damage.
    """
    if not isinstance(graph,StructureGraph)or graph.dimension!=3:raise TypeError("three-dimensional StructureGraph required")
    if not isinstance(length_unit,str)or length_unit not in LENGTH_FACTORS:raise ValueError("explicit graph length unit required")
    if not 2<=len(graph.nodes)<=1200 or not 2<=len(graph.edges)<=3000:raise ValueError("bounded graph prototype")
    fixed=tuple(fixed_node_ids)
    if not fixed or not isinstance(load_cases,(tuple,list)) or not 1<=len(load_cases)<=8:raise ValueError("provide clamped stable IDs and one to eight load cases")
    if any(not isinstance(c,Mapping)or not set(c)<= {"forces_by_id","moments_by_id"}for c in load_cases):
        raise ValueError("load case mappings contain only stable-ID forces and moments")
    ids=tuple(graph.nodes);eid=tuple(graph.edges)
    # Curves must never be silently collapsed into straight segments.
    if any(e.internal_points is not None and np.size(e.internal_points)for e in graph.edges.values()):raise ValueError("straight graph members required")
    controls=[prepare_nodal_controls(graph,fixed_node_ids=fixed,**c)for c in load_cases]
    if not all(c.node_ids==ids and c.edge_ids==eid for c in controls):raise RuntimeError("stable ID ordering mismatch")
    raw=BeamFrameFEM.graph_to_fem_input(graph,dim=3)
    p=np.asarray(raw["node_pos"],float);e=np.asarray(raw["edge_index"]).T;scale=float(LENGTH_FACTORS[length_unit])
    # Subtract before conversion to preserve representable large-coordinate differences.
    delta=(p[e[:,1]]-p[e[:,0]])*scale;radius=np.asarray(raw["radii"],float)*scale
    lengths=np.linalg.norm(delta,axis=1)
    if not np.isfinite(delta).all()or not np.isfinite(radius).all()or not np.isfinite(lengths).all()or np.any(radius<=0)or np.any(lengths<=1e-12)or np.any(radius>lengths/10):
        raise ValueError("unresolved or non-slender beam geometry")
    materials=BeamFrameFEM._snapshot_edge_materials([graph.edges[k].material for k in eid],len(eid));owner=BeamFrameFEM(1e9,.3)
    n=len(ids);full_dof=6*n;clamps=np.array(controls[0].fixed_rows,int)
    fmask=np.ones(full_dof,bool);fmask[(6*clamps[:,None]+np.arange(6)).ravel()]=False;free=np.flatnonzero(fmask)
    if not len(free):raise ValueError("at least one free node required")
    free_index=np.full(full_dof,-1,int);free_index[free]=np.arange(len(free))
    F=np.zeros((n,6,len(load_cases)))
    for j,c in enumerate(controls):
        kw=c.fem_kwargs(graph)
        F[:,:3,j]=kw["forces"];F[:,3:,j]=kw.get("moments",0)
    F=F.reshape(full_dof,len(load_cases))[free]
    fscale=float(np.max(abs(F)))
    if not np.isfinite(fscale)or fscale<=0:raise ValueError("finite positive free-load scale required")
    F0=F/fscale
    if np.any((F!=0)&(F0==0)):raise ValueError("unrepresentable normalized force/moment")
    rows=[];cols=[];vals=[];local=[];mapping=[];selected=[];fixed_only=[]
    for k,(i,j)in enumerate(e):
        local_dense=owner._assemble_3d_physical_stiffness(np.array([[0],[1]]),np.vstack([np.zeros(3),delta[k]]),radius[k:k+1],[materials[k]],[0],12).toarray()
        glob=np.r_[6*i+np.arange(6),6*j+np.arange(6)];indices=free_index[glob];valid=indices>=0;d=indices[valid]
        if not len(d):fixed_only.append(eid[k]);continue
        E=local_dense[np.ix_(valid,valid)];E=(E+E.T)*.5
        if not np.isfinite(E).all():raise ValueError("nonfinite element stiffness")
        rows.append(np.repeat(d,len(d)));cols.append(np.tile(d,len(d)));vals.append(E.ravel())
        local.append(E);mapping.append(d);selected.append(eid[k])
    if len(selected)<2:raise ValueError("at least two removable free-DOF members required")
    K=sparse.coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(len(free),len(free))).tocsc()
    if not np.isfinite(K.data).all()or np.any(K.diagonal()<=0):raise ValueError("baseline unsupported or nonfinite")
    # Factor each element relative to actual global diagonal, not a mixed-unit
    # physical matrix with translation/radian scales differing by many orders.
    s=1/np.sqrt(K.diagonal());D=sparse.diags(s);A=(D@K@D).tocsc();F1=s[:,None]*F0
    if not np.isfinite(F1).all()or np.any((F0!=0)&(F1==0)):raise ValueError("unrepresentable diagonally scaled loads")
    rr=[];cc=[];vv=[]
    for k,(E,d)in enumerate(zip(local,mapping)):
        Z=E*s[d,None]*s[None,d];values,Q=eigh(Z);lim=max(float(np.max(abs(values))),1.)*1e-12
        if len(values)<6 or values[-6]<=0 or values[0]<-lim:raise ValueError("unresolved welded element rank")
        B=Q[:,-6:]*np.sqrt(values[-6:])
        if np.linalg.norm(Z-B@B.T)>1e-10*np.linalg.norm(Z):raise ValueError("unresolved element factor reconstruction")
        rr.append(np.repeat(d,6));cc.append(np.tile(6*k+np.arange(6),len(d)));vv.append(B.ravel())
    B=sparse.coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(len(free),6*len(selected))).tocsc()
    result=screen_pair_compliance(A,F1,B,selected)
    # All columns were normalized by identical scalar: preserve relative objective.
    def physical(g):
        if g is None:return None
        # Sequential multiply avoids fscale**2 overflow when g is small.
        with np.errstate(over="ignore",under="ignore",invalid="ignore"):
            q=g*fscale;v=q*fscale
        if not np.isfinite(v).all()or np.any((g!=0)&(v==0)):raise ValueError("physical compliance Gram not representable")
        return _readonly(v)
    return FramePairCompliance(ids,tuple(selected),tuple(fixed_only),physical(result.baseline_work_gram),result.worst_resolved_pair,physical(result.worst_resolved_work_gram),result.worst_resolved_relative_trace_increase,result.unresolved_pairs,result.first_unresolved_pair,result.scanned_pairs,result.explicit_pair_solves,result.smallest_evaluated_pair_margin,result.selected_inverse_relative_residual)
