# SPDX-License-Identifier: MIT
"""Sparse small-strain periodic frame history with shared local Maxwell ramps."""
from collections.abc import Mapping
from dataclasses import dataclass
from inspect import signature
from typing import Optional, Union
import math
import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import diags
from scipy.sparse.linalg import cg, LinearOperator

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from ._section_history_ramp import (_history_inputs,_ramp_coefficients,_ramp_trial,
                                   _ClockLaw,_normalize_reduced_times,_reduced_time_preflight)

_MAX_NODES=48000
_MAX_HIERARCHY_ENTRIES=46_000_000
_MAX_EDGES=282000
_MAX_STATES=3400000
_MAX_SEGMENT_STEPS=6800000
_BLOCK_MIN_EDGES=165001
_ORDER=("xx","yy","zz","yz","xz","xy")

def _history_resource_limits(nodes,edges):
    """Keep older state/work/hierarchy limits in the earlier graph domain."""
    if nodes>28000 or edges>165000:
        return _MAX_STATES,_MAX_SEGMENT_STEPS,_MAX_HIERARCHY_ENTRIES
    return (min(_MAX_STATES,2000000),min(_MAX_SEGMENT_STEPS,4000000),
            min(_MAX_HIERARCHY_ENTRIES,26_000_000))



@dataclass(frozen=True)
class PeriodicFrameHistoryCase:
    """One prescribed linear path, material assignment and optional reduced-time field."""

    times_s: ArrayLike
    macro_strain_history: ArrayLike
    viscoelastic_material: Union[LinearViscoelasticMaterial, Mapping[int, LinearViscoelasticMaterial]]
    reduced_times_s: Optional[Union[ArrayLike, Mapping[int, ArrayLike]]] = None


@dataclass(frozen=True)
class PeriodicFrameHistory:
    """Work-conjugate periodic stress history in SI.

    Linear by default; geometrically exact results use the prescribed
    symmetric displacement-gradient components. Iterations counts linear
    solver iterations or nonlinear Hessian evaluations per increment.
    For geometrically exact histories, tangent_stability has one entry
    per accepted increment (excluding the initial zero state):
    "positive_numerical" is a full scaled numerical check of the current
    discrete algorithmic tangent at fixed macro deformation, for at most
    4000 free coordinates. "positive_stored_tangent" is a conditional
    binary64 Schur/shifted-Cholesky certificate with explicit stored-factor
    residual bounds for the stored discrete
    tangent, when rod interiors can be eliminated to at most 4000 junction
    coordinates. "unresolved" means only a bounded 24-step
    negative-curvature screen on a larger tangent, not a positive stability
    certificate. Neither guarantees dynamic, finite-wavevector, global
    or postbuckling stability. Linear histories have an empty tuple."""

    times_s: np.ndarray
    macro_strain: np.ndarray
    macro_stress_Pa: np.ndarray
    stored_energy_J: np.ndarray
    physical_dissipation_J: np.ndarray
    material_work_J: np.ndarray
    external_work_J: np.ndarray
    equilibrium_force_relative: np.ndarray
    equilibrium_moment_relative: np.ndarray
    equilibrium_relative: np.ndarray
    local_identity_relative: np.ndarray
    macro_work_balance_relative: float
    cell_measure_SI: float
    voigt_order: tuple
    beam_model: str
    iterations: tuple
    active_branch_states: int
    fluctuation_node_ids: tuple
    final_translation_fluctuation_m: np.ndarray
    final_rotation_fluctuation_rad: np.ndarray
    kinematics: str = "linear"
    subdivisions: int = 1
    tangent_stability: tuple = ()
    reduced_time_family_count: Optional[int] = None


def _freeze(a):
    a=np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def homogenize_periodic_frame_history(graph,cell,image_shift,*,length_unit,
        times_s,macro_strain_history,viscoelastic_material,poissons_ratio=.3,
        beam_model="euler_bernoulli",kinematics="linear",subdivisions=None,checkpoint_dir=None,reduced_times_s=None):
    """Prescribed deformation history of a full-winding welded circular cell.

    A complete stable edge-ID map (or a single LinearViscoelasticMaterial)
    assigns passive Maxwell spectra with a positive equilibrium spring,
    a common real Poisson ratio and no parallel dashpot. The local strain
    ramps are integrated analytically between equilibrated endpoints.
    External work is trapezoidal; refine time for path accuracy. There is
    no inertia, contact or temperature feedback. The default is linear.
    For either kinematics, reduced_times_s may be a common vector or
    a complete stable edge-ID map of reduced-time vectors (seconds), each
    beginning at zero and strictly increasing on the physical time grid.
    At most 4096 exact clock families and 4096 material-clock families
    are accepted; shared vectors need no per-fiber copies.
    The local generalized strain ramp is linear in reduced time per interval;
    external work uses physical-time endpoints. No temperature law or feedback
    is inferred. Refine both time and space; inspect tangent stability.
    Choose kinematics="geometrically_exact", beam_model="timoshenko" and
    explicit subdivisions=1..8 for the bounded nonlinear compatible backend.
    Refine both time and spatial subdivisions for the intended observables.
    The nonlinear backend rejects detected nonpositive tangents. Inspect
    result.tangent_stability: larger cells remain "unresolved" after a bounded
    negative-curvature screen unless a bounded stored-tangent certificate succeeds.

    The linear backend uses sparse AMG-CG with the optional solid-iterative extra; at most
    282,000 original edges, 48,000 nodes, 3,400,000 active branch scalars,
    6,800,000 edge-increments and 256 time increments; AMG hierarchy
    limited to 46 million sparse entries in the extended graph domain.
    Through 165,000 edges and 28,000 nodes the previous 2,000,000 branch,
    4,000,000 edge-increment and 26 million hierarchy limits remain.
    """
    if type(kinematics) is not str or kinematics not in ("linear","geometrically_exact"):
        raise ValueError("expected linear or geometrically_exact kinematics")
    if kinematics=="geometrically_exact":
        if beam_model!="timoshenko": raise ValueError("geometrically_exact history requires beam_model='timoshenko'")
        if type(subdivisions) is not int or not 1<=subdivisions<=8: raise ValueError("geometrically_exact history requires explicit subdivisions from 1 to 8")
        from ._nonlinear_periodic_history import solve
        return solve(graph,cell,image_shift,length_unit=length_unit,times_s=times_s,macro_strain_history=macro_strain_history,
                     viscoelastic_material=viscoelastic_material,poissons_ratio=poissons_ratio,beam_model=beam_model,subdivisions=subdivisions,checkpoint_dir=checkpoint_dir,reduced_times_s=reduced_times_s)
    if subdivisions is not None or checkpoint_dir is not None:
        raise ValueError("subdivisions and checkpoint_dir require geometrically_exact kinematics")
    from ._periodic_frame import _homogenize_periodic_frame_impl
    reference,history=_normalize_history(graph,times_s,macro_strain_history,viscoelastic_material,poissons_ratio,
                                         check_physical_time_tangents=reduced_times_s is None)
    history=_with_reduced_times(reference,history,reduced_times_s)
    return _homogenize_periodic_frame_impl(
        graph,cell,image_shift,length_unit=length_unit,material_override=reference,
        beam_model=beam_model,thermal_expansion_per_K_by_edge_id=None,solver="amg-cg",history=history)


def _with_reduced_times(reference,history,reduced_times_s):
    """Bind the optional exact clock field to a normalized linear case."""
    if reduced_times_s is None:
        return history
    t,_,norm_laws,_=history
    edge_clocks,clocks=_normalize_reduced_times(norm_laws,t,reduced_times_s)
    _reduced_time_preflight(reference,norm_laws,edge_clocks,clocks,t)
    return (*history,edge_clocks,clocks)


def _normalize_history(graph,times_s,macro_strain_history,viscoelastic_material,poissons_ratio,*,check_physical_time_tangents=True):
    from ._periodic_frame import _finite_real,_viscoelastic_laws
    if not isinstance(graph,StructureGraph) or graph.dimension!=3:
        raise ValueError("expected a three-dimensional StructureGraph")
    if not 1<=len(graph.edges)<=_MAX_EDGES or not 1<=len(graph.nodes)<=_MAX_NODES:
        raise ValueError("linear periodic history graph budget")
    state_limit,step_limit,_=_history_resource_limits(len(graph.nodes),len(graph.edges))
    t,hist=_history_inputs(times_s,macro_strain_history)
    if len(graph.edges)*(len(t)-1)>step_limit:
        raise ValueError("linear periodic history edge-step budget")
    if not _finite_real(poissons_ratio) or not -.95<poissons_ratio<.499:
        raise ValueError("common real Poisson ratio outside supported range")
    laws=_viscoelastic_laws(graph,viscoelastic_material)
    reference={};normalized={};normalized_by_law={};reference_by_E={};active=0
    for key,law in laws.items():
        if (not isinstance(law,LinearViscoelasticMaterial) or law.parallel_viscosity
                or len(law.branches)>8):
            raise ValueError("linear history requires bounded passive Maxwell spectra without dashpots")
        E=law.instantaneous_spring_modulus
        if not 1e3<=law.equilibrium_modulus<=E<=1e13:
            raise ValueError("unsupported history modulus endpoints")
        ratio=law.equilibrium_modulus/E
        if ratio<1e-4:
            raise ValueError("unsupported history modulus ratio")
        branches=tuple((e/E,tau) for e,tau in law.branches)
        if any(not 1e-8<=f or not 1e-9<=tau<=1e9 for f,tau in branches):
            raise ValueError("unsupported history branch fraction or time")
        if abs(math.fsum(f for f,_ in branches)+ratio-1)>8*np.finfo(float).eps:
            raise ValueError("unresolved history modulus fractions")
        active+=6*len(branches)
        if active>state_limit:
            raise ValueError("linear periodic history branch-state budget")
        # These references are created privately, only read during assembly.
        # Share numerical equivalents instead of allocating per-edge objects.
        if E not in reference_by_E:
            reference_by_E[E]=Material(youngs_modulus=E,poissons_ratio=float(poissons_ratio))
        reference[key]=reference_by_E[E]
        if law not in normalized_by_law:
            normalized_by_law[law]=LinearViscoelasticMaterial(ratio,branches)
        normalized[key]=normalized_by_law[law]
    # Retain the iterative owner's physical modulus-contrast admission at
    # every endpoint tangent, not merely the instantaneous material.
    # Explicit GE reduced-time inputs use their actual per-family intervals
    # for the equivalent preflight in the nonlinear owner. All material,
    # absolute modulus, and physical-grid resource gates above remain active.
    if check_physical_time_tangents:
        for dt in np.unique(np.diff(t)):
            tangents=[law.instantaneous_spring_modulus*_ramp_coefficients(r,float(dt))[-1]
                      for law,r in normalized_by_law.items()]
            if not np.isfinite(tangents).all() or min(tangents)<=0 or max(tangents)/min(tangents)>1000.:
                raise ValueError("linear history endpoint tangent contrast exceeds supported range")
    return reference,(t,hist,normalized,active)


def homogenize_periodic_frame_history_cases(graph,cell,image_shift,*,length_unit,cases: Union[list[PeriodicFrameHistoryCase], tuple[PeriodicFrameHistoryCase, ...]],
        poissons_ratio=.3,beam_model="euler_bernoulli") -> tuple[PeriodicFrameHistory, ...]:
    """Solve 2–4 independent small-strain histories on the same periodic cell.

    Each PeriodicFrameHistoryCase can prescribe its own times, strains,
    Maxwell spectrum and optional reduced-time field, but every edge must retain its instantaneous spring
    modulus and the common Poisson ratio. The checked elastic reference
    operator and AMG hierarchy are reused; clock assignments and material
    states remain independent and start from zero for every case. Results follow input order. The total edge-increment
    budget is shared across cases; the single-history physical checks apply
    to each case. Refine time for accuracy of the prescribed path.
    """
    from ._periodic_frame import _homogenize_periodic_frame_impl
    if not isinstance(cases,(list,tuple)) or not 2<=len(cases)<=4:
        raise ValueError("history cases must contain 2 to 4 histories")
    histories=[];reference=None;work=0
    for case in cases:
        if not isinstance(case,PeriodicFrameHistoryCase):
            raise TypeError("each history case must be a PeriodicFrameHistoryCase")
        r,hist=_normalize_history(graph,case.times_s,case.macro_strain_history,
                                 case.viscoelastic_material,poissons_ratio,
                                 check_physical_time_tangents=case.reduced_times_s is None)
        if reference is None:reference=r
        elif any(r[k].youngs_modulus!=reference[k].youngs_modulus for k in reference):
            raise ValueError("history cases require identical per-member instantaneous modulus")
        work+=len(graph.edges)*(len(hist[0])-1)
        if work>_history_resource_limits(len(graph.nodes),len(graph.edges))[1]:
            raise ValueError("history cases total edge-step budget")
        histories.append(_with_reduced_times(r,hist,case.reduced_times_s))
        del r
    return _homogenize_periodic_frame_impl(graph,cell,image_shift,length_unit=length_unit,
        material_override=reference,beam_model=beam_model,thermal_expansion_per_K_by_edge_id=None,
        solver="amg-cg",history=histories)



def _solve_linear_history(B,G,keep,volume,prepared,ids,rows,shifts,h,beam_model,history):
    from ._periodic_frame_amg import (require_amg,_MAX_COMPLEXITY,_MAX_ITERATIONS,_MIN_RELATIVE_MODE,
                                      _directional_equilibrium,_dual_response)
    pyamg=require_amg()
    from ._periodic_storage import _PackedPeriodicMembers
    edge_ids=prepared.keys if isinstance(prepared,_PackedPeriodicMembers) else [r[-1] for r in prepared]
    B=B.tocsr()
    padded=len(edge_ids)>=_BLOCK_MIN_EDGES
    free=np.zeros(B.shape[1],dtype=bool);free[keep]=True
    B0=B if padded else B[:,keep]
    norms=np.sqrt(np.asarray(B0.power(2).sum(axis=0)).ravel())
    if not np.isfinite(norms).all() or np.any(norms<=0):
        raise ValueError("unresolved linear history free coordinates")
    A=(B0@diags(1/norms)).tocsr();del B0
    K0=(A.T@A).tocsr()
    if padded:
        # Identical pinned gauge, retaining six-DOF blocks for the existing
        # elastic owner's symmetric block AMG. No new material/physics model.
        for j in np.flatnonzero(~free):
            K0.data[K0.indptr[j]:K0.indptr[j+1]]=0.
        for lo in range(0,K0.nnz,1_000_000):
            hi=min(K0.nnz,lo+1_000_000);K0.data[lo:hi]*=free[K0.indices[lo:hi]]
        K0.setdiag(np.where(free,K0.diagonal(),1.));K0.eliminate_zeros();K0.sort_indices()
        modes=np.eye(6)[np.arange(B.shape[1])%6]*norms[:,None];modes[~free]=0.
        pre=pyamg.smoothed_aggregation_solver(K0.tobsr(blocksize=(6,6)),B=modes,
            symmetry="symmetric",max_coarse=80,max_levels=8,
            presmoother=("block_gauss_seidel",{"sweep":"symmetric"}),
            postsmoother=("block_gauss_seidel",{"sweep":"symmetric"}))
    else:
        modes=np.eye(6)[keep%6]*norms[:,None]
        pre=pyamg.smoothed_aggregation_solver(K0,B=modes,symmetry="symmetric",max_coarse=120)
    entries=sum(v.nnz for lev in pre.levels for v in (getattr(lev,name,None)
                for name in ("A","P","R")) if v is not None)
    if not 1<=pre.operator_complexity()<=_MAX_COMPLEXITY or entries>_history_resource_limits(len(ids),len(edge_ids))[2]:
        raise ValueError("linear history AMG hierarchy exceeds resource budget")
    M=pre.aspreconditioner(cycle="V")
    if not np.isfinite(M@np.ones(A.shape[1])).all():
        raise ValueError("unresolved linear history preconditioner")
    is_force=np.arange(B.shape[1])%6<3
    fden=float(np.linalg.norm(B[:,is_force].data));mden=float(np.linalg.norm(B[:,~is_force].data))
    if min(fden,mden)<=0 or not np.isfinite([fden,mden]).all():
        raise ValueError("unresolved linear history force/moment scales")
    keyword="rtol" if "rtol" in signature(cg).parameters else "tol"
    def solve_rhs(K,rhs):
        if padded:rhs[~free]=0.
        scale=float(np.max(abs(rhs)));counter=[0]
        if not np.isfinite(scale):raise ValueError("nonfinite linear history load")
        if scale==0:return np.zeros_like(rhs),0
        rhs_scaled=rhs/scale
        if np.any((rhs!=0)&(rhs_scaled==0)):
            raise ValueError("linear history scaling loses a load")
        trial,status=cg(K,rhs_scaled,M=M,atol=0.,maxiter=_MAX_ITERATIONS,
                callback=lambda _:counter.__setitem__(0,counter[0]+1),**{keyword:1e-11})
        result=trial*scale
        if padded and np.any(result[~free]):
            raise ValueError("unresolved linear history gauge")
        if status or not np.isfinite(result).all() or np.any((trial!=0)&(result==0)) or np.linalg.norm(K@trial-rhs_scaled)>1e-9*np.linalg.norm(rhs_scaled):
            raise ValueError("unresolved linear history sparse equilibrium")
        return result,counter[0]

    # The preconditioner and discrete cell must resolve all six reference
    # directions, not only the applied load. Preserve the full-rank
    # iterative owner's weak-direction energy admission.
    ref=np.column_stack([solve_rhs(K0,-A.T@G[:,j])[0] for j in range(6)])
    response=G+A@ref
    C=response.T@response/volume;S=G.T@response/volume;Aff=G.T@G/volume
    norm_aff=float(np.linalg.norm(Aff))
    if not all(np.isfinite(v).all() for v in (C,S,Aff)) or norm_aff<=0:
        raise ValueError("unresolved linear history reference response")
    ev,V=np.linalg.eigh(C)
    if (ev[0]<_MIN_RELATIVE_MODE*norm_aff
            or np.linalg.eigvalsh(.5*(Aff-C+(Aff-C).T))[0]<-1e-9*norm_aff):
        raise ValueError("unresolved linear history reference weak direction")
    directions=V/np.sqrt(ev)
    ef0,em0=_directional_equilibrium(B,response,np.column_stack((np.eye(6),directions)))
    hm=max(float(np.linalg.norm(C-S)/norm_aff),float(np.max(abs(directions.T@(C-S)@directions))))
    if not np.isfinite([ef0,em0,hm]).all() or max(ef0,em0,hm)>1e-8:
        raise ValueError("unresolved linear history reference directional energy")
    try:_dual_response(B,G,response,prepared,rows,shifts,volume,directions,C)
    except np.linalg.LinAlgError as exc:
        raise ValueError("unresolved linear history reference dual routing") from exc
    del ref,response,C,S,Aff,K0,directions,ev,V
    cases=history if isinstance(history,list) else [history]
    results=[]
    for case in cases:
        results.append(_integrate_history(B,G,keep,volume,edge_ids,ids,h,beam_model,A,norms,solve_rhs,is_force,fden,mden,case,padded,free))
    return tuple(results) if isinstance(history,list) else results[0]


def _integrate_history(B,G,keep,volume,edge_ids,ids,h,beam_model,A,norms,solve_rhs,is_force,fden,mden,case,padded,free):
    t,hist,laws,active=case[:4]
    explicit_clock=len(case)==6
    if explicit_clock:
        edge_clocks,clocks=case[4:]
        clock_order=tuple(sorted(clocks))
    groups={}
    for k,eid in enumerate(edge_ids):
        law=_ClockLaw(laws[eid],edge_clocks[eid]) if explicit_clock else laws[eid]
        groups.setdefault(law,[]).append(k)
    if explicit_clock and len(groups)>4096:
        raise ValueError("reduced-time material-clock family budget")
    groups={law:(6*np.asarray(idx,dtype=np.int64)[:,None]+np.arange(6)).ravel()
            for law,idx in groups.items()}
    if sum(len(law.branches)*len(idx) for law,idx in groups.items())!=active:
        raise ValueError("linear history state inventory mismatch")
    old=np.zeros(B.shape[0]);state={law:np.zeros((len(law.branches),len(idx)))
                                  for law,idx in groups.items()}
    q=np.zeros(A.shape[1]);previous_stress=np.zeros(6)
    stress=[previous_stress.copy()];stored=[0.];physical=[0.];material_work=[0.];external=[0.]
    eqf=[0.];eqm=[0.];eq=[0.];identity=[0.];iterations=[]
    last_dt=None;K=None
    for i,dt in enumerate(np.diff(t)):
        dt=float(dt);ratio=np.empty_like(old);bias=np.empty_like(old);coeff={}
        if explicit_clock:
            dts={k:float(clocks[k][i+1]-clocks[k][i]) for k in clock_order}
            key_dt=tuple(dts[k] for k in clock_order)
        else:
            key_dt=dt
        for law,idx in groups.items():
            interval=dts[law.clock_id] if explicit_clock else dt
            c=_ramp_coefficients(law,interval);e,x,a,phi,*_,tangent=c
            coeff[law]=c
            ratio[idx]=tangent
            bias[idx]=float(e@phi)*old[idx]-np.einsum("b,bm->m",e*a,state[law])
        if not np.isfinite(ratio).all() or np.any(ratio<=0) or not np.isfinite(bias).all():
            raise ValueError("unresolved linear history tangent or bias")
        if key_dt!=last_dt:
            if padded:
                def pinned_action(v,weights=ratio):
                    x=v.copy();x[~free]=0.
                    y=A.T@(weights*(A@x));y[~free]=v[~free]
                    return y
                K=LinearOperator((A.shape[1],A.shape[1]),matvec=pinned_action,dtype=np.float64)
            else:
                K=(A.T@A.multiply(ratio[:,None])).tocsr()
            last_dt=key_dt
        affine=G@hist[i+1];rhs=-(A.T@(ratio*affine-bias))
        q,iteration=solve_rhs(K,rhs)
        s=affine+A@q;f=np.empty_like(s);trial_state={};U=W=D=DU=0.
        for law,idx in groups.items():
            interval=dts[law.clock_id] if explicit_clock else dt
            v=_ramp_trial(law,s[idx],old[idx],state[law],interval,coeff[law])
            f[idx]=v['stress'];trial_state[law]=v['elastic_branch_strain']
            u=v['stored_energy_density'];u0=v['previous_stored_energy_density'];du=v['stored_energy_increment_density']
            w=v['endpoint_work_density'];d=v['physical_dissipation_density']
            scale=np.maximum(np.abs(w),np.abs(du)+d)
            # Independent roundoff-scale consistency of complete stored
            # energies and stable increment; physical identity tolerance unchanged.
            roundoff=(64*np.finfo(float).eps)*np.abs(u)+(64*np.finfo(float).eps)*np.abs(u0)+(64*np.finfo(float).eps)*np.abs(du)
            if (np.any(d<0) or np.any(u<0) or not np.isfinite([u,u0,du,w,d,roundoff]).all()
                    or np.any(np.abs((u-u0)-du)>roundoff)
                    or np.any(np.abs(w-du-d)>1e-9*np.maximum(scale,1e-30))):
                raise ValueError("unresolved local linear history material identity")
            U+=float(np.sum(u));W+=float(np.sum(w));D+=float(np.sum(d));DU+=float(np.sum(du))
        if not np.isfinite(f).all() or not all(np.isfinite(x).all() for x in trial_state.values()) or not np.isfinite([U,W,D,DU]).all() or min(U,D)<0:
            raise ValueError("nonfinite or negative linear history energy")
        fn=float(np.linalg.norm(f))
        if not np.isfinite(fn):raise ValueError("unresolved linear history force norm")
        if fn:
            g=B.T@f
            ef=float(np.linalg.norm(g[is_force])/fden/fn)
            em=float(np.linalg.norm(g[~is_force])/mden/fn)
            er=float(np.linalg.norm((A.T@f)[free] if padded else A.T@f)/fn)
        else:ef=em=er=0.
        energy_roundoff=(64*np.finfo(float).eps)*abs(U)+(64*np.finfo(float).eps)*abs(stored[-1])+(64*np.finfo(float).eps)*abs(DU)
        if not np.isfinite(energy_roundoff) or abs((U-stored[-1])-DU)>energy_roundoff:
            raise ValueError("unresolved complete energy and stable increment consistency")
        ident=abs(W-DU-D)/max(abs(W),abs(DU)+D,1e-30)
        new_stress=(G.T@f)/volume
        work=float(.5*(new_stress+previous_stress)@(hist[i+1]-hist[i])*volume)
        if max(ef,em,er)>1e-8 or ident>1e-9 or not np.isfinite([ef,em,er,ident,work]).all() or not np.isfinite(new_stress).all():
            raise ValueError("unresolved linear periodic history balance")
        cumulative=(physical[-1]+D,material_work[-1]+W,external[-1]+work)
        if not np.isfinite(cumulative).all():
            raise ValueError("nonfinite linear history cumulative work")
        # Commit only a fully checked increment.
        state=trial_state;old=s;previous_stress=new_stress
        stress.append(new_stress.copy());stored.append(U);physical.append(cumulative[0])
        material_work.append(cumulative[1]);external.append(cumulative[2])
        eqf.append(ef);eqm.append(em);eq.append(er);identity.append(ident);iterations.append(iteration)
    gap=abs(external[-1]-stored[-1]-physical[-1])/max(stored[-1]+physical[-1],max(map(abs,external)),1e-30)
    fluctuation=np.zeros(B.shape[1]);fluctuation[keep]=q[keep]/norms[keep] if padded else q/norms
    fluctuation=fluctuation.reshape(len(ids),6)
    rotation=fluctuation[:,3:]/h
    if not np.isfinite(gap) or not np.isfinite(fluctuation).all() or not np.isfinite(rotation).all():
        raise ValueError("unresolved linear history output")
    return PeriodicFrameHistory(_freeze(t),_freeze(hist),_freeze(stress),_freeze(stored),_freeze(physical),
                    _freeze(material_work),_freeze(external),_freeze(eqf),_freeze(eqm),_freeze(eq),_freeze(identity),
                    float(gap),volume,_ORDER,beam_model,tuple(iterations),active,tuple(ids),
                    _freeze(fluctuation[:,:3]),_freeze(rotation),
                    reduced_time_family_count=len(clocks) if explicit_clock else None)
