# SPDX-License-Identifier: MIT
"""Bounded sparse, linear welded 3D Euler–Bernoulli cell reference."""
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral, Real
from typing import Optional
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import LinearOperator, onenormest, splu
from fibernet.core.material import Material
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from fibernet.core.structure_graph import StructureGraph, _reject_temporal_values
from fibernet.sim.fracture._beam import circular_properties, element_stiffness
from fibernet.units import LENGTH_FACTORS

__all__ = ["PeriodicFrameHomogenization", "PeriodicFrameIterativeHomogenization", "PeriodicFrameThermoelastic", "PeriodicFrameViscoelastic", "PeriodicFrameRelaxation", "PeriodicFrameCreep", "homogenize_periodic_creep_frame", "homogenize_periodic_relaxation_frame", "homogenize_periodic_frame", "homogenize_periodic_viscoelastic_frame"]
_ORDER = ("xx","yy","zz","yz","xz","xy")
_PACKED_LINEAR_MIN_EDGES = 4096
_I = np.eye(3)
_O = np.zeros((3,3))
_VOIGT = ((0,0),(1,1),(2,2),(1,2),(0,2),(0,1))

@dataclass(frozen=True)
class PeriodicFrameHomogenization:
    """World Cartesian engineering Voigt order, stiffness in Pa."""
    stiffness: np.ndarray
    affine_stiffness: np.ndarray
    stress_stiffness: np.ndarray
    voigt_order: tuple[str, ...]
    stiffness_unit: str
    cell_measure_SI: float
    equilibrium_force_relative: float
    equilibrium_moment_relative: float
    energy_stress_relative: float
    scaled_normal_condition_estimate: float
    principal_mode_roundoff_indicator_Pa: float
    principal_modes_above_indicator: int
    ignored_nonwinding_components: int
    beam_model: str
    kinematic_stiffness_rank: int
    fluctuation_node_ids: tuple[int, ...] = ()
    translation_fluctuation_m: Optional[np.ndarray] = None
    rotation_fluctuation_rad: Optional[np.ndarray] = None

@dataclass(frozen=True)
class PeriodicFrameIterativeHomogenization(PeriodicFrameHomogenization):
    """Full-rank linear mechanical AMG result.

    Direct-only condition and roundoff-indicator fields are None. The
    primal/dual checks are numerical diagnostics, not rigorous error bounds.
    """
    scaled_normal_condition_estimate: Optional[float]
    principal_mode_roundoff_indicator_Pa: Optional[float]
    principal_modes_above_indicator: Optional[int]
    solver: str = "amg-cg"
    resolved_principal_modes: int = 6
    iterations: tuple[int, ...] = ()
    dual_equilibrium_force_relative: float = 0.
    dual_equilibrium_moment_relative: float = 0.
    dual_energy_gap_relative: float = 0.
    dual_energy_identity_relative: float = 0.


@dataclass(frozen=True)
class PeriodicFrameThermoelastic:
    """Uniform-temperature effective mechanical coefficients in engineering Voigt order.

    Energy density is 0.5*e.T@C@e + e.T@s*dT + Q*dT**2, where C is
    mechanical.stiffness, s is constrained_stress_Pa_per_K, and Q is
    constrained_energy_density_J_per_m3_per_K2. The free expansion vector
    and stress-free mismatch energy are returned only for resolved full
    mechanical rank. The nonwinding energy is included in Q and, when
    available, the stress-free mismatch coefficient. None implies that a
    unique full stress-free expansion was not established, not zero energy.
    """
    mechanical: PeriodicFrameHomogenization
    constrained_stress_Pa_per_K: np.ndarray
    constrained_energy_density_J_per_m3_per_K2: float
    stress_free_expansion_per_K: Optional[np.ndarray]
    stress_free_internal_energy_density_J_per_m3_per_K2: Optional[float]
    thermal_equilibrium_relative: float
    thermal_energy_conjugacy_relative: float
    nonwinding_internal_energy_density_J_per_m3_per_K2: float
    constrained_translation_fluctuation_m_per_K: Optional[np.ndarray] = None
    constrained_rotation_fluctuation_rad_per_K: Optional[np.ndarray] = None
    stress_free_translation_fluctuation_m_per_K: Optional[np.ndarray] = None
    stress_free_rotation_fluctuation_rad_per_K: Optional[np.ndarray] = None


@dataclass(frozen=True)
class PeriodicFrameViscoelastic:
    """Quasistatic harmonic effective tensor (Pa), exp(+i omega t)."""
    complex_stiffness_Pa: np.ndarray
    storage_stiffness_Pa: np.ndarray
    loss_stiffness_Pa: np.ndarray
    angular_frequency_rad_per_s: float
    voigt_order: tuple[str, ...]
    cell_measure_SI: float
    kinematic_stiffness_rank: int
    equilibrium_force_relative: float
    equilibrium_moment_relative: float
    reciprocity_relative: float
    energy_consistency_relative: float
    scaled_normal_condition_estimate: float
    storage_roundoff_indicator_Pa: float
    loss_roundoff_indicator_Pa: float
    ignored_nonwinding_components: int


_HARMONIC_E_REF = 1e7
_HARMONIC_CONTRAST_LIMIT = 1e6


def _viscoelastic_laws(graph,viscoelastic_material):
    edges = set(graph.edges)
    if isinstance(viscoelastic_material, LinearViscoelasticMaterial):
        laws = dict.fromkeys(edges, viscoelastic_material)
    elif isinstance(viscoelastic_material, Mapping) and len(viscoelastic_material) == len(edges):
        laws = {}
        for key, law in viscoelastic_material.items():
            key = _id(key)
            if key not in edges or key in laws:
                raise ValueError("viscoelastic material map must use complete stable edge IDs")
            laws[key] = law
        if set(laws) != edges:
            raise ValueError("viscoelastic material map must use complete stable edge IDs")
    else:
        raise ValueError("supply one linear viscoelastic material or a complete edge-ID map")
    return laws


def homogenize_periodic_viscoelastic_frame(graph, cell, image_shift, *, length_unit,
        viscoelastic_material, angular_frequency_rad_per_s, poissons_ratio=.3,
        beam_model="euler_bernoulli"):
    """Homogenize a passive quasistatic harmonic welded circular-beam cell.

    Supply one LinearViscoelasticMaterial or a complete stable edge-ID map.
    A common real Poisson ratio is explicit: axial, bending and torsional
    stiffness share the same complex Young-modulus factor. No inertia,
    contact, finite strain, or independently relaxing shear/bulk modulus.
    Output uses engineering Voigt xx,yy,zz,yz,xz,xy and exp(+i omega t).
    Frequency is rad/s (including zero when storage remains positive).
    Storage modulus must lie in 1e3..1e13 Pa and loss in 0..1e13 Pa;
    nonzero loss must be at least 1e-12 times storage, and complex modulus
    scale contrast on winding edges is bounded to 1e6. Near-null nonzero
    storage modes, unresolved equilibrium or conditioning reject.
    Numerical indicators and residuals are not certified error bounds.
    The direct path through 2500 nodes/edges retains partial-winding support.
    Larger cells (through 48000 edges, 8000 nodes) use optional solid-iterative
    GMRES and require one connected full-winding cell within the iterative
    owner's length, slenderness and a 1000 harmonic contrast bound.
    Nonwinding components contribute exactly zero effective response in the direct path.
    """
    if not isinstance(graph, StructureGraph) or graph.dimension != 3:
        raise ValueError("expected a three-dimensional StructureGraph")
    from ._periodic_harmonic_iterative import _MAX_HARMONIC_EDGES,_MAX_HARMONIC_NODES
    if not 1<=len(graph.edges)<=_MAX_HARMONIC_EDGES or not 1<=len(graph.nodes)<=_MAX_HARMONIC_NODES:
        raise ValueError("periodic harmonic frame size exceeds supported range")
    iterative=len(graph.edges)>2500 or len(graph.nodes)>2500
    if not _finite_real(angular_frequency_rad_per_s) or angular_frequency_rad_per_s < 0:
        raise ValueError("frequency must be finite nonnegative rad/s")
    omega = float(angular_frequency_rad_per_s)
    if not _finite_real(poissons_ratio) or not -.95 < poissons_ratio < .499:
        raise ValueError("common real Poisson ratio outside supported range")
    laws = _viscoelastic_laws(graph,viscoelastic_material)
    weights = {}
    for key, law in laws.items():
        if not isinstance(law, LinearViscoelasticMaterial):
            raise ValueError("linear viscoelastic material required")
        z = law.complex_modulus(omega)
        if not (1e3 <= z.real <= 1e13 and 0 <= z.imag <= 1e13):
            raise ValueError("unsupported harmonic storage/loss modulus")
        if 0 < z.imag < 1e-12*z.real:
            raise ValueError("unresolved nonzero harmonic loss modulus")
        weights[key] = z / _HARMONIC_E_REF
    if iterative:
        from ._periodic_harmonic_iterative import _MAX_HARMONIC_CONTRAST
        if max(map(abs,weights.values()))/min(z.real for z in weights.values())>_MAX_HARMONIC_CONTRAST:
            raise ValueError("harmonic modulus scale contrast outside supported range")
    reference = Material(youngs_modulus=_HARMONIC_E_REF, poissons_ratio=float(poissons_ratio))
    return _homogenize_periodic_frame_impl(
        graph, cell, image_shift, length_unit=length_unit, material_override=reference,
        beam_model=beam_model, thermal_expansion_per_K_by_edge_id=None,
        harmonic=(omega,weights),solver="amg-cg" if iterative else "direct")


def _harmonic_periodic_result(B, G, keep, volume, edge_ids, harmonic, exact_rank, ignored, *, iterative=False):
    omega, weights = harmonic
    if len(edge_ids)==0:
        zero = _readonly(np.zeros((6,6)))
        return PeriodicFrameViscoelastic(_readonly(zero.astype(complex)),zero,zero,
            omega,_ORDER,volume,0,0.,0.,0.,0.,0.,0.,0.,ignored)
    # Only winding components enter the effective response. The complete
    # map is validated, but an ignored component must not alter this gate.
    active = np.asarray([weights[k] for k in edge_ids],dtype=complex)
    contrast_limit=_HARMONIC_CONTRAST_LIMIT
    if iterative:
        from ._periodic_harmonic_iterative import _MAX_HARMONIC_CONTRAST
        contrast_limit=min(contrast_limit,_MAX_HARMONIC_CONTRAST)
    if np.max(abs(active))/np.min(active.real)>contrast_limit:
        raise ValueError("harmonic modulus scale contrast outside supported range")
    w = np.repeat(active,6)
    B0 = B[:,keep]
    norm = np.sqrt(np.asarray(B0.power(2).sum(axis=0)).ravel())
    if not np.isfinite(norm).all() or np.any(norm <= 0):
        raise ValueError("unresolved periodic harmonic compatibility")
    A = (B0 @ diags(1/norm)).tocsc()
    K = (A.T @ A.multiply(w[:,None])).tocsc()
    rhs = -np.asarray(A.T @ (w[:,None]*G))
    try:
        if iterative:
            from ._periodic_harmonic_iterative import solve_harmonic_iterative
            W,cond=solve_harmonic_iterative(A,K,rhs,keep,norm)
        else:
            lu = splu(K)
            # Complex 1-norm estimate needs the Hermitian adjoint, not transpose.
            inv = LinearOperator(K.shape,matvec=lu.solve,
                rmatvec=lambda v:lu.solve(v,trans="H"),dtype=complex)
            cond = float(onenormest(inv))*float(abs(K).sum(axis=0).max())
            if not np.isfinite(cond) or cond > 1e10:
                raise ValueError("ill-conditioned complex periodic normal equations")
            W = lu.solve(rhs)
    except RuntimeError as exc:
        raise ValueError("unresolved periodic harmonic equilibrium") from exc
    R = G + A @ W
    p = w[:,None]*R
    C = G.T @ p / volume
    stored = R.conj().T @ (w.real[:,None]*R) / volume
    lost = R.conj().T @ (w.imag[:,None]*R) / volume
    if not all(np.isfinite(v).all() for v in (W,R,p,C,stored,lost)):
        raise ValueError("nonfinite periodic harmonic response")
    # The operator is complex symmetric, not Hermitian. Independent
    # Hermitian quadratic forms recover real storage and positive loss.
    storage = .5*(stored.real+stored.real.T)
    loss = .5*(lost.real+lost.real.T)
    scale = float(np.linalg.norm(C))
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("unresolved nonzero harmonic response")
    reciprocity = float(np.linalg.norm(C-C.T)/scale)
    identity = max(float(np.linalg.norm(C.real-stored))/scale,
                   float(np.linalg.norm(C.imag-lost))/scale)
    affine = G.T @ (abs(w)[:,None]*G) / volume
    indicator = 256*np.finfo(float).eps*max(1.,cond)*float(np.linalg.norm(affine))
    ev,V = np.linalg.eigh(storage)
    resolved = ev > indicator
    if ev[0] < -indicator or np.count_nonzero(resolved) != exact_rank:
        raise ValueError("unresolved periodic harmonic storage directions")
    if np.any(resolved):
        Z = V[:,resolved]
        lam = ev[resolved]
        denom = np.sqrt(lam[:,None]*lam[None,:])
        for err in (C-C.T,C.real-stored,C.imag-lost):
            identity = max(identity,float(np.max(abs((Z.T@err@Z)/denom))))
    # Loss can have a different rank. Reject numerical negative spectrum
    # beyond the explicit indicator and unresolved positive loss directions
    # are not certified by this diagnostic.
    lv,LV = np.linalg.eigh(loss)
    loss_indicator = 256*np.finfo(float).eps*max(1.,cond)*float(np.linalg.norm(G.T@(w.imag[:,None]*G)/volume))
    if lv[0] < -loss_indicator:
        raise ValueError("negative periodic harmonic loss spectrum")
    if np.all(w.imag>0) and np.count_nonzero(lv>loss_indicator)!=exact_rank:
        raise ValueError("unresolved periodic harmonic loss directions")
    if np.any(lv>loss_indicator):
        sel=lv>loss_indicator;Z=LV[:,sel];lam=lv[sel]
        denom=np.sqrt(lam[:,None]*lam[None,:])
        identity=max(identity,float(np.max(abs((Z.T@(C.imag-lost)@Z)/denom))))
    # Include all physical DOFs, including eliminated gauges, and principal
    # strain directions. A small scaled normal residual alone is insufficient.
    directions = np.column_stack((p,p@V))
    f = np.arange(B.shape[1])%6 < 3
    def equilibrium(mask):
        den = np.linalg.norm(B[:,mask].data)*np.linalg.norm(directions,axis=0)
        num = np.linalg.norm(B[:,mask].T@directions,axis=0)
        # Null modes use the same reference-scale floor as the real owner.
        floor = np.linalg.norm(B[:,mask].data)*np.sqrt(max(0.,indicator*volume))*np.sqrt(max(abs(w)))
        den = np.maximum(den,floor)
        return float(np.max(np.divide(num,den,out=np.where(num==0,0.,np.inf),where=den>0)))
    ef,em=equilibrium(f),equilibrium(~f)
    if not np.isfinite([ef,em,reciprocity,identity,indicator,loss_indicator]).all() or max(ef,em,reciprocity,identity)>1e-8:
        raise ValueError("unresolved harmonic equilibrium or energy consistency")
    return PeriodicFrameViscoelastic(_readonly(storage+1j*loss),_readonly(storage),_readonly(loss),
        omega,_ORDER,volume,exact_rank,ef,em,reciprocity,identity,cond,indicator,loss_indicator,ignored)


@dataclass(frozen=True)
class PeriodicFrameRelaxation:
    """Effective quasistatic step-strain relaxation in engineering Voigt order (Pa)."""
    times_s: np.ndarray
    relaxation_stiffness_Pa: np.ndarray
    instantaneous_stiffness_Pa: np.ndarray
    equilibrium_stiffness_Pa: np.ndarray
    voigt_order: tuple[str, ...]
    cell_measure_SI: float
    kinematic_stiffness_rank: int
    equilibrium_force_relative: float
    equilibrium_moment_relative: float
    energy_consistency_relative: float
    ignored_nonwinding_components: int


@dataclass(frozen=True)
class PeriodicFrameCreep:
    """Quasistatic stress-step response; compliance acts only on the stated stress subspace."""
    times_s: np.ndarray
    stress_Pa: np.ndarray
    strain: np.ndarray
    creep_compliance_Pa_inverse: np.ndarray
    instantaneous_compliance_Pa_inverse: np.ndarray
    equilibrium_compliance_Pa_inverse: np.ndarray
    admissible_stress_projector: np.ndarray
    voigt_order: tuple[str, ...]
    cell_measure_SI: float
    kinematic_stiffness_rank: int
    equilibrium_force_relative: float
    equilibrium_moment_relative: float
    energy_consistency_relative: float
    ignored_nonwinding_components: int


def homogenize_periodic_creep_frame(graph,cell,image_shift,*,length_unit,
        viscoelastic_material,times_s,stress_Pa,poissons_ratio=.3,beam_model="euler_bernoulli"):
    """Response to a constant infinitesimal macroscopic stress step (Pa).

    Stress is a finite six-vector in world engineering Voigt order (physical
    shear stress, engineering shear strain). The returned compliance is
    restricted to the explicitly returned admissible stress projector; its
    null directions are NOT zero-compliance physical loading modes.
    Incompatible stress is rejected, not silently projected (numerical
    membership tolerance 1e-10 relative). Nonzero stress must remain normal
    on binary64 conversion; the overall strain and positive quadratic
    response must remain normal and finite. A nonunique free strain is
    represented by its orthogonal minimum-norm gauge. Same material, time,
    graph/state limits as homogenize_periodic_relaxation_frame. Unresolved
    near-rank directions reject; no inertia, contact, large strain or
    general load history. It is the caller's responsibility to choose an
    amplitude within the linear response domain.
    """
    if not isinstance(stress_Pa,(list,tuple,np.ndarray)) or np.ma.isMaskedArray(stress_Pa):
        raise ValueError("expected finite six-component stress in Pa")
    if isinstance(stress_Pa,np.ndarray) and stress_Pa.ndim!=1:
        raise ValueError("expected finite six-component stress in Pa")
    if len(stress_Pa)!=6 or not all(_finite_real(x) for x in stress_Pa):
        raise ValueError("expected finite six-component stress in Pa")
    stress=np.asarray(stress_Pa,float)
    # Check original values before binary64 conversion can erase a nonzero
    # incompatible stress (e.g. an extended-precision value below binary64 range). Subnormal
    # binary64 applied stresses are outside the resolved numerical domain.
    tiny=np.finfo(float).tiny
    if any(raw!=0 and (value==0 or abs(value)<tiny) for raw,value in zip(stress_Pa,stress)):
        raise ValueError("nonzero stress outside representable binary64 normal range")
    return _periodic_time_frame(graph,cell,image_shift,length_unit=length_unit,
        viscoelastic_material=viscoelastic_material,times_s=times_s,poissons_ratio=poissons_ratio,
        beam_model=beam_model,stress=stress)


def homogenize_periodic_relaxation_frame(graph,cell,image_shift,*,length_unit,
        viscoelastic_material,times_s,poissons_ratio=.3,beam_model="euler_bernoulli"):
    """Effective relaxation tensors after a prescribed infinitesimal strain step.

    One linear viscoelastic material or complete edge-ID mapping. Each law
    is elastic or has Maxwell branches plus a positive equilibrium spring.
    No parallel dashpot, inertia, finite strain, temperature or contact.
    Common real Poisson ratio; all beam stiffness terms scale together.
    Up to 256 nodes/edges, at most 1536 active winding branch states
    (six per local Maxwell branch), and 1..128
    strictly increasing times in 0..1e12 s. Modulus endpoints 1e3..1e13 Pa,
    relaxed ratio >=1e-4, nonzero branch fraction >=1e-8, branch time
    1e-9..1e9 s; winding modulus contrast <=1e6. Unresolved mechanical or
    relaxation modes reject. Outputs do not identify individual hidden
    relaxation modes or certify numerical error bounds.
    """
    return _periodic_time_frame(graph,cell,image_shift,length_unit=length_unit,
        viscoelastic_material=viscoelastic_material,times_s=times_s,
        poissons_ratio=poissons_ratio,beam_model=beam_model,stress=None)


def _periodic_time_frame(graph,cell,image_shift,*,length_unit,viscoelastic_material,
        times_s,poissons_ratio,beam_model,stress):
    if not isinstance(graph,StructureGraph) or graph.dimension!=3:
        raise ValueError("expected a three-dimensional StructureGraph")
    if not 1<=len(graph.edges)<=256 or not 1<=len(graph.nodes)<=256:
        raise ValueError("periodic relaxation dense-state graph limit (256 nodes/edges)")
    if not isinstance(times_s,(list,tuple,np.ndarray)) or np.ma.isMaskedArray(times_s):
        raise ValueError("expected 1..128 strictly increasing relaxation times")
    if isinstance(times_s,np.ndarray) and times_s.ndim!=1:
        raise ValueError("expected one-dimensional relaxation times")
    if not 1<=len(times_s)<=128 or not all(_finite_real(t) for t in times_s):
        raise ValueError("expected 1..128 finite relaxation times")
    times=np.asarray(times_s,float)
    if times[0]<0 or times[-1]>1e12 or np.any(np.diff(times)<=0):
        raise ValueError("relaxation times must strictly increase in 0..1e12 s")
    if not _finite_real(poissons_ratio) or not -.95<poissons_ratio<.499:
        raise ValueError("common real Poisson ratio outside supported range")
    laws=_viscoelastic_laws(graph,viscoelastic_material)
    reference={};parameters={}
    for key,law in laws.items():
        if (not isinstance(law,LinearViscoelasticMaterial) or law.parallel_viscosity
                or len(law.branches)>256):
            raise ValueError("relaxation requires elastic or bounded Maxwell branches without parallel dashpot")
        E=law.instantaneous_spring_modulus
        if not 1e3<=law.equilibrium_modulus<=E<=1e13:
            raise ValueError("unsupported relaxation modulus endpoints")
        ratio=law.equilibrium_modulus/E
        if ratio<1e-4:
            raise ValueError("unsupported relaxation modulus ratio")
        branches=[]
        for branch,tau in law.branches:
            fraction=branch/E
            if not 1e-8<=fraction or not 1e-9<=tau<=1e9:
                raise ValueError("unsupported relaxation branch fraction or time")
            branches.append((fraction,tau))
        # Preserve complementary energy factors without silently renormalizing
        # local material inputs.
        if abs(math.fsum(x[0] for x in branches)+ratio-1)>8*np.finfo(float).eps:
            raise ValueError("unresolved relaxation modulus fractions")
        reference[key]=Material(youngs_modulus=E,poissons_ratio=float(poissons_ratio))
        parameters[key]=(ratio,tuple(branches),E)
    return _homogenize_periodic_frame_impl(graph,cell,image_shift,length_unit=length_unit,
        material_override=reference,beam_model=beam_model,
        thermal_expansion_per_K_by_edge_id=None,relaxation=(times,parameters) if stress is None else (times,parameters,stress))


def _relaxation_periodic_result(B,G,keep,volume,edge_ids,relaxation,rank,ignored):
    from scipy.linalg import qr,svdvals
    times,params=relaxation[:2]
    stress=relaxation[2] if len(relaxation)==3 else None
    if not edge_ids:
        z=_readonly(np.zeros((6,6)))
        if stress is not None:
            if np.any(stress):raise ValueError("stress outside admissible periodic subspace")
            return PeriodicFrameCreep(_readonly(times),_readonly(stress),_readonly(np.zeros((len(times),6))),
                _readonly(np.zeros((len(times),6,6))),z,z,z,_ORDER,volume,0,0.,0.,0.,ignored)
        return PeriodicFrameRelaxation(_readonly(times),_readonly(np.zeros((len(times),6,6))),z,z,
            _ORDER,volume,0,0.,0.,0.,ignored)
    values=np.asarray([(params[k][0],params[k][2]) for k in edge_ids])
    if np.max(values[:,1])/np.min(values[:,1]*values[:,0])>_HARMONIC_CONTRAST_LIMIT:
        raise ValueError("relaxation modulus contrast outside supported range")
    ratio=np.repeat(values[:,0],6)
    state_count=6*sum(len(params[k][1]) for k in edge_ids)
    if state_count>1536:
        raise ValueError("periodic relaxation active branch state limit (1536)")
    # An implicit gather/scatter L[r,j]=sqrt(a_j) maps each branch's
    # six state coordinates into the corresponding physical root rows.
    branch_rows=[];branch=[];tau=[]
    for i,k in enumerate(edge_ids):
        for fraction,local_tau in params[k][1]:
            branch_rows.extend(range(6*i,6*i+6))
            branch.extend([fraction]*6);tau.extend([local_tau]*6)
    branch_rows=np.asarray(branch_rows,dtype=int)
    branch=np.asarray(branch,float);tau=np.asarray(tau,float)
    # Defensive dimension gate in addition to the public source-graph
    # bound, before any dense compatibility or state allocation. Dense
    # spectral/QR work may hold several matrices of this maximum shape.
    if (B.shape[0]>1536 or B.shape[1]>1536 or len(keep)>1536 or
            G.shape!=(B.shape[0],6) or len(edge_ids)*6!=B.shape[0]):
        raise ValueError("periodic relaxation dense-state coordinate limit")
    # Both static endpoints use the same compatibility matrix and gauge.
    # Orthogonal projection rather than a new geometry or beam assembler.
    A=B[:,keep].toarray()
    def project(weight):
        M=weight[:,None]*A
        norm=np.linalg.norm(M,axis=0)
        if not np.isfinite(norm).all() or np.any(norm<=0):
            raise ValueError("unresolved periodic relaxation compatibility")
        Q,T=qr(M/norm,mode="economic")
        sv=svdvals(T)
        if sv[-1]<=0 or (sv[0]/sv[-1])**2>1e10:
            raise ValueError("ill-conditioned periodic relaxation projection")
        R=weight[:,None]*G
        R=R-Q@(Q.T@R)
        return Q,R,(sv[0]/sv[-1])**2
    Q,R0,cond0=project(np.ones(len(G)))
    C0=R0.T@R0/volume
    if np.any(branch):
        factor=np.sqrt(ratio)
        _,Ri,condi=project(factor)
        Ci=Ri.T@Ri/volume
        p_inf=factor[:,None]*Ri
    else:
        Ci=C0.copy();p_inf=R0;condi=cond0;Ri=R0
    cond=max(cond0,condi)
    affine=G.T@G/volume
    indicator=256*np.finfo(float).eps*max(1.,cond)*float(np.linalg.norm(affine))
    if not np.isfinite(indicator):raise ValueError("unresolved relaxation indicator")
    for C in (C0,Ci):
        ev=np.linalg.eigvalsh(C)
        if ev[0]<-indicator or np.count_nonzero(ev>indicator)!=rank:
            raise ValueError("unresolved periodic relaxation storage directions")
    if stress is not None:
        return _creep_periodic_result(B,G,volume,rank,ignored,times,stress,
            ratio,branch_rows,branch,tau,Q,R0,Ri,indicator)
    if np.linalg.norm(C0)<=0.:raise ValueError("unresolved nonzero relaxation tensor")
    scale=float(np.linalg.norm(C0))
    energy=0.;ef=0.;em=0.
    orientations=np.linalg.eigh(Ci)[1]
    f=np.arange(B.shape[1])%6<3
    def check(p,C):
        nonlocal energy,ef,em
        work=G.T@p/volume
        err=work-C
        lam,V=np.linalg.eigh(Ci);ok=lam>indicator
        energy=max(energy,float(np.linalg.norm(err)/scale))
        if np.any(ok):
            U=V[:,ok];den=np.sqrt(lam[ok,None]*lam[None,ok])
            energy=max(energy,float(np.max(abs((U.T@err@U)/den))))
        directions=np.column_stack((p,p@orientations))
        def eq(mask):
            norm=np.linalg.norm(B[:,mask].data)
            den=norm*np.maximum(np.linalg.norm(directions,axis=0),np.sqrt(max(0.,indicator*volume)))
            num=np.linalg.norm(B[:,mask].T@directions,axis=0)
            return float(np.max(np.divide(num,den,out=np.where(num==0,0.,np.inf),where=den>0)))
        ef=max(ef,eq(f));em=max(em,eq(~f))
    check(R0,C0);check(p_inf,Ci)
    out=np.empty((len(times),6,6))
    if state_count:
        root=np.sqrt(branch); D=1/np.sqrt(tau)
        X=(root*D)[:,None]*Q[branch_rows]
        # H=T^-1/2 (I-L.T P L) T^-1/2, with implicit L.
        # Distinct branches may map to the same root row; elastic rows
        # have no internal state.
        H=np.diag(D*D)-X@X.T
        lam,U=np.linalg.eigh(H)
        if (lam[0]<=0 or lam[-1]/lam[0]>1e10 or
                lam[0]<np.min(ratio)/np.max(tau)*(1-1e-8)):
            raise ValueError("unresolved periodic relaxation state conditioning")
        J=(D*root)[:,None]*R0[branch_rows]
        coeff=U.T@J
        modal=coeff/np.sqrt(lam[:,None]*volume)
        drop=modal.T@modal
        err=C0-Ci-drop
        drop_norm=float(np.linalg.norm(drop))
        if drop_norm<=indicator or np.linalg.norm(err)>1e-8*drop_norm:
            raise ValueError("unresolved relaxation decrement")
        energy=max(energy,float(np.linalg.norm(err)/scale))
        V=np.linalg.eigh(Ci)[1];ev=np.linalg.eigvalsh(Ci);ok=ev>indicator
        if np.any(ok):
            V=V[:,ok];den=np.sqrt(ev[ok,None]*ev[None,ok])
            energy=max(energy,float(np.max(abs((V.T@err@V)/den))))
        # Compare selected transient stresses directly with the spectral
        # tensor, including equilibrium at eliminated gauge DOFs.
        samples={0,len(times)//2,len(times)-1}
        for i,t in enumerate(times):
            decay=np.exp(-t*lam)
            weighted=np.sqrt(decay)[:,None]*modal
            out[i]=C0 if t==0 else Ci+weighted.T@weighted
            if i in samples:
                y=U@((-np.expm1(-t*lam)/lam)[:,None]*coeff)
                v=np.zeros_like(R0);contribution=(root*D)[:,None]*y
                if len(np.unique(branch_rows))==state_count:
                    v[branch_rows]=contribution
                else:
                    np.add.at(v,branch_rows,contribution)
                p=R0-v+Q@(Q.T@v)
                check(p,out[i])
    else:
        out[:]=C0
    if not (np.isfinite(out).all() and np.isfinite([energy,ef,em]).all()) or max(energy,ef,em)>1e-8:
        raise ValueError("unresolved periodic relaxation equilibrium or energy consistency")
    if (not np.array_equal(out,out.transpose(0,2,1)) or
            np.min(np.linalg.eigvalsh(out)) < -indicator or
            (len(out)>1 and np.min(np.linalg.eigvalsh(out[:-1]-out[1:])) < -indicator)):
        raise ValueError("unresolved periodic relaxation reciprocity or monotone energy")
    return PeriodicFrameRelaxation(_readonly(times),_readonly(out),_readonly(C0),_readonly(Ci),
        _ORDER,volume,rank,ef,em,energy,ignored)


def _creep_periodic_result(B,G,volume,rank,ignored,times,stress,
        ratio,rows,branch,tau,Q,R0,Ri,indicator):
    from scipy.linalg import svd
    # Normalize root coordinates by sqrt(volume), so stress and compliance
    # have physical Pa and Pa^-1 units independently of cell size.
    vroot=np.sqrt(volume)
    R0=R0/vroot;Ri=Ri/vroot; G=G/vroot
    F,d,Vh=svd(R0,full_matrices=False)
    _,di,Vhi=svd(Ri,full_matrices=False)
    cutoff=np.sqrt(indicator)
    # Known exact topological rank is established upstream. Refuse a
    # band around the numerical cutoff, even when eigenvalue count agrees.
    if (rank<=0 or d[rank-1]<=2*cutoff or di[rank-1]<=2*cutoff or
        (rank<6 and (d[rank]>=.5*cutoff or di[rank]>=.5*cutoff))):
        raise ValueError("uncertain periodic creep stress rank")
    F=F[:,:rank];Z=Vh[:rank].T;Zi=Vhi[:rank].T
    P=Z@Z.T
    if np.linalg.norm(Zi@Zi.T-P)>1e-8:
        raise ValueError("inconsistent periodic creep endpoint stress support")
    size=float(np.max(abs(stress)))
    if size and np.linalg.norm(stress/size-P@(stress/size))>1e-10*np.linalg.norm(stress/size):
        raise ValueError("stress outside admissible periodic subspace")
    # Unit generalized loads on every resolved physical direction; all
    # residuals are checked columnwise, including weak directions.
    # Work in reduced coordinates so extreme directional contrasts do not
    # hide under a full-tensor normalization.
    D0=np.diag(1/d[:rank]**2)
    S=F/d[:rank]  # physical root under unit admissible stress
    Dinf=(Z.T@Zi/di[:rank]**2)@(Zi.T@Z)
    Qc=np.column_stack((Q,F))
    # Independent fully relaxed endpoint from physical weighted roots.
    if not np.isfinite(Dinf).all() or np.linalg.eigvalsh(Dinf)[0]<=0:
        raise ValueError("unresolved periodic creep compliance")
    # Relative checks on energy-conjugate scaled compliance.
    w,V=np.linalg.eigh(Dinf)
    invroot=V/np.sqrt(w)
    def mismatch(A,B):
        return float(np.linalg.norm(invroot.T@(A-B)@invroot))
    energy=0.;ef=0.;em=0.
    f=np.arange(B.shape[1])%6<3
    def check(p,R):
        nonlocal energy,ef,em
        def eq(mask):
            norm=np.linalg.norm(B[:,mask].data)
            num=np.linalg.norm(B[:,mask].T@p,axis=0)
            den=norm*np.linalg.norm(p,axis=0)
            return float(np.max(np.divide(num,den,out=np.where(num==0,0.,np.inf),where=den>0)))
        ef=max(ef,eq(f));em=max(em,eq(~f))
        # G^T p = prescribed Z, while elastic strain follows from the
        # component in instantaneous admissible root coordinates.
        energy=max(energy,float(np.max(np.linalg.norm(G.T@p-Z,axis=0))))
    check(S,S)
    out=np.empty((len(times),rank,rank))
    if len(branch):
        root=np.sqrt(branch);D=1/np.sqrt(tau)
        X=(root*D)[:,None]*Qc[rows]
        H=np.diag(D*D)-X@X.T
        lam,U=np.linalg.eigh(H)
        if (lam[0]<=0 or lam[-1]/lam[0]>1e10 or
                lam[0]<np.min(ratio)/np.max(tau)*(1-1e-8)):
            raise ValueError("unresolved periodic creep state conditioning")
        J=(root*D)[:,None]*S[rows]
        coeff=U.T@J
        modal=coeff/np.sqrt(lam[:,None])
        increment=modal.T@modal
        if not np.isfinite(increment).all() or mismatch(D0+increment,Dinf)>1e-8:
            raise ValueError("unresolved periodic creep endpoint")
        if np.linalg.norm(increment)<=256*np.finfo(float).eps*np.linalg.norm(D0):
            raise ValueError("unresolved creep increment")
        samples={0,len(times)//2,len(times)-1}
        for i,t in enumerate(times):
            grow=-np.expm1(-t*lam)
            weighted=np.sqrt(grow)[:,None]*modal
            out[i]=D0+weighted.T@weighted
            if i in samples:
                y=U@((grow/lam)[:,None]*coeff)
                v=np.zeros_like(S)
                np.add.at(v,rows,(root*D)[:,None]*y)
                R=S+Qc@(Qc.T@v)
                p=R-v
                check(p,R)
                energy=max(energy,mismatch(S.T@R,out[i]))
                # Instantaneous power balance and local dissipation in the
                # original viscous states (all resolved stress columns).
                q=y*(D/root)[:,None] # original branch viscous strain
                qdot=(R[rows]-q)/tau[:,None]
                vd=np.zeros_like(S);np.add.at(vd,rows,branch[:,None]*qdot)
                rd=Qc@(Qc.T@vd)
                storage=np.sum(ratio[:,None]*R*rd,axis=0)+np.sum(branch[:,None]*(R[rows]-q)*(rd[rows]-qdot),axis=0)
                diss=np.sum((branch/tau)[:,None]*(R[rows]-q)**2,axis=0)
                power=np.diag(S.T@vd)
                scale=np.maximum.reduce([abs(power),abs(storage),diss,np.full_like(diss,np.finfo(float).tiny)])
                # Near complete relaxation, subtraction in qdot is noisy;
                # require absolute error relative to a local initial-rate scale.
                floor=np.max(1/tau)*np.diag(Dinf)*1e-10
                energy=max(energy,float(np.max(abs(power-storage-diss)/np.maximum(scale,floor))))
    else:
        out[:]=D0
        energy=max(energy,mismatch(D0,Dinf))
    if not np.isfinite(out).all() or not np.isfinite([ef,em,energy]).all() or max(ef,em,energy)>1e-8:
        raise ValueError("unresolved periodic creep equilibrium or energy consistency")
    tol=256*np.finfo(float).eps*np.linalg.norm(Dinf)
    if len(out)>1 and np.min(np.linalg.eigvalsh(out[1:]-out[:-1]))<-tol:
        raise ValueError("unresolved periodic creep monotonicity")
    # Construct symmetric compliance by explicitly mirroring the computed
    # reduced Gram matrices; do not use numerical full-matrix pseudoinverse.
    def lift(A):
        M=Z@A@Z.T
        return .5*(M+M.swapaxes(-1,-2))
    full=lift(out);Dzero=lift(D0);Deq=lift(Dinf)
    full[0]=Dzero if times[0]==0 else full[0]
    with np.errstate(over="ignore",under="ignore",invalid="ignore"):
        strain=full@stress
        # This positive quadratic stress-compliance response is a
        # representability check, not the evolving stored free energy.
        work=strain@(.5*stress)
    if not np.isfinite(strain).all() or not np.isfinite(full).all():
        raise ValueError("nonfinite periodic creep response")
    if size and (np.any(np.max(abs(strain),axis=1)<np.finfo(float).tiny) or
            not np.isfinite(work).all() or np.any(work<np.finfo(float).tiny)):
        raise ValueError("unresolved nonzero periodic creep strain or quadratic response")
    return PeriodicFrameCreep(_readonly(times),_readonly(stress),_readonly(strain),_readonly(full),
        _readonly(Dzero),_readonly(Deq),_readonly(P),_ORDER,volume,rank,ef,em,energy,ignored)


def _factor_residual(B0):
    norm=np.sqrt(np.asarray(B0.power(2).sum(axis=0)).ravel())
    if not np.isfinite(norm).all() or np.any(norm<=0):
        raise ValueError("unresolved periodic frame compatibility")
    A=(B0@diags(1/norm)).tocsc()
    K=(A.T@A).tocsc()
    try:
        lu=splu(K)
    except RuntimeError as exc:
        raise ValueError("unresolved periodic frame equilibrium") from exc
    inv=LinearOperator(K.shape,matvec=lu.solve,rmatvec=lambda v:lu.solve(v,trans="T"))
    cond=float(onenormest(inv))*float(abs(K).sum(axis=0).max())
    if not np.isfinite(cond) or cond>1e10:
        raise ValueError("ill-conditioned scaled normal equations")
    return A,lu,cond,norm


def _internal_thermal_component(items, alpha):
    """Project one contractible component; remove all six root DOFs."""
    a0=alpha[items[0][-1]]
    scale=max(abs(alpha[k]-a0) for *_,k in items)
    ids=sorted({j for i,j,*_ in items}|{i for i,j,*_ in items})
    if scale==0 or len(items)==len(ids)-1:
        return 0.,0.,0. # identical CTE or connected tree: exact compatibility
    rows={i:k for k,i in enumerate(ids)}
    ir=[];jc=[];vv=[];GG=[];tt=[]
    for b,(i,j,d,L,T,Q,k) in enumerate(items):
        r,c=np.nonzero(T)
        dof=np.r_[6*rows[i]+np.arange(6),6*rows[j]+np.arange(6)]
        ir.extend(r+6*b);jc.extend(dof[c]);vv.extend(T[r,c])
        GG.append(Q)
        tt.append(L@np.r_[d*((a0-alpha[k])/scale),0.,0.,0.])
    B=coo_matrix((vv,(ir,jc)),shape=(6*len(items),6*len(ids))).tocsc()
    G=np.vstack(GG); t=np.concatenate(tt)
    A,lu,cond,_=_factor_residual(B[:,6:])
    rt=t+A@lu.solve(-np.asarray(A.T@t))
    # Physically check all nodal forces/moments, even at gauge, plus zero
    # homogenized mechanical stress on all strain directions.
    d=max(np.linalg.norm(rt),np.linalg.norm(t)*np.sqrt(256*np.finfo(float).eps*max(1.,cond)))
    def relative(num,den):return float(num/den) if den else (0. if num==0 else np.inf)
    f=(np.arange(B.shape[1])%6)<3;eq=0.
    for k in (f,~f):
        M=B[:,k];eq=max(eq,relative(np.linalg.norm(M.T@rt),np.linalg.norm(M.data)*d))
    energy=float(rt@rt)
    hm=max(relative(np.linalg.norm(G.T@rt),np.linalg.norm(G)*d),
           relative(abs(energy-t@rt),np.linalg.norm(t)*d))
    energy=0.5*energy*scale**2
    if not np.isfinite([eq,hm,energy]).all() or max(eq,hm)>1e-8:
        raise ValueError("unresolved nonwinding thermal mismatch energy")
    return energy,eq,hm


def _id(x):
    if not isinstance(x, Integral) or isinstance(x, (bool,np.bool_,np.datetime64,np.timedelta64)):
        raise TypeError("exact integer edge IDs required")
    return int(x)

def _finite_real(x):
    if not isinstance(x,Real) or isinstance(x,(bool,np.bool_,np.datetime64,np.timedelta64)):return False
    try:return math.isfinite(float(x))
    except (ValueError,OverflowError,TypeError):return False

def _cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])

def _winding_basis(wind):
    """Exact integer winding span basis of dimension at most three."""
    a=next((v for v in wind if any(v)),None)
    if a is None:return ()
    b=next((v for v in wind if any(_cross(a,v))),None)
    if b is None:return (a,)
    normal=_cross(a,b)
    c=next((v for v in wind if sum(x*y for x,y in zip(normal,v))),None)
    return (a,b) if c is None else (a,b,c)


def _add_rational_rank(pivots,row):
    """Eliminate only six engineering strain entries with exact fractions."""
    for k,v in sorted(pivots.items()):
        if row[k]:
            q=row[k]
            row=[a-q*b for a,b in zip(row,v)]
    k=next((j for j,a in enumerate(row) if a),None)
    if k is not None:
        q=row[k];pivots[k]=[a/q for a in row]


def _rank_rows_from_winding(basis,cell):
    """Symmetric macrostrain restrictions on the physical winding span."""
    physical=[tuple(sum(x*y for x,y in zip(row,v)) for row in cell) for v in basis]
    for i,w in enumerate(physical):
        for v in physical[i:]:
            yield [w[a]*v[b] if a==b else (w[a]*v[b]+w[b]*v[a])/2 for a,b in _VOIGT]

def _readonly(a):
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)

def homogenize_periodic_frame(graph, cell, image_shift, *, length_unit, material_override=None, beam_model="euler_bernoulli", thermal_expansion_per_K_by_edge_id=None, section_override=None, solver="direct"):
    """Homogenize straight, fully welded isotropic circular beams at small strain.

    Cell is three positive orthogonal lengths or a right-handed 3×3 matrix with
    column cell vectors. Masked arrays (including masked rows and all-False
    masks) are not supported. Graph positions, radii, and cell use length_unit.
    Shifts are three signed lattice integers by stable edge ID for node_j
    relative to node_i. Unspecified shifts are zero; no minimum-image inference.
    One Material overrides all edges, or a stable edge-ID mapping overrides a
    subset. Material properties are in SI; the input graph is unchanged.

    The default Euler–Bernoulli model neglects transverse shear deformation.
    Choose beam_model='timoshenko' for the circular Timoshenko approximation
    with shear coefficient 0.9. Both are small-strain beam theories.
    The direct elastic/thermoelastic solver admits explicit stable-ID
    RectangularBeamSection overrides in SI with local y orientation.
    Rectangular shear coefficient is 5/6; the graph radius is unchanged.
    The iterative circular and hereditary paths are unchanged.
    Periodic translations and microrotations relax under symmetric macrostrain,
    with no imposed macro curvature. Nonwinding components contribute zero
    relaxed effective stiffness (they may contribute to the affine estimate).
    Numerical checks guard the equilibrated result, not material calibration,
    statistical RVE convergence, or a certified weak-direction error bound.
    Translation and rotation fluctuations (nodes, 3, 6) are derivatives
    in metres and radians per unit engineering macrostrain. Rows are sorted
    by exact stable node ID and include only winding components. The lowest-ID
    node of each component fixes translation; rank-one components also have
    one fixed rotation component. Add affine motion separately.
    kinematic_stiffness_rank is exact for positive, fully welded linear beam
    energies; it need not equal the count of numerically resolved modes.

    solver="direct" is the unchanged reference (2500 nodes/edges).
    solver="amg-cg" uses the optional solid-iterative dependency for a
    single connected full-winding mechanical cell (120000 nodes / 1000000
    edges), with numerical primal and independent routed-dual diagnostics.
    It does not estimate a normal-matrix condition number; the direct-only
    condition and roundoff fields are None. It rejects unresolved directions,
    radius/length below 0.002, length or modulus contrast above 1000, and
    effective principal energies below 1e-5 of the affine tensor norm.
    It does not support temperature or time-dependent homogenization.
    The dual evidence is not a rigorous floating-point certificate.

    A complete thermal_expansion_per_K_by_edge_id map opts into uniform
    prescribed temperature and returns typed thermoelastic coefficients.
    CTE is axial, signed and in 1/K. Energy coefficients multiply DeltaT²,
    not DeltaT²/2; they describe mechanical energy, not heat capacity.
    Stress-free coefficients are None if any mechanical mode is unresolved.
    Contractible components contribute no effective stress or stiffness.
    In thermal mode any stored internal mismatch energy from their closed
    loops is computed separately without changing the mechanical matrix.
    The temperature fluctuation arrays (nodes, 3) use the same winding IDs
    and gauge, in metres/K and radians/K at zero imposed macrostrain; combine
    with the mechanical columns for any prescribed engineering macrostrain.
    Stress-free fields are available only with resolved full stiffness rank
    and are evaluated about the centered thermal reference to avoid
    cancellation of a large uniform expansion. They are infinitesimal
    responses, not a thermal conduction solve.
    """
    return _homogenize_periodic_frame_impl(graph, cell, image_shift,
        length_unit=length_unit, material_override=material_override,
        beam_model=beam_model, thermal_expansion_per_K_by_edge_id=thermal_expansion_per_K_by_edge_id, section_override=section_override, solver=solver)


def _homogenize_periodic_frame_impl(graph, cell, image_shift, *, length_unit,
        material_override, beam_model, thermal_expansion_per_K_by_edge_id, harmonic=None, relaxation=None, solver="direct", section_override=None, history=None):
    if not isinstance(beam_model,str) or beam_model not in ("euler_bernoulli","timoshenko"):
        raise ValueError("unsupported beam_model")
    if not isinstance(graph,StructureGraph) or graph.dimension != 3:
        raise ValueError("expected a three-dimensional StructureGraph")
    if not isinstance(length_unit,str) or length_unit not in LENGTH_FACTORS:
        raise ValueError("explicit supported length_unit required")
    if np.ma.isMaskedArray(cell) or (isinstance(cell, (list, tuple))
            and any(np.ma.isMaskedArray(row) for row in cell)):
        raise ValueError("unmasked periods or 3-by-3 cell required")
    if not isinstance(solver,str) or solver not in ("direct","amg-cg"):
        raise ValueError("periodic frame solver must be direct or amg-cg")
    if solver=="amg-cg":
        if thermal_expansion_per_K_by_edge_id is not None or relaxation is not None:
            raise ValueError("amg-cg supports only linear mechanical periodic homogenization")
        from ._periodic_frame_amg import _MAX_NODES,_MAX_EDGES,require_amg
        if not 1<=len(graph.edges)<=_MAX_EDGES or not 1<=len(graph.nodes)<=_MAX_NODES:
            raise ValueError("iterative periodic frame size exceeds supported range")
        require_amg()
    elif not 1<=len(graph.edges)<=2500 or not 1<=len(graph.nodes)<=2500:
        raise ValueError("periodic frame size exceeds supported range")
    from .sections import _resolve_rectangular_sections, _rectangular_properties, _rectangular_axes
    rectangles=_resolve_rectangular_sections(graph,section_override)
    if rectangles and (solver!="direct" or harmonic is not None or relaxation is not None or history is not None):
        raise ValueError("rectangular section requires direct elastic/thermoelastic homogenization")
    _reject_temporal_values(cell, "periodic frame cell")
    raw=np.asarray(cell, dtype=object)
    if raw.shape not in ((3,), (3,3)) or not all(_finite_real(x) for x in raw.flat):
        raise ValueError("expected three periods or a real 3-by-3 cell")
    c=np.asarray(raw,float)
    if c.shape==(3,):
        if np.any(c<=0):raise ValueError("orthogonal periods must be positive")
        c=np.diag(c)
    fac=Fraction(float(LENGTH_FACTORS[length_unit]))
    c_exact=[[Fraction(float(x))*fac for x in row] for row in c]
    c_SI=np.asarray(c)*float(fac)
    volume=float(np.linalg.det(c_SI)); h=np.cbrt(volume)
    if not np.isfinite(volume) or volume<=0 or not 1e-10<=h<=1e3 or np.linalg.cond(c_SI)>1e4:
        raise ValueError("right-handed, numerically resolved bounded 3D cell required")
    if not isinstance(image_shift,Mapping):raise TypeError("image_shift must be an edge-ID mapping")
    edges=set(graph.edges); shifts={}
    thermal=thermal_expansion_per_K_by_edge_id is not None
    alpha={}
    if thermal:
        amap=thermal_expansion_per_K_by_edge_id
        if not isinstance(amap,Mapping) or len(amap)!=len(edges):
            raise ValueError("thermal expansion requires a complete edge-ID mapping")
        for key,value in amap.items():
            key=_id(key)
            if key not in edges or not _finite_real(value) or abs(value)>1e-2:
                raise ValueError("thermal expansion needs finite supported 1/K coefficients by edge ID")
            value=float(value)
            if value!=0 and abs(value)<1e-15:
                raise ValueError("thermal expansion coefficient below supported nonzero scale")
            alpha[key]=value
        if set(alpha)!=edges:
            raise ValueError("thermal expansion requires a complete edge-ID mapping")


    for key,v in image_shift.items():
        key=_id(key)
        if key not in edges:raise ValueError("unknown shifted edge ID")
        try: v=tuple(v)
        except TypeError as exc:raise ValueError("expected three signed image integers") from exc
        if len(v)!=3:raise ValueError("expected three signed image integers")
        v=tuple(_id(x) for x in v)
        if any(abs(x)>10**6 for x in v):raise ValueError("image shift outside supported range")
        shifts[key]=v
    if material_override is None or isinstance(material_override,Material):
        override={k:material_override for k in edges} if material_override is not None else {}
    elif isinstance(material_override,Mapping):
        override={_id(k):v for k,v in material_override.items()}
        if set(override)-edges:raise ValueError("unknown material override edge ID")
    else:raise TypeError("material_override must be a Material or edge-ID mapping")
    ids=sorted(graph.nodes); rows={k:i for i,k in enumerate(ids)}
    xyz={}
    for k in ids:
        v=graph.nodes[k].position
        if len(v)!=3 or not all(_finite_real(x) for x in v):
            raise ValueError("expected finite three-dimensional coordinates")
        xyz[k]=tuple(Fraction(float(x))*fac for x in v)
    # The existing direct/thermal/harmonic routes retain their original
    # list-based owner. Only the bounded large linear AMG route packs rows.
    packed=solver=="amg-cg" and len(edges)>=_PACKED_LINEAR_MIN_EDGES
    if packed:
        from ._periodic_storage import _PackedPeriodicMembers
        inc=None;prepared=_PackedPeriodicMembers(len(edges),ids,rows,shifts)
        from functools import lru_cache
        @lru_cache(maxsize=128)
        def exact_translation(shift):
            return tuple(sum(x*s for x,s in zip(row,shift)) for row in c_exact)
    else:
        inc={k:[] for k in ids};prepared=[]
    for key,e in sorted(graph.edges.items()):
        if e.internal_points is not None and np.size(e.internal_points):
            raise ValueError("subdivide curved geometry into explicit straight edges")
        i,j=e.node_i,e.node_j; shift=shifts.get(key,(0,0,0))
        if packed:
            offset=exact_translation(shift)
            d=np.array([float(b-a+c) for a,b,c in zip(xyz[i],xyz[j],offset)])
        else:
            inc[i].append((j,shift));inc[j].append((i,tuple(-x for x in shift)))
            d=np.array([float(b-a+sum(x*s for x,s in zip(row,shift)))
                        for a,b,row in zip(xyz[i],xyz[j],c_exact)])
        L=float(np.linalg.norm(d))
        if not _finite_real(e.radius):raise ValueError("finite real radius required")
        radius=float(e.radius)*float(fac)
        if key in rectangles:
            rect=rectangles[key]
            if not (1e-10<=L<=1e3 and 1e-6<=L/h<=1e6 and 2e-5<=min(rect.width_m,rect.depth_m)/L<=max(rect.width_m,rect.depth_m)/L<=.2):
                raise ValueError("rectangular section outside supported slender-beam range")
        elif not (1e-10<=L<=1e3 and 1e-5<=radius/L<=.1 and 1e-6<=L/h<=1e6):
            raise ValueError("edge length or radius outside supported slender-beam range")
        m=override.get(key,e.material)
        if not isinstance(m,Material) or m.is_anisotropic:
            raise ValueError("isotropic circular beam material is required")
        E,nu,G=m.youngs_modulus,m.poissons_ratio,m.shear_modulus
        if not all(_finite_real(x) for x in (E,nu,G)) or not (1e3<=E<=1e13 and -.95<nu<.499):
            raise ValueError("material outside supported isotropic range")
        if not np.isclose(G,E/(2*(1+nu)),rtol=1e-10,atol=0):
            raise ValueError("inconsistent isotropic shear modulus")
        if key in rectangles:
            A,Iy,Iz,J=_rectangular_properties(rectangles[key])
            properties=dict(A=A,Iy=Iy,Iz=Iz,J=J,E=float(E),G=float(G))
        else:
            properties=circular_properties(radius,float(E),float(nu))
        member=(i,j,d,properties,key)
        if packed:prepared.append(member,L)
        else:prepared.append(member)
    if packed:inc=prepared.seal()
    comp={}; roots={}; gauge=set(); ignored=0; strain_pivots={}
    # Exact integer winding from a spanning-tree lift. Rank-one components
    # retain one free common rigid rotation; pin one nonzero axis component.
    for root in ids:
        if root in comp:continue
        lift={root:(0,0,0)}; todo=[root]; wind=[]
        while todo:
            u=todo.pop()
            for v,s in inc[u]:
                x=tuple(a+b for a,b in zip(lift[u],s))
                if v not in lift:lift[v]=x;todo.append(v)
                elif x!=lift[v]:wind.append(tuple(a-b for a,b in zip(x,lift[v])))
        basis=_winding_basis(wind);rank=len(basis)
        for constraint in _rank_rows_from_winding(basis,c_exact):_add_rational_rank(strain_pivots,constraint)
        comp.update({k:rank for k in lift})
        r=6*rows[root]
        if rank==0:
            if thermal: roots.update(dict.fromkeys(lift,root))
            ignored+=1
            gauge.update(6*rows[k]+a for k in lift for a in range(6))
        else:
            gauge.update(range(r,r+3))
            if rank==1:
                v=[sum(x*y for x,y in zip(row,basis[0])) for row in c_exact]
                gauge.add(r+3+max(range(3),key=lambda a:abs(v[a])))
    if solver=="amg-cg":
        if len(strain_pivots)!=6 or gauge!={0,1,2} or ignored:
            raise ValueError("amg-cg requires one connected full-winding periodic cell")
        if packed:
            lengths=prepared.lengths
            radii=np.sqrt(prepared.properties[:,2]/np.pi)
            moduli=prepared.properties[:,:2]
        else:
            lengths=np.array([np.linalg.norm(d) for i,j,d,section,key in prepared])
            radii=np.sqrt(np.array([section["A"] for i,j,d,section,key in prepared])/np.pi)
            moduli=np.array([(section["E"],section["G"]) for i,j,d,section,key in prepared])
        if (np.any(radii/lengths<.002) or lengths.max()/lengths.min()>1000. or
                np.any(moduli.max(axis=0)/moduli.min(axis=0)>1000.)):
            raise ValueError("iterative periodic frame length, slenderness or material contrast outside supported range")
    if relaxation is not None:
        # Contractible components have no effective states. Count only
        # winding members, before any beam compatibility or dense state
        # allocation; the source graph already has its own size gate.
        branch_count=sum(len(relaxation[1][key][1]) for i,j,d,section,key in prepared if comp[i]!=0)
        if 6*branch_count>1536:
            raise ValueError("periodic relaxation active branch state limit (1536)")
    rr=[];cc=[];vv=[];blocks=[]; affine_sum=np.zeros((6,6))
    Tb=[]; thermal_blocks={}; harmonic_edges=[]
    if thermal:
        winding=[key for i,j,d,section,key in prepared if comp[i]!=0]
        a0=alpha[min(winding)] if winding else 0.
        ascale=max((abs(alpha[k]-a0) for k in winding),default=0.)
        theta_ref=np.array([a0,a0,a0,0.,0.,0.])
    if packed:
        # Full-rank connected linear AMG cells include every member.
        # Assemble ordered compatibility COO into fixed numeric buffers.
        from .fracture._beam import _circular_end_stiffness_batch
        count=len(prepared);rr=np.empty(72*count,dtype=np.int32)
        cc=np.empty(72*count,dtype=np.int32);vv=np.empty(72*count)
        blocks=np.empty((count,6,6));cursor=0;block_count=0
        for start in range(0,count,4096):
            stop_member=min(start+4096,count)
            d=prepared.deltas[start:stop_member];props=prepared.properties[start:stop_member]
            first=prepared.row_indices[start:stop_member,0];second=prepared.row_indices[start:stop_member,1]
            K=_circular_end_stiffness_batch(d,props,model=beam_model,kappa=.9)
            try:L=np.linalg.cholesky(.5*(K+K.transpose(0,2,1))).transpose(0,2,1)
            except np.linalg.LinAlgError as exc:raise ValueError("edge section energy is not numerically resolved") from exc
            n=len(d);cross=np.zeros((n,3,3));x,y,z=d.T
            cross[:,0,1]=-z;cross[:,0,2]=y;cross[:,1,0]=z
            cross[:,1,2]=-x;cross[:,2,0]=-y;cross[:,2,1]=x
            P=np.zeros((n,6,12));P[:,:3,:3]=-_I;P[:,:3,3:6]=cross/h
            P[:,:3,6:9]=_I;P[:,3:,3:6]=-_I/h;P[:,3:,9:12]=_I/h
            affine=np.zeros((n,6,6))
            for k,(a,b) in enumerate(_VOIGT):
                affine[:,a,k]=d[:,b] if a==b else .5*d[:,b]
                if a!=b:affine[:,b,k]=.5*d[:,a]
            Q=L@affine;affine_sum+=np.sum(Q.transpose(0,2,1)@Q,axis=0)
            T=L@P;mi,r,cj=np.nonzero(T)
            dof=np.concatenate((6*first[:,None]+np.arange(6),6*second[:,None]+np.arange(6)),axis=1)
            stop=cursor+len(r);rr[cursor:stop]=6*(block_count+mi)+r
            cc[cursor:stop]=dof[mi,cj];vv[cursor:stop]=T[mi,r,cj]
            blocks[block_count:block_count+n]=Q;cursor=stop;block_count+=n
        del d,props,first,second,K,L,cross,P,affine,Q,T,mi,r,cj,dof
    for i,j,d,section,key in (() if packed else prepared):
        if key in rectangles:
            R=_rectangular_axes(d,rectangles[key])
            K=element_stiffness(np.zeros(3),d,section,model=beam_model,kappa=5/6,roll_seed=R[:,2])[6:,6:]
        else:
            K=element_stiffness(np.zeros(3),d,section,model=beam_model,kappa=.9)[6:,6:]
        try:L=np.linalg.cholesky(.5*(K+K.T)).T
        except np.linalg.LinAlgError as exc:raise ValueError("edge section energy is not numerically resolved") from exc
        x,y,z=d; cross=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        P=np.block([[-_I,cross/h,_I,_O],[_O,-_I/h,_O,_I/h]])
        G=np.zeros((6,6))
        for k,(a,b) in enumerate(_VOIGT):
            G[a,k]=d[b] if a==b else .5*d[b]
            if a!=b:G[b,k]=.5*d[a]
        Q=L@G
        affine_sum+=Q.T@Q
        if comp[i]==0:
            if thermal:
                thermal_blocks.setdefault(roots[i],[]).append((i,j,d,L,L@P,Q,key))
            continue
        if thermal and ascale:
            eigen=np.r_[d*((a0-alpha[key])/ascale),0.,0.,0.]
            Tb.append(L@eigen)
        T=L@P; r,cj=np.nonzero(T)
        dof=np.r_[6*rows[i]+np.arange(6),6*rows[j]+np.arange(6)]
        rr.extend((r+6*len(blocks)).tolist()); cc.extend(dof[cj].tolist()); vv.extend(T[r,cj].tolist())
        blocks.append(Q)
        if harmonic is not None or relaxation is not None:harmonic_edges.append(key)
    if not np.isfinite(affine_sum).all():raise ValueError("nonfinite affine cell energy")
    def checklocals():
        terms=[_internal_thermal_component(items,alpha) for items in thermal_blocks.values()]
        nonwind=math.fsum(a for a,b,c in terms)/volume
        if not np.isfinite(nonwind):
            raise ValueError("nonfinite nonwinding mismatch energy")
        return nonwind,max((b for a,b,c in terms),default=0.),max((c for a,b,c in terms),default=0.)
    if len(blocks)==0:
        if harmonic is not None:
            return _harmonic_periodic_result(None,None,None,volume,[],harmonic,0,ignored)
        if relaxation is not None:
            return _relaxation_periodic_result(None,None,None,volume,[],relaxation,0,ignored)
        z=_readonly(np.zeros((6,6)))
        mechanical=PeriodicFrameHomogenization(z,_readonly(affine_sum/volume),z,_ORDER,"Pa",volume,0.,0.,0.,0.,0.,0,ignored,beam_model,0,(),_readonly(np.zeros((0,3,6))),_readonly(np.zeros((0,3,6))))
        if not thermal:return mechanical
        nonwind,neq,nhm=checklocals()
        return PeriodicFrameThermoelastic(mechanical,_readonly(np.zeros(6)),nonwind,None,None,neq,nhm,nonwind,_readonly(np.zeros((0,3))),_readonly(np.zeros((0,3))))
    if packed:
        if block_count!=len(prepared):raise ValueError("unresolved iterative member assembly")
        B=coo_matrix((vv[:cursor],(rr[:cursor],cc[:cursor])),shape=(6*block_count,6*len(ids))).tocsc()
        G=blocks.reshape(-1,6)
    else:
        B=coo_matrix((vv,(rr,cc)),shape=(6*len(blocks),6*len(ids))).tocsc()
        G=np.vstack(blocks)
    keep=np.array([i for i in range(B.shape[1]) if i not in gauge],dtype=int)
    if harmonic is not None:
        if packed:
            harmonic_edges=prepared.keys
            del rr,cc,vv,blocks,xyz,inc,comp,roots,gauge,edges,lift,todo,wind,basis,lengths,radii,moduli,override
        return _harmonic_periodic_result(B,G,keep,volume,harmonic_edges,harmonic,len(strain_pivots),ignored,iterative=solver=="amg-cg")
    if relaxation is not None:
        return _relaxation_periodic_result(B,G,keep,volume,harmonic_edges,relaxation,len(strain_pivots),ignored)
    if solver=="amg-cg":
        from ._periodic_frame_amg import solve_amg
        del rr,cc,vv,blocks
        if packed:
            del xyz,inc,comp,roots,gauge,edges,lift,todo,wind,basis,strain_pivots,lengths,radii,moduli,override
        if history is not None:
            from ._linear_periodic_history import _solve_linear_history
            return _solve_linear_history(B,G,keep,volume,prepared,ids,rows,shifts,h,beam_model,history)
        return solve_amg(B,G,keep,volume,affine_sum,prepared,ids,rows,shifts,h,beam_model)
    B0=B[:,keep]
    A,lu,cond,norm=_factor_residual(B0)
    try:
        W=lu.solve(-np.asarray(A.T@G))
    except RuntimeError as exc:raise ValueError("unresolved periodic frame equilibrium") from exc
    if not np.isfinite(W).all():raise ValueError("nonfinite micro solution")
    R=G+A@W
    f=(np.arange(B.shape[1])%6)<3
    C=R.T@R/volume; S=G.T@R/volume
    Aff=affine_sum/volume
    if not (np.isfinite(C).all() and np.isfinite(Aff).all() and np.isfinite(S).all()):
        raise ValueError("nonfinite periodic energy")
    ev,V=np.linalg.eigh(C)
    indicator=256*np.finfo(float).eps*max(1.,cond)*np.linalg.norm(Aff)
    # Check Cartesian and principal strain directions; near-null responses
    # normalized by an explicit roundoff indicator rather than dividing noise.
    Rdirs=np.column_stack((R,R@V)); imbalance=B.T@Rdirs
    response_norm=np.maximum(np.linalg.norm(Rdirs,axis=0),np.sqrt(max(0.,indicator*volume)))
    def equilibrium(mask):
        norms=np.linalg.norm(B[:,mask].data)*response_norm
        numer=np.linalg.norm(imbalance[mask],axis=0)
        return float(np.max(np.divide(numer,norms,out=np.zeros_like(numer),where=norms>0)))
    ef,em=equilibrium(f),equilibrium(~f)
    denom=np.linalg.norm(Aff)
    hm=float(np.linalg.norm(C-S)/denom) if denom else 0.
    resolved=ev>indicator
    exact_rank=len(strain_pivots)
    if np.count_nonzero(resolved)>exact_rank:raise ValueError("numerical effective rank contradicts welded kinematics")
    if np.any(resolved):
        Z=V[:,resolved]; err=Z.T@(C-S)@Z
        lam=ev[resolved];scale=np.sqrt(lam[:,None]*lam[None,:])
        hm=max(hm,float(np.max(abs(err/scale))))
    if not np.isfinite([ef,em,hm,indicator]).all() or max(ef,em,hm)>1e-8:
        raise ValueError("periodic equilibrium or resolved energy consistency not resolved")
    # Undo the existing diagonal equilibrium scaling. Rotations were
    # represented as h*theta in the beam compatibility matrix.
    fluctuation=np.zeros((B.shape[1],6))
    fluctuation[keep]=W/norm[:,None]
    fluctuation=fluctuation.reshape(len(ids),6,6)
    winding_mask=np.array([comp[i]>0 for i in ids],dtype=bool)
    translation=fluctuation[winding_mask,:3,:]
    rotation=fluctuation[winding_mask,3:,:]/h
    if not (np.isfinite(translation).all() and np.isfinite(rotation).all()):
        raise ValueError("unresolved periodic displacement fluctuation")
    mechanical=PeriodicFrameHomogenization(
        _readonly(C),_readonly(Aff),_readonly(S),_ORDER,"Pa",volume,
        ef,em,hm,cond,float(indicator),int(np.count_nonzero(resolved)),ignored,beam_model,exact_rank,
        tuple(i for i,a in zip(ids,winding_mask) if a),_readonly(translation),_readonly(rotation))
    if not thermal:
        return mechanical
    # Mechanical columns and their solve above are unmodified. Reuse the
    # existing equilibrated scaled normal matrix factor for one more RHS.
    Wt=np.zeros(W.shape[0])
    if ascale:
        thermal_aff=np.concatenate(Tb)
        if np.any(thermal_aff):
            Wt=lu.solve(-np.asarray(A.T@thermal_aff))
            rt=thermal_aff+A@Wt
        else:
            rt=thermal_aff
        r_con=ascale*rt-R@theta_ref
        g_con=ascale*thermal_aff-G@theta_ref
    else:
        r_con=-R@theta_ref
        g_con=-G@theta_ref
    hs=R.T@r_con/volume
    constrained=float(r_con@r_con)/(2*volume)
    scalar_scale=float(np.linalg.norm(g_con))
    if ascale:
        scalar_scale=max(scalar_scale,ascale*np.linalg.norm(thermal_aff))
    floor=scalar_scale*np.sqrt(256*np.finfo(float).eps*max(1.,cond))
    response=max(floor,np.linalg.norm(r_con))
    def eq_check(component):
        M=B[:,component]
        div=np.linalg.norm(M.data)*response
        num=np.linalg.norm(M.T@r_con)
        return float(num/div) if div else (0. if num==0 else np.inf)
    teq=max(eq_check(f),eq_check(~f))
    if ascale:
        # Check mismatch separately: a large uniform part must not mask
        # bad equilibrium on the much smaller nonuniform thermal response.
        dnorm=max(np.linalg.norm(rt),np.linalg.norm(thermal_aff)*
                  np.sqrt(256*np.finfo(float).eps*max(1.,cond)))
        for component in (f,~f):
            M=B[:,component]
            d=np.linalg.norm(M.data)*dnorm
            n=np.linalg.norm(M.T@rt)
            teq=max(teq,float(n/d) if d else (0. if n==0 else np.inf))
    v_mech=float(np.linalg.norm(G))*response/volume
    v_therm=scalar_scale*response/volume
    ds=np.linalg.norm(hs-G.T@r_con/volume)
    de=abs(2*constrained-g_con@r_con/volume)
    if (v_mech==0 and ds!=0) or (v_therm==0 and de!=0):
        raise ValueError("unresolved thermal conjugacy")
    thm=max(float(ds/v_mech) if v_mech else 0.,float(de/v_therm) if v_therm else 0.)
    alpha_free=None; free=None; free_scaled=None
    if exact_rank==6 and np.all(resolved):
        if ascale:
            # Minimize in the centered projection. SVD solve avoids
            # squaring the condition of R and energy uses residual norm,
            # never subtracting two almost equivalent thermal terms.
            from scipy.linalg import lstsq
            du,_,rank,_=lstsq(R,-rt,lapack_driver="gelsd",cond=None)
            if rank!=6:raise ValueError("unresolved stress-free expansion")
            rq=rt+R@du
            free=float(rq@rq)*(ascale*ascale)/(2*volume)
            # Macro-stress recovery verifies actual relaxed energy minimizer.
            den=np.linalg.norm(R)*max(np.linalg.norm(rt),np.linalg.norm(rq))
            if den and np.linalg.norm(R.T@rq)>1e-10*den:raise ValueError("unresolved zero macro stress")
            alpha_free=theta_ref+ascale*du
            free_scaled=ascale*(Wt+W@du)
        else:
            free=0.; alpha_free=theta_ref; free_scaled=np.zeros(W.shape[0])
        alpha_free=_readonly(alpha_free)
    if not np.isfinite([teq,thm,constrained,*hs]).all() or max(teq,thm)>1e-8:
        raise ValueError("unresolved periodic thermal equilibrium or energy consistency")
    if alpha_free is not None:
        if not np.isfinite(alpha_free).all() or not np.isfinite(free):
            raise ValueError("nonfinite stress-free thermoelastic result")
        if free>constrained+1e-8*max(free,constrained):
            raise ValueError("unresolved thermal energy ordering")
    nonwind,neq,nhm=checklocals()
    constrained+=nonwind
    if free is not None:free+=nonwind
    if not np.isfinite(constrained) or (free is not None and not np.isfinite(free)):
        raise ValueError("nonfinite combined thermal mismatch energy")
    # The zero-macrostrain thermal residual is g_con + A times this
    # scaled combination, including the uniform thermal reference part.
    thermal_scaled=ascale*Wt-W@theta_ref
    def unpack_thermal(scaled):
        if scaled is None:return None,None
        thermal_field=np.zeros(B.shape[1])
        thermal_field[keep]=scaled/norm
        thermal_field=thermal_field.reshape(len(ids),6)[winding_mask]
        translation=thermal_field[:,:3]; rotation=thermal_field[:,3:]/h
        if not (np.isfinite(translation).all() and np.isfinite(rotation).all()):
            raise ValueError("unresolved periodic thermal fluctuation")
        return _readonly(translation),_readonly(rotation)
    return PeriodicFrameThermoelastic(mechanical,_readonly(hs),constrained,alpha_free,free,max(teq,neq),max(thm,nhm),nonwind,
        *unpack_thermal(thermal_scaled),*unpack_thermal(free_scaled))


def _prepare_periodic_frame_cell(graph, cell, length_unit, *, max_entries=2500):
    """Shared exact-represented SI cell validation for frame owners."""
    if not isinstance(graph,StructureGraph) or graph.dimension != 3:
        raise ValueError("expected a three-dimensional StructureGraph")
    if not isinstance(length_unit,str) or length_unit not in LENGTH_FACTORS:
        raise ValueError("explicit supported length_unit required")
    if (type(max_entries) is not int or not 1<=max_entries<=1000000
            or not 1<=len(graph.edges)<=max_entries or not 1<=len(graph.nodes)<=max_entries):
        raise ValueError("periodic frame size exceeds supported range")
    if np.ma.isMaskedArray(cell) or (isinstance(cell,(list,tuple)) and any(np.ma.isMaskedArray(row) for row in cell)):
        raise ValueError("unmasked periods or 3-by-3 cell required")
    _reject_temporal_values(cell, "periodic frame cell")
    raw=np.asarray(cell, dtype=object)
    if raw.shape not in ((3,), (3,3)) or not all(_finite_real(x) for x in raw.flat):
        raise ValueError("expected three periods or a real 3-by-3 cell")
    c=np.asarray(raw,float)
    if c.shape==(3,):
        if np.any(c<=0):raise ValueError("orthogonal periods must be positive")
        c=np.diag(c)
    fac=Fraction(float(LENGTH_FACTORS[length_unit]))
    c_exact=[[Fraction(float(x))*fac for x in row] for row in c]
    c_SI=np.asarray(c)*float(fac)
    volume=float(np.linalg.det(c_SI)); h=np.cbrt(volume)
    if not np.isfinite(volume) or volume<=0 or not 1e-10<=h<=1e3 or np.linalg.cond(c_SI)>1e4:
        raise ValueError("right-handed, numerically resolved bounded 3D cell required")
    return c_exact, c_SI, volume, h, fac


def _prepare_periodic_frame_members(graph, image_shift, material_override, c_exact, fac, h, *, rectangular_sections=None, pack_members=False):
    """Shared stable-ID straight member preparation, no solve."""
    from .sections import _rectangular_properties
    rectangles={} if rectangular_sections is None else rectangular_sections
    if not isinstance(image_shift,Mapping):raise TypeError("image_shift must be an edge-ID mapping")
    edges=set(graph.edges); shifts={}
    for key,v in image_shift.items():
        key=_id(key)
        if key not in edges or key in shifts:raise ValueError("unknown or repeated shifted edge ID")
        if np.ma.isMaskedArray(v):raise ValueError("unmasked image shift required")
        try: v=tuple(v)
        except TypeError as exc:raise ValueError("expected three signed image integers") from exc
        if len(v)!=3:raise ValueError("expected three signed image integers")
        v=tuple(_id(x) for x in v)
        if any(abs(x)>10**6 for x in v):raise ValueError("image shift outside supported range")
        shifts[key]=v
    if material_override is None or isinstance(material_override,Material):
        override={k:material_override for k in edges} if material_override is not None else {}
    elif isinstance(material_override,Mapping):
        override={}
        for k,v in material_override.items():
            k=_id(k)
            if k not in edges or k in override or not isinstance(v,Material):raise ValueError("material override requires unique known edge IDs and Material values")
            override[k]=v
    else:raise TypeError("material_override must be a Material or edge-ID mapping")
    ids=sorted(graph.nodes); rows={k:i for i,k in enumerate(ids)}
    xyz={}
    from fibernet.core.structure_graph import _reject_masked_coordinates
    for k in ids:
        v=graph.nodes[k].position
        _reject_masked_coordinates(v,"periodic member coordinates")
        if len(v)!=3 or not all(_finite_real(x) for x in v):
            raise ValueError("expected finite three-dimensional coordinates")
        xyz[k]=tuple(Fraction(float(x))*fac for x in v)
    if pack_members:
        from ._periodic_storage import _PackedPeriodicMembers
        if rectangles:raise ValueError("packed periodic members require circular sections")
        inc=None;prepared=_PackedPeriodicMembers(len(edges),ids,rows,shifts);resolved={}
    else:
        inc={k:[] for k in ids}; prepared=[]; resolved={}
    # A zero image adds exactly zero in Fraction arithmetic. Nonzero
    # lattice offsets repeat extensively; cache a bounded set of exact
    # translations without changing the rounded chord at all.
    from functools import lru_cache
    @lru_cache(maxsize=128)
    def exact_translation(shift):
        return tuple(sum(x*s for x,s in zip(row,shift)) for row in c_exact)
    for key,e in sorted(graph.edges.items()):
        if e.internal_points is not None and np.size(e.internal_points):
            raise ValueError("subdivide curved geometry into explicit straight edges")
        i,j=e.node_i,e.node_j; shift=shifts.get(key,(0,0,0))
        if not pack_members:
            inc[i].append((j,shift));inc[j].append((i,tuple(-x for x in shift)))
        if not any(shift):
            d=np.array([float(b-a) for a,b in zip(xyz[i],xyz[j])])
        else:
            offset=exact_translation(shift)
            d=np.array([float(b-a+c) for a,b,c in zip(xyz[i],xyz[j],offset)])
        L=float(np.linalg.norm(d))
        if not _finite_real(e.radius):raise ValueError("finite real radius required")
        radius=float(e.radius)*float(fac)
        if not (1e-10<=L<=1e3 and 1e-6<=L/h<=1e6):
            raise ValueError("edge length outside supported slender-beam range")
        if key in rectangles:
            section=rectangles[key]
            if not 2e-5<=min(section.width_m,section.depth_m)/L<=max(section.width_m,section.depth_m)/L<=.2:
                raise ValueError("rectangular section outside supported slender-beam range")
        elif not 1e-5<=radius/L<=.1:
            raise ValueError("edge radius outside supported slender-beam range")
        m=override.get(key,e.material)
        if not isinstance(m,Material) or m.is_anisotropic:
            raise ValueError("isotropic circular beam material is required")
        E,nu,G=m.youngs_modulus,m.poissons_ratio,m.shear_modulus
        if not all(_finite_real(x) for x in (E,nu,G)) or not (1e3<=E<=1e13 and -.95<nu<.499):
            raise ValueError("material outside supported isotropic range")
        # Avoid allocating NumPy scalar arrays for every ordinary Python
        # material in a large graph. Retain the exact existing comparison
        # for other real scalar types (including extended precision).
        if type(E) is float and type(nu) is float and type(G) is float:
            expected=E/(2*(1+nu))
            consistent=abs(G-expected)<=1e-10*abs(expected)
        else:
            consistent=np.isclose(G,E/(2*(1+nu)),rtol=1e-10,atol=0)
        if not consistent:
            raise ValueError("inconsistent isotropic shear modulus")
        if key in rectangles:
            A,Iy,Iz,J=_rectangular_properties(rectangles[key])
            props=dict(A=A,Iy=Iy,Iz=Iz,J=J,E=float(E),G=float(G))
        else:
            props=circular_properties(radius,float(E),float(nu))
        if pack_members:prepared.append((i,j,d,props,key),L)
        else:
            prepared.append((i,j,d,props,key))
            resolved[key]=(radius,m)
    if pack_members:inc=prepared.seal()
    return ids, rows, xyz, inc, prepared, resolved, shifts


