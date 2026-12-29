# SPDX-License-Identifier: MIT
"""Bounded quasi-static compressible isochoric Gent/Neo-Hookean Tet4."""
from dataclasses import dataclass
from collections.abc import Mapping
import math
import logging
from inspect import signature
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg
from fibernet.io.tet4_meshio import Tet4Bundle
from . import tet4 as core
from ._tet4_amg import chunked_assembly
from ._tet4_scalar import batched_geometry, checked_geometry_row

__all__=["Tet4HyperelasticResult","solve_hyperelastic_tet4"]
_MAX_CELL_STEPS=1_600_000
_REL=1e-8
_CG_TOL_NAME="rtol" if "rtol" in signature(cg).parameters else "tol"

@dataclass(frozen=True)
class Tet4HyperelasticResult:
    """Detached SI fields and guarded equilibrium/work diagnostics.

    Cell Cauchy stress is tensile positive. Cell energy is integrated in
    reference volume. Numerical convergence is not a stability certificate.
    """
    node_ids: np.ndarray
    cell_ids: np.ndarray
    material_ids: np.ndarray
    displacement_m: np.ndarray
    reaction_N: np.ndarray
    deformation_gradient: np.ndarray
    cauchy_stress_Pa: np.ndarray
    strain_energy_J_by_cell: np.ndarray
    strain_energy_J: float
    prescribed_work_J: float
    applied_force_work_J: float
    thermal_parameter_work_J: float
    max_work_relative_error: float
    free_residual_relative: float
    global_force_balance_N: float
    global_moment_balance_Nm: float
    minimum_jacobian: float
    minimum_locking_margin: float
    newton_iterations: tuple[int,...]
    krylov_iterations: tuple[int,...]
    reference_fallbacks: int

def _freeze(a):
    a=np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)

def _resolve_laws(mesh, locking_parameter_by_material):
    ids=set(mesh.materials)
    if locking_parameter_by_material is None:
        jm_table={k:np.inf for k in ids}
    else:
        if not isinstance(locking_parameter_by_material,Mapping) or len(locking_parameter_by_material)!=len(ids):
            raise ValueError("locking_parameter_by_material needs every stable material ID")
        jm_table={}
        for key,value in locking_parameter_by_material.items():
            key=core._integer(key,"hyperelastic material ID")
            if key not in ids or key in jm_table:
                raise ValueError("unknown or repeated hyperelastic material ID")
            if value is None:
                jm_table[key]=np.inf
            else:
                jm=core._float64(value,"Gent locking parameter")
                if not .005<=jm<=1e5:
                    raise ValueError("Gent locking parameter outside admitted .005..1e5")
                jm_table[key]=jm
    keys,labels=np.unique(mesh.material_ids,return_inverse=True)
    E=np.array([mesh.materials[int(k)]['young_modulus_pa'] for k in keys])
    nu=np.array([mesh.materials[int(k)]['poisson_ratio'] for k in keys])
    if not np.all((1e3<=E)&(E<=1e13)&(-.5<=nu)&(nu<=.45)):
        raise ValueError("hyperelastic isotropic material outside admitted scale")
    return (E/(2*(1+nu)))[labels],(E/(3*(1-2*nu)))[labels],np.array([jm_table[int(k)] for k in keys])[labels]

def _thermal_stretch(mesh, temperature, stress_free, alpha):
    if all(x is None for x in (temperature,stress_free,alpha)):
        return np.zeros(len(mesh.tetrahedra))
    if any(x is None for x in (temperature,stress_free,alpha)):
        raise ValueError("thermal stretch requires node temperature, stress-free temperature and material expansion")
    ref=core._float64(stress_free,"stress-free temperature K")
    if not 1<=ref<=2000:raise ValueError("stress-free temperature K outside admitted range")
    def complete(table,ids,label,lo,hi):
        ids=set(map(int,ids))
        if not isinstance(table,Mapping) or len(table)!=len(ids):
            raise ValueError(label+" needs a complete stable-ID mapping")
        out={}
        for key,val in table.items():
            key=core._integer(key,label);val=core._float64(val,label)
            if key not in ids or key in out or not lo<=val<=hi:raise ValueError("invalid "+label)
            out[key]=val
        return out
    T=complete(temperature,mesh.node_ids,"absolute node temperature K",1.,2000.)
    A=complete(alpha,mesh.materials,"material thermal expansion / K",-.001,.001)
    delta=np.array([T[int(k)]-ref for k in mesh.node_ids])
    beta=np.array([A[int(k)] for k in mesh.material_ids])*delta[mesh.tetrahedra].mean(axis=1)
    if not np.all(np.isfinite(beta)&(abs(beta)<=.2)):
        raise ValueError("hyperelastic thermal stretch outside admitted range")
    return beta

def _log1pmx(x):
    # log(1+x)-x, evaluated without subtracting first-order terms.
    small=np.abs(x)<1e-3
    out=np.log1p(x)-x
    z=x[small]
    out[small]=z*z*(-.5+z*(1/3+z*(-.25+z*(.2+z*(-1/6+z/7)))))
    return out

def _expm1mx(x):
    small=np.abs(x)<1e-3
    out=np.expm1(x)-x
    z=x[small]
    out[small]=z*z*(.5+z*(1/6+z*(1/24+z*(1/120+z*(1/720+z/5040)))))
    return out

def _invariants(F, displacement_gradient=None):
    J=np.linalg.det(F)
    if not np.all(np.isfinite(J)&(J>.2)&(J<5.)):
        raise ValueError("hyperelastic orientation or volume guard")
    logJ=np.log(J)
    a=np.exp(-2.*logJ/3);Ibar=a*np.einsum('eij,eij->e',F,F)
    b=Ibar-3
    H=F-np.eye(3) if displacement_gradient is None else displacement_gradient
    near=np.max(abs(H),axis=(1,2))<.1
    if np.any(near):
        h=H[near];tr=np.trace(h,axis1=1,axis2=2)
        q=.5*(tr*tr-np.einsum('eij,eji->e',h,h))+np.linalg.det(h)
        delta=tr+q
        lj=np.log1p(delta);z=-2*lj/3
        # Algebraic expansion of (1+delta)^(-2/3)*(3+2 trH+||H||^2)-3.
        # Each term starts at second order; no subtraction of nearly equal
        # O(1) invariants or of O(strain) terms near the stress-free state.
        norm2=np.einsum('eij,eij->e',h,h);v=2*tr+norm2
        b[near]=3*_expm1mx(z)-2*(q+_log1pmx(delta))+norm2+np.expm1(z)*v
        logJ[near]=lj;a[near]=np.exp(z);Ibar[near]=3+b[near];J[near]=np.exp(lj)
    return J,logJ,a,Ibar,b

def _constitutive(F,mu,kappa,jm,displacement_gradient=None):
    J,logJ,a,Ibar,b=_invariants(F,displacement_gradient)
    invT=np.linalg.inv(F).transpose(0,2,1)
    # Ibar>=3 analytically for positive J. Permit only roundoff at the
    # stress-free invariant; never clip finite nonphysical distortion.
    if np.any(b < -64*np.finfo(float).eps*np.maximum(Ibar,3.)):
        raise ValueError("unresolved deviatoric invariant")
    b=np.maximum(b,0.)
    h=1-b/jm
    if np.any(h<=1e-6):
        raise ValueError("Gent locking guard")
    W=.5*mu*b
    finite=np.isfinite(jm)
    W[finite]=-.5*mu[finite]*jm[finite]*np.log1p(-b[finite]/jm[finite])
    W+=.5*kappa*logJ**2
    G=a[:,None,None]*F-Ibar[:,None,None]/3*invT
    # Near identity the deviatoric stress is O(gradient). Computing it
    # as the difference of two O(1) tensors loses significant digits.
    # Retain the actual displacement gradient; this is the exact
    # deviator of FF^T-I multiplied by F^{-T}.
    H=F-np.eye(3) if displacement_gradient is None else displacement_gradient
    near=np.max(abs(H),axis=(1,2))<.1
    if np.any(near):
        z=H[near];B=z+z.transpose(0,2,1)+z@z.transpose(0,2,1)
        trace=2*np.trace(z,axis1=1,axis2=2)+np.einsum('eij,eij->e',z,z)
        G[near]=a[near,None,None]*((B-trace[:,None,None]/3*np.eye(3))@invT[near])
    P=(mu/h)[:,None,None]*G+(kappa*logJ)[:,None,None]*invT
    if not np.isfinite(W).all() or np.any(W<0) or not np.isfinite(P).all():
        raise ValueError("unresolved hyperelastic constitutive state")
    return W,P,J,(F,logJ,invT,a,Ibar,h,G)

def _tangent(S,D,mu,kappa,jm):
    F,logJ,invT,a,Ibar,h,G=S
    dlog=np.einsum('eij,eij->e',invT,D)
    da=-2*a*dlog/3
    dI=2*np.einsum('eij,eij->e',G,D)
    dC=-invT@D.transpose(0,2,1)@invT
    dG=da[:,None,None]*F+a[:,None,None]*D-dI[:,None,None]/3*invT-Ibar[:,None,None]/3*dC
    dP=(mu/h)[:,None,None]*dG+(mu*dI/(jm*h*h))[:,None,None]*G
    return dP+kappa[:,None,None]*(dlog[:,None,None]*invT+logJ[:,None,None]*dC)

def _reference_amg(K,p,free):
    try:
        import pyamg
    except ImportError as exc:
        raise ImportError("Tet4 hyperelasticity requires the optional solid-iterative extra") from exc
    Kff=K[free,:][:,free].tocsr();diag=Kff.diagonal()
    if np.any(diag<=0) or not np.isfinite(diag).all() or np.max(np.diff(Kff.indptr),initial=0)>384:
        raise ValueError("invalid hyperelastic reference stiffness")
    scale=1/np.sqrt(diag);S=sparse.diags(scale)
    A=(S@Kff@S).tocsr()
    coords=p-p[0];coords/=np.max(abs(coords));coords-=coords.mean(0)
    modes=np.zeros((len(p),3,6));modes[:,:,:3]=np.eye(3)
    for i in range(3):modes[:,:,3+i]=np.cross(np.eye(3)[i],coords)
    ml=pyamg.smoothed_aggregation_solver(A,B=modes.reshape(-1,6)[free]/scale[:,None],
                                        symmetry="symmetric",max_coarse=96,max_levels=6)
    entries=sum(v.nnz for lev in ml.levels for v in (getattr(lev,k,None) for k in ("A","P","R")) if v is not None)
    # Separate, measured private large-solid research envelope: 104,233
    # nodes and 354,981 Tet4 needed 29.05M hierarchy entries, complexity 1.66.
    # Keep the prior <=70k-node guard unchanged.
    limit=30_000_000 if 70_000<len(p)<=110_000 else 28_000_000
    logging.getLogger(__name__).info("reference AMG entries=%d, complexity=%.6g, limit=%d",entries,ml.operator_complexity(),limit)
    if not 1<=ml.operator_complexity()<=4 or entries>limit:
        raise ValueError(f"hyperelastic reference AMG resource guard: entries={entries}, complexity={ml.operator_complexity():.6g}")
    M=ml.aspreconditioner()
    def solve(rhs):
        z,info=cg(A,scale*rhs,M=M,atol=0,maxiter=350,**{_CG_TOL_NAME:1e-9})
        if info or not np.isfinite(z).all():raise ValueError("reference direction unresolved")
        return scale*z
    return scale,M,solve

def solve_hyperelastic_tet4(bundle,*,forces_by_id, fixed_dofs_by_id,
                           prescribed_displacements_m_by_id=None,
                           locking_parameter_by_material=None,load_steps=8,
                           temperature_K_by_id=None,stress_free_temperature_K=None,
                           alpha_per_K_by_material=None):
    """Solve finite deformation of a face-connected isotropic Tet4 solid.

    Nodal forces (N) are conservative dead loads and displacements (m) ramp
    proportionally. E and ν come from the mesh material records. Omit the Gent
    map for compressible isochoric Neo-Hookean behavior, or map every material
    to a positive dimensionless Gent parameter (None selects Neo-Hookean).
    The volumetric energy is κ log(J)^2/2. The solver uses an exact material
    and geometric tangent action, reference AMG and a potential descent test.
    Optional node temperatures, stress-free temperature and material expansion
    specify isotropic elastic stretch F_e=F/s, s=1+alpha*mean(T-T0), ramped
    proportionally. Stored energy uses original reference volume. The separate
    thermal parameter work is energy variation with this prescribed parameter,
    not heat; this is a cell-average thermal eigenstretch approximation.
    It does not model contact, fracture, plasticity or nearly incompressible
    locking-free mixed discretizations. The small-strain Tet4 API is unchanged.
    """
    if not isinstance(bundle,Tet4Bundle):
        raise TypeError("expected a Tet4Bundle")
    if type(load_steps) is not int or not 2<=load_steps<=64:
        raise ValueError("hyperelastic load_steps must be 2..64")
    if core._row_count(bundle.tetrahedra,"tetrahedra")*load_steps>_MAX_CELL_STEPS:
        raise ValueError("hyperelastic cell-step budget")
    mesh,parent=core._owned_amg_mesh(bundle)
    ext,fixed,imposed=core._loads_and_constraints(mesh,forces_by_id,fixed_dofs_by_id,prescribed_displacements_m_by_id)
    if core._check_rigid_modes(mesh,fixed,parent=parent)!=1:
        raise ValueError("hyperelastic Tet4 requires one face-connected solid")
    p=mesh.points*core._LENGTH_TO_M[mesh.length_unit];c=mesh.tetrahedra
    if np.max(abs(p))>1. or np.max(abs(ext))>1e8:
        raise ValueError("hyperelastic coordinate or force scale")
    prescribed=np.zeros(p.shape) if imposed is None else imposed.reshape(p.shape)
    if np.max(abs(prescribed))>.1:
        raise ValueError("hyperelastic displacement scale")
    mu,kappa,jm=_resolve_laws(mesh,locking_parameter_by_material)
    beta=_thermal_stretch(mesh,temperature_K_by_id,stress_free_temperature_K,alpha_per_K_by_material)
    thermal=bool(np.any(beta))
    grad,vol=batched_geometry(p,c,batch_size=8192,
                  checked_row=lambda x,t,i:checked_geometry_row(x,t,i,purpose="hyperelastic"))
    thforce=np.zeros_like(p)
    if thermal:
        np.add.at(thforce,c,(3*kappa*beta*vol)[:,None,None]*grad)
    thermal_force_norm=float(np.linalg.norm(thforce))
    thermal_energy_scale=float(math.fsum(4.5*kappa*beta*beta*vol))
    free=np.flatnonzero(~fixed.ravel())
    K=chunked_assembly(mesh) if len(free) else None
    scale,M,solve=_reference_amg(K,p,free) if len(free) else (None,None,None)
    def evaluate(u,t):
        H=np.einsum('eai,eaj->eij',u[c[:,1:]]-u[c[:,:1]],grad[:,1:])
        F=np.eye(3)[None]+H
        stretch=1+t*beta
        Fe=F/stretch[:,None,None] if thermal else F
        # Do not reconstruct small H from rounded I+H, which introduces
        # energy noise near the line-search equilibrium. Thermal strain
        # also has an exact cancellation-free elastic-gradient form.
        He=(H-(t*beta)[:,None,None]*np.eye(3))/stretch[:,None,None] if thermal else H
        w,Pe,Je,state=_constitutive(Fe,mu,kappa,jm,He)
        if thermal:
            P=Pe/stretch[:,None,None];J=Je*stretch**3
            if not np.all((J>.2)&(J<5.)):raise ValueError("hyperelastic physical orientation or volume guard")
            rate=-float(math.fsum(vol*np.einsum("eij,eij->e",Pe,Fe)*beta/stretch))
        else:
            P,J,rate=Pe,Je,0.
        nodal=np.zeros_like(u)
        np.add.at(nodal,c,vol[:,None,None]*np.einsum('eij,eaj->eai',P,grad))
        return float(math.fsum(w*vol)),nodal,w,P,J,state,F,stretch,rate
    def direction(state,g,rel,stretch):
        def apply(x):
            q=np.zeros(p.size);q[free]=scale*x
            q=q.reshape(p.shape)
            D=np.einsum('eai,eaj->eij',q[c[:,1:]]-q[c[:,:1]],grad[:,1:])
            dP=_tangent(state,D/stretch[:,None,None] if thermal else D,mu,kappa,jm)
            if thermal:dP/=stretch[:,None,None]
            df=np.zeros(p.shape)
            np.add.at(df,c,vol[:,None,None]*np.einsum('eij,eaj->eai',dP,grad))
            return scale*df.ravel()[free]
        H=LinearOperator((len(free),len(free)),matvec=apply,dtype=float)
        rhs=-scale*g;eta=min(.04,max(1e-6,.1*np.sqrt(rel)));count=[0]
        z,info=cg(H,rhs,M=M,atol=0,maxiter=160,callback=lambda _:count.__setitem__(0,count[0]+1),**{_CG_TOL_NAME:eta})
        r=float(np.linalg.norm(H@z-rhs)/max(np.linalg.norm(rhs),1e-30));d=scale*z
        if info or not np.isfinite(d).all() or float(d@g)>=0 or r>1.5*eta:
            return solve(-g),count[0],1
        return d,count[0],0
    u=np.zeros(p.shape);prev_u=u.copy();prev_r=u.copy();prev_t=0.
    work_p=work_f=work_t=max_work=prev_rate=0.;newtons=[];linear=[];fallbacks=0
    for step in range(1,load_steps+1):
        t=step/load_steps
        if step==1:
            u[fixed]=t*prescribed[fixed]
            if len(free):u.ravel()[free]=solve(t*ext.ravel()[free]-(K@u.ravel())[free])
        else:
            u*=t/prev_t;u[fixed]=t*prescribed[fixed]
        trial_count=0
        for iteration in range(25):
            en,f,w,P,J,state,F,stretch,rate=evaluate(u,t)
            residual=f-t*ext;gf=residual.ravel()[free]
            den=max(np.linalg.norm(residual[fixed]),np.linalg.norm(t*ext),t*thermal_force_norm,1e-30)
            rel=float(np.linalg.norm(gf)/den)
            if rel<_REL:break
            d,count,fall=direction(state,gf,rel,stretch);trial_count+=count;fallbacks+=fall
            slope=float(gf@d)
            if not np.isfinite(slope) or slope>=0:raise ValueError("hyperelastic descent direction unresolved")
            pot=en-t*float(np.sum(ext*u))
            for j in range(16):
                alpha=2.**(-j);attempt=u.copy();attempt.ravel()[free]+=alpha*d
                try:en2,*_=evaluate(attempt,t)
                except ValueError:continue
                pot2=en2-t*float(np.sum(ext*attempt))
                if pot2<=pot+1e-4*alpha*slope+8e-15*max(en,abs(pot),1e-30):
                    u=attempt;break
            else:raise ValueError("hyperelastic energy descent unresolved")
        else:raise ValueError("hyperelastic equilibrium iteration limit")
        reaction=np.where(fixed,residual,0.)
        total=t*ext+reaction
        force=float(np.linalg.norm(total.sum(0)))
        moment=float(np.linalg.norm(np.cross((p+u)-(p+u)[0],total).sum(0)))
        fscale=max(float(np.linalg.norm(total,axis=1).sum()),t*thermal_force_norm,1e-30)
        mscale=fscale*max(float(np.ptp(p+u,axis=0).max()),1e-30)
        if force>1e-7*fscale or moment>1e-7*mscale:raise ValueError("hyperelastic physical wrench balance unresolved")
        work_p+=.5*float(np.sum((prev_r+reaction)*(u-prev_u)))
        work_f+=.5*(prev_t+t)*float(np.sum(ext*(u-prev_u)))
        work_t+=.5*(prev_rate+rate)*(t-prev_t);prev_rate=rate
        total_work=math.fsum((work_p,work_f,work_t))
        scale_work=max(abs(total_work),en,1e-8*thermal_energy_scale*t*t,1e-30)
        max_work=max(max_work,abs(total_work-en)/scale_work)
        prev_u=u.copy();prev_r=reaction.copy();prev_t=t
        newtons.append(iteration);linear.append(trial_count)
        logging.getLogger(__name__).info("accepted hyperelastic load %d/%d; residual %.3g; work error %.3g",step,load_steps,rel,max_work)
    if max_work>.005:
        raise ValueError("hyperelastic work unresolved at requested load steps")
    cauchy=(P@F.transpose(0,2,1))/J[:,None,None]
    if not np.isfinite(cauchy).all() or np.linalg.norm(cauchy-cauchy.transpose(0,2,1))>1e-9*max(np.linalg.norm(cauchy),1e-30):
        raise ValueError("hyperelastic Cauchy stress symmetry unresolved")
    return Tet4HyperelasticResult(*map(_freeze,(mesh.node_ids,mesh.cell_ids,mesh.material_ids,u,reaction,F,cauchy,w*vol)),
        en,work_p,work_f,work_t,max_work,rel,force,moment,float(J.min()),float(state[5].min()),tuple(newtons),tuple(linear),fallbacks)
