# SPDX-License-Identifier: MIT
"""Optional AMG-preconditioned MINRES for the existing periodic P2/P1 owner."""
from inspect import signature
import numpy as np
from scipy.sparse.linalg import LinearOperator,minres

def require_amg():
    """Resolve the optional provider before allocating a large pore system."""
    try:
        import pyamg
    except ImportError as exc:
        raise ImportError("periodic Stokes solver='amg-minres' needs FiberNet[solid-iterative]") from exc
    return pyamg


def solve_amg_minres(system,rhs,velocity_dofs):
    """Use one symmetric scalar V-cycle and a positive pressure diagonal.

    The caller independently checks flux, continuity and pressure work
    on the full periodic reduced operator. No direct factor fallback.
    """
    pyamg=require_amg()
    n=system.shape[0];nv=velocity_dofs
    if nv%3 or not 3<=nv<n or rhs.shape!=(n,):
        raise ValueError("periodic Stokes block layout is not supported")
    diagonal=system.diagonal();vd=diagonal[:nv]
    if np.any(~np.isfinite(vd)) or np.any(vd<=0) or np.any(diagonal[nv:]):
        raise ValueError("periodic Stokes block diagonal is not supported")
    velocity=system[:nv,:nv].tocsr();velocity.eliminate_zeros()
    scalar=velocity[::3,::3].tocsr()
    if (velocity.nnz!=3*scalar.nnz or (velocity[1::3,1::3]-scalar).nnz
            or (velocity[2::3,2::3]-scalar).nnz):
        raise ValueError("periodic Stokes velocity components are not identical")
    coupling=system[nv:,:nv].tocsr()
    pressure_diag=coupling.power(2)@(1./vd)
    if np.any(~np.isfinite(pressure_diag)) or np.any(pressure_diag<=0):
        raise ValueError("periodic Stokes pressure diagonal is not supported")
    mg=pyamg.smoothed_aggregation_solver(scalar,symmetry="symmetric",max_coarse=40,
        presmoother=("gauss_seidel",{"sweep":"symmetric"}),
        postsmoother=("gauss_seidel",{"sweep":"symmetric"}))
    entries=sum(stage.A.nnz+getattr(getattr(stage,"P",None),"nnz",0)+
                getattr(getattr(stage,"R",None),"nnz",0) for stage in mg.levels)
    if not (mg.symmetric_smoothing and 1<=mg.operator_complexity()<=5 and entries<=22_000_000):
        raise ValueError("periodic Stokes AMG hierarchy outside resource envelope")
    sm=mg.aspreconditioner(cycle="V")
    def apply(x):
        y=np.empty_like(x)
        for i in range(3):y[i:nv:3]=sm@x[i:nv:3]
        y[nv:]=x[nv:]/pressure_diag
        return y
    pre=LinearOperator(system.shape,matvec=apply,dtype=np.float64)
    system=system.tocsr()
    tol="rtol" if "rtol" in signature(minres).parameters else "tol"
    kw=dict(M=pre,maxiter=1200,check=True,**{tol:2e-13})
    scale=float(np.linalg.norm(rhs,np.inf))
    if not np.isfinite(scale) or scale<=0:
        raise ValueError("periodic Stokes nonpositive driving norm")
    x,info=minres(system,rhs,**kw)
    if info or not np.isfinite(x).all():
        raise ValueError("periodic Stokes AMG-MINRES did not resolve")
    defect=system@x-rhs;err=float(np.linalg.norm(defect,np.inf)/scale)
    for _ in range(2):
        if np.isfinite(err) and err<=1e-9:break
        if not np.isfinite(err):
            raise ValueError("periodic Stokes nonfinite algebraic residual")
        correction,info=minres(system,-defect,**kw)
        trial=x+correction;fresh=system@trial-rhs;new=float(np.linalg.norm(fresh,np.inf)/scale)
        if info or not np.isfinite(trial).all() or not np.isfinite(new) or new>=err:
            raise ValueError("periodic Stokes AMG-MINRES refinement did not resolve")
        x,defect,err=trial,fresh,new
    if err>1e-9:
        raise ValueError("periodic Stokes AMG-MINRES algebraic tolerance exceeded")
    return x
