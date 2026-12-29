# SPDX-License-Identifier: MIT
"""Bounded complex periodic frame linear solves with true residual checks."""
from inspect import signature
import numpy as np
from scipy.sparse.linalg import gmres, LinearOperator, onenormest
from ._periodic_frame_amg import require_amg, _MAX_COMPLEXITY

_MAX_HARMONIC_NODES=8000
_MAX_HARMONIC_EDGES=48000
_MAX_HARMONIC_HIERARCHY=12_000_000
_MAX_HARMONIC_CONTRAST=1000.

def solve_harmonic_iterative(A,K,rhs,keep,norm):
    """Complex symmetric, non-Hermitian normal system; use GMRES, not CG."""
    pyamg=require_amg()
    K0=(A.T@A).tocsr()
    modes=np.eye(6)[keep%6]*norm[:,None]
    ml=pyamg.smoothed_aggregation_solver(K0,B=modes,symmetry="symmetric",max_coarse=120)
    entries=sum(getattr(lev,name).nnz for lev in ml.levels for name in ("A","P","R") if hasattr(lev,name))
    if not 1<=ml.operator_complexity()<=_MAX_COMPLEXITY or entries>_MAX_HARMONIC_HIERARCHY:
        raise ValueError("harmonic AMG hierarchy exceeds resource limit")
    P0=ml.aspreconditioner(cycle="V")
    P=LinearOperator(K.shape,matvec=lambda v:(P0@v.real)+1j*(P0@v.imag),dtype=complex)
    if not np.isfinite(P@np.ones(K.shape[0],dtype=complex)).all():
        raise ValueError("unresolved harmonic preconditioner")
    KH=K.conj().T.tocsc()
    keyword="rtol" if "rtol" in signature(gmres).parameters else "tol"
    def solve(operator,b):
        b=np.asarray(b).reshape(-1);scale=float(np.max(abs(b),initial=0.))
        if not np.isfinite(scale):raise ValueError("nonfinite harmonic linear load")
        if scale==0:return np.zeros_like(b,dtype=complex)
        normalized=b/scale
        if np.any((b!=0)&(normalized==0)):raise ValueError("harmonic scaling loses a load")
        x,info=gmres(operator,normalized,M=P,restart=60,maxiter=30,atol=0.,**{keyword:1e-11})
        if info or not np.isfinite(x).all() or np.linalg.norm(operator@x-normalized)>1e-8*np.linalg.norm(normalized):
            raise ValueError("unresolved harmonic iterative true residual")
        result=x*scale
        if not np.isfinite(result).all() or np.any((x!=0)&(result==0)):
            raise ValueError("unresolved harmonic linear output")
        return result
    # Same 1-norm estimate as direct owner, including checked adjoint solves.
    # It is an estimate, not an independently certified upper bound.
    inverse=LinearOperator(K.shape,matvec=lambda b:solve(K,b),
        rmatvec=lambda b:solve(KH,b),dtype=complex)
    cond=float(onenormest(inverse))*float(abs(K).sum(axis=0).max())
    if not np.isfinite(cond) or cond>1e10:
        raise ValueError("ill-conditioned complex periodic normal equations")
    del KH
    W=np.column_stack([solve(K,b) for b in rhs.T])
    return W,cond
