# SPDX-License-Identifier: MIT
"""Private linear SPD downdate kernel for already validated structural owners.

Only the numerical kernel: caller supplies the supported, free-DOF structural
matrix A, physical (consistently scaled) dead-load columns F, and one factor
U_e per removable element contribution, A_e=U_e U_e^T. Never treats unresolved
mechanisms as finite compliance; no graph or material solver implementation.
"""
from __future__ import annotations

from typing import Optional

from dataclasses import dataclass
from numbers import Integral, Real
import heapq
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import eigsh, splu


@dataclass(frozen=True)
class PairCriticality:
    baseline_work_gram: np.ndarray
    worst_resolved_pair: Optional[tuple]
    worst_resolved_work_gram: Optional[np.ndarray]
    worst_resolved_relative_trace_increase: Optional[float]
    scanned_pairs: int
    explicit_pair_solves: int
    unresolved_pairs: int
    first_unresolved_pair: Optional[tuple]
    smallest_evaluated_pair_margin: Optional[float]
    selected_inverse_relative_residual: float
    peak_cross_elements: int
    top_pairs: tuple
    audit_pairs: tuple


def _readonly(a):
    return np.frombuffer(np.asarray(a, dtype=float).tobytes(), dtype=float).reshape(np.shape(a))


def screen_pair_compliance(A, F, columns, element_ids, *, tile_elements=16, margin_floor=1e-8, audit_seed=42):
    """Bounded internal prototype for pair removal under fixed linear dead loads.

    The numerical screening guarantee is conditional on original SPD A and
    a correct element factorization; no rounded interval certificate. If either
    an individual removal or a two-element removal is unresolved, return that
    fact or reject rather than assigning a large arbitrary finite compliance.
    """
    if not sparse.issparse(A) or not sparse.issparse(columns):
        raise TypeError("use the owner's sparse matrix and sparse element factors")
    if np.iscomplexobj(A.data) or np.iscomplexobj(columns.data):
        raise ValueError("real elastic stiffness required")
    A=A.astype(float).tocsc(); B=columns.astype(float).tocsc()
    n=A.shape[0]
    if A.shape!=(n,n) or not 1<=n<=10000 or B.shape[0]!=n or B.shape[1]%6:
        raise ValueError("bounded square owner matrix and six-column element groups required")
    m=B.shape[1]//6
    if (not 2<=m<=3000 or not isinstance(tile_elements, Integral) or isinstance(tile_elements, (bool,np.bool_))
            or not 1<=tile_elements<=32 or not isinstance(margin_floor,Real) or isinstance(margin_floor,(bool,np.bool_))
            or not np.isfinite(margin_floor) or not 0<margin_floor<1):
        raise ValueError("invalid bounded screening parameters")
    ids=tuple(element_ids)
    if len(ids)!=m or any(isinstance(v,(bool,np.bool_))or not isinstance(v,(int,np.integer))for v in ids) or len(set(ids))!=m:
        raise ValueError("unique exact stable integer IDs required")
    if np.ma.isMaskedArray(F)or np.iscomplexobj(F):raise ValueError("real unmasked load columns required")
    try:
        F=np.asarray(F,dtype=float)
    except (ValueError,TypeError,OverflowError) as exc:
        raise ValueError("invalid real load columns") from exc
    if F.ndim!=2 or F.shape[0]!=n or not 1<=F.shape[1]<=8 or not np.isfinite(F).all() or np.any(np.linalg.norm(F,axis=0)==0):
        raise ValueError("one to eight finite nonzero load columns")
    if not np.isfinite(A.data).all()or not np.isfinite(B.data).all()or np.any(A.diagonal()<=0):
        raise ValueError("nonfinite or invalid positive stiffness")
    diff=A-A.T
    if diff.nnz and np.max(abs(diff.data))>1e-12*np.max(abs(A.data)):
        raise ValueError("owner stiffness is not numerically symmetric")
    A=((A+A.T)*.5).tocsc()
    # Work in physically equivalent diagonal coordinates; this does not
    # change the compliance Gram or the downdate's definiteness.
    q=1/np.sqrt(A.diagonal()); oldF=F.copy()
    A=(sparse.diags(q)@A@sparse.diags(q)).tocsc();B=(sparse.diags(q)@B).tocsc();F=q[:,None]*F
    if not np.isfinite(q).all()or not np.isfinite(A.data).all()or not np.isfinite(B.data).all()or not np.isfinite(F).all()or np.any((oldF!=0)&(F==0)):
        raise ValueError("unrepresentable scaled owner data")
    if n<=360:amin=float(np.linalg.eigvalsh(A.toarray())[0])
    else:amin=float(eigsh(A,k=1,which="SA",tol=1e-6,maxiter=4000,return_eigenvectors=False)[0])
    if not np.isfinite(amin)or amin<=1e-12:raise ValueError("baseline stiffness not resolved as positive definite")
    fac=splu(A);U=fac.solve(F)
    f_norm=np.linalg.norm(F,axis=0)
    r0=float(np.max(np.linalg.norm(A@U-F,axis=0)/f_norm))
    base=F.T@U;base=(base+base.T)*.5;normalizer=float(np.trace(base))
    if not np.isfinite(base).all()or not np.isfinite(r0)or r0>1e-8 or normalizer<=0:
        raise RuntimeError("baseline compliance not resolved")
    max_res=r0;peak=0
    H=B.T@U
    diagG=np.empty((m,6,6))
    def solve_columns(start,stop):
        nonlocal max_res
        rhs=B[:,6*start:6*stop].toarray()
        X=fac.solve(rhs);den=np.linalg.norm(rhs,axis=0)
        if np.any(den==0):raise ValueError("all retained element factors must have positive column norm")
        r=float(np.max(np.linalg.norm(A@X-rhs,axis=0)/den))
        if not np.isfinite(r)or r>1e-8:raise RuntimeError("selected inverse not resolved")
        max_res=max(max_res,r)
        return X
    for j in range(0,m,tile_elements):
        stop=min(m,j+tile_elements);X=solve_columns(j,stop)
        for k in range(j,stop):
            diagG[k]=B[:,6*k:6*k+6].T@X[:,6*(k-j):6*(k-j+1)]
    diagG=(diagG+diagG.transpose(0,2,1))*.5
    invL=np.empty((m,6,6));single=np.empty(m);margins=np.empty(m)
    I=np.eye(6)
    for k in range(m):
        Z=I-diagG[k];margin=float(np.linalg.eigvalsh(Z)[0]);margins[k]=margin
        if not np.isfinite(margin)or margin<=margin_floor:
            raise ValueError(f"single removal of stable ID {ids[k]} is unresolved; pair screen is not applicable")
        chol=np.linalg.cholesky(Z);invL[k]=np.linalg.solve(chol,I)
        h=H[6*k:6*k+6];single[k]=np.trace(h.T@cho_solve(cho_factor(Z),h))/normalizer
        if not np.isfinite(single[k])or single[k]<0:raise RuntimeError("invalid single work increase")
    order=np.argsort(single)[::-1];seed=tuple(sorted(map(int,order[:2])))
    best=-np.inf;winner=None;best_gram=None;count=unresolved=scanned=0;min_margin=np.inf;first_unresolved=None
    heap=[];reservoir=[];resolved_count=0;rng=np.random.default_rng(audit_seed)
    def evaluate(a,b,cross):
        nonlocal best,winner,best_gram,count,unresolved,min_margin,resolved_count,first_unresolved
        count+=1
        Z=np.block([[I-diagG[a],-cross],[-cross.T,I-diagG[b]]]);margin=float(np.linalg.eigvalsh(Z)[0]);min_margin=min(min_margin,margin)
        if not np.isfinite(margin)or margin<=margin_floor:
            unresolved+=1
            if first_unresolved is None:first_unresolved=tuple(sorted((ids[a],ids[b])))
            return
        h=np.vstack((H[6*a:6*a+6],H[6*b:6*b+6]))
        y=cho_solve(cho_factor(Z),h)
        residual=np.linalg.norm(Z@y-h,axis=0)/np.maximum(np.linalg.norm(h,axis=0),np.finfo(float).tiny)
        if not np.isfinite(residual).all()or np.any(residual>1e-8):
            unresolved+=1
            if first_unresolved is None:first_unresolved=tuple(sorted((ids[a],ids[b])))
            return
        extra=h.T@y;extra=(extra+extra.T)*.5
        gain=float(np.trace(extra)/normalizer)
        if not np.isfinite(gain)or gain<0:raise RuntimeError("invalid pair work increase")
        pair=tuple(sorted((ids[a],ids[b])))
        if gain>best or (gain==best and (winner is None or pair<winner)):best=gain;winner=pair;best_gram=base+extra
        entry=(gain,int(pair[0]),int(pair[1]));resolved_count+=1
        if len(heap)<6:heapq.heappush(heap,entry)
        elif entry>heap[0]:heapq.heapreplace(heap,entry)
        if len(reservoir)<12:reservoir.append(entry)
        else:
            r=int(rng.integers(resolved_count))
            if r<12:reservoir[r]=entry
    a,b=seed
    evaluate(a,b,B[:,6*a:6*a+6].T@solve_columns(b,b+1))
    for j in range(0,m,tile_elements):
        stop=min(m,j+tile_elements);X=solve_columns(j,stop);G=B.T@X;peak=max(peak,G.size)
        for b in range(j,stop):
            if not b:continue
            cross=G[:6*b,6*(b-j):6*(b-j+1)].reshape(b,6,6)
            rho=np.linalg.norm(invL[:b]@cross@invL[b].T,axis=(1,2))
            upper=np.full(b,np.inf);acceptable=np.isfinite(rho)&(rho<1-1e-9)&((1-rho)*np.minimum(margins[:b],margins[b])>margin_floor*(1+1e-6))
            upper[acceptable]=(single[:b][acceptable]+single[b])/(1-rho[acceptable])*(1+1e-9)+1e-12
            scanned+=b
            eligible=np.flatnonzero(upper>=best)
            eligible=eligible[np.argsort(upper[eligible])[::-1]]
            for a in eligible:
                if upper[a]<best:break
                if (int(a),b)==seed:continue
                evaluate(int(a),b,cross[a])
    if scanned!=m*(m-1)//2:raise RuntimeError("incomplete pair scan")
    return PairCriticality(_readonly(base),winner,None if best_gram is None else _readonly(best_gram),None if winner is None else best,scanned,count,unresolved,first_unresolved,None if not np.isfinite(min_margin)else min_margin,max_res,peak,tuple(sorted(heap,reverse=True)),tuple(reservoir))
