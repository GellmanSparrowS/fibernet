# SPDX-License-Identifier: MIT
"""Bounded conditional SPD certificate for a compatible stored section tangent.

Eliminate independent rod-interior coordinates, then verify the stored
shifted Cholesky factor by an explicit residual envelope on the original
junction Schur complement. Conditional on binary64 nearest/faithful
matrix products and sums with bounded underflow (shift identity from
Rump, Verified Error Bounds for Sparse Systems Part I, Theorem 6.1).
Does not certify continuous-model or differentiation/assembly errors.
"""
import numpy as np
from scipy import sparse
from scipy.linalg import cholesky
from ._ge_tangent_interval import check_binary64

_U=2.**-53
_TINY=np.finfo(float).tiny
_MAX_JUNCTION_COORDINATES=4000


def _up(x):
    return np.nextafter(x,np.inf)


def _down(x):
    return np.nextafter(x,-np.inf)


def _gamma(count):
    z=_up(2*_U*count)
    if not np.isfinite(z) or z>=1:
        raise ValueError("conditional tangent rounding budget")
    return _up(z/_down(1-z))


def _sum_upper(a,axis=None,count=None):
    a=np.asarray(a)
    if np.any(a<0) or not np.isfinite(a).all():
        raise ValueError("invalid tangent bound input")
    count=a.size if count is None else count
    return _up(_up(np.sum(a,axis=axis)+_up(4*(count+2)*_TINY))/_down(1-_gamma(count+2)))


def _product_upper(a,b):
    if np.any(a<0) or np.any(b<0):
        raise ValueError("invalid tangent product bound")
    k=a.shape[-1]
    if (not np.isfinite(a).all() or not np.isfinite(b).all()
            or np.any((a!=0)&(a<_TINY)) or np.any((b!=0)&(b<_TINY))):
        raise ValueError("nonfinite or subnormal tangent product input")
    return _up(_up((a@b)+_up(4*(k+2)*_TINY))/_down(1-_gamma(k+2)))


def _shifted_bound(a,shift):
    n=a.shape[-1]
    if not np.isfinite(a).all() or not np.array_equal(a,a.swapaxes(-1,-2)):
        raise ValueError("invalid symmetric stored tangent")
    nz=abs(a[a!=0])
    # Restrict the standard Cholesky conditional theorem to safely scaled
    # inputs and factors. An unsupported arithmetic range is unresolved.
    if nz.size and (nz.min()<1e-140 or nz.max()>1e140):
        raise ValueError("unsupported Cholesky arithmetic range")
    shift=_down(shift)
    if not np.isfinite(shift).all() or np.any(shift<=0):
        raise ValueError("invalid tangent trial shift")
    b=a.copy();idx=np.arange(n)
    b[...,idx,idx]=_down(b[...,idx,idx]-(shift[...,None] if b.ndim==3 else shift))
    diag=b[...,idx,idx]
    if not np.isfinite(b).all() or np.any(diag<=0):
        raise ValueError("nonpositive shifted tangent diagonal")
    nz=abs(b[b!=0])
    if nz.size and (nz.min()<1e-140 or nz.max()>1e140):
        raise ValueError("unsupported shifted Cholesky arithmetic range")
    if b.ndim==3:
        factor=np.linalg.cholesky(b)
    else:
        factor=cholesky(b,lower=False,check_finite=True)
    if not np.isfinite(factor).all() or np.any(np.diagonal(factor,axis1=-2,axis2=-1)<=0):
        raise ValueError("unresolved shifted tangent factor")
    nz=abs(factor[factor!=0])
    if nz.size and (nz.min()<1e-140 or nz.max()>1e140):
        raise ValueError("unsupported Cholesky factor range")
    # Verify the *stored factor* explicitly rather than relying on a
    # hidden Cholesky implementation's internal backward-error model.
    # For either orientation, || |F|^T |F| || is bounded by the
    # product of F's maximum absolute row/column sums.
    gram=factor@factor.swapaxes(-1,-2) if b.ndim==3 else factor.T@factor
    if not np.isfinite(gram).all():
        raise ValueError("nonfinite stored factor product")
    row=np.max(_sum_upper(abs(factor),axis=-1,count=n),axis=-1)
    col=np.max(_sum_upper(abs(factor),axis=-2,count=n),axis=-1)
    gram_error=_up(_up(_gamma(2*n+4)*_up(row*col))+_up(4*n*(n+2)*_TINY))
    diff=gram-b
    diff_upper=_up(_up(abs(diff)+_up(_gamma(4)*_up(abs(gram)+abs(b))))+8*_TINY)
    rr=np.max(_sum_upper(diff_upper,axis=-1,count=n),axis=-1)
    cc=np.max(_sum_upper(diff_upper,axis=-2,count=n),axis=-1)
    residual=_up(_up(np.sqrt(rr))*_up(np.sqrt(cc)))
    cap=_up(residual+gram_error)
    lower=_down(shift-cap)
    if not np.isfinite(cap).all() or not np.isfinite(lower).all():
        raise ValueError("unresolved shifted tangent bound")
    return lower


def _trial_shift(a,extra=0.):
    n=a.shape[-1];diag=np.diagonal(a,axis1=-2,axis2=-1)
    z=_up(2*_U*(n+2))
    estimate=_up(z*_sum_upper(_up(diag/_down(1-z)),axis=-1,count=n))
    return _up(np.maximum(32*estimate,8*extra)+1.e-8*np.max(diag,axis=-1))


def _scatter_upper(values,indices,size):
    if np.any(values<0) or not np.isfinite(values).all():
        raise ValueError("invalid tangent scatter bound")
    out=np.zeros(size)
    np.add.at(out,indices,values)
    return _up(_up(out+_up(4*(len(values)+2)*_TINY))/_down(1-_gamma(len(values)+2)))


def _spectral_upper(rowmax,colmax):
    return float(_up(_up(np.sqrt(rowmax))*_up(np.sqrt(colmax))))


def _certify_condensed(owner,H):
    """Return a positive conditional Schur/D bound, or None if not admitted."""
    n0=6*len(owner.ids)-3
    sub=owner.sub
    if not isinstance(sub,(int,np.integer)) or not 2<=sub<=8 or n0>_MAX_JUNCTION_COORDINATES:
        return None
    try:
        check_binary64()
        if H.format!="csr" or H.dtype!=np.dtype("float64") or not H.has_canonical_format:
            return None
        if not np.isfinite(H.data).all() or (H-H.T).nnz:
            return None
        diag=H.diagonal()
        if np.any(diag<=0):
            return None
        ex=-np.floor_divide(np.frexp(diag)[1],2).astype(np.int64)
        r=np.repeat(np.arange(H.shape[0]),np.diff(H.indptr));powers=ex[r]+ex[H.indices]
        values=np.ldexp(H.data,powers)
        if (not np.isfinite(values).all() or not np.array_equal(np.ldexp(values,-powers),H.data)
                or np.any((values!=0)&(abs(values)<np.finfo(float).tiny))):
            return None
        A=sparse.csr_matrix((values,H.indices.copy(),H.indptr.copy()),shape=H.shape)
        nb=6*(sub-1);memb=len(owner.edge_ids)
        if A.shape!=(n0+memb*nb,)*2:
            return None
        Dinfo=A[n0:,n0:].tocoo()
        if not np.all(Dinfo.row//nb==Dinfo.col//nb):
            return None
        Binfo=A[n0:,:n0].tocoo()
        ends=(6*owner.e[:,:,None]+np.arange(6)).reshape(-1,12)-3
        if (np.any(ends>=n0) or np.any(ends<-3)
                or np.any(owner.e[:,0]==owner.e[:,1])):
            return None
        if not np.all(np.any(ends[Binfo.row//nb]==Binfo.col[:,None],axis=1)):
            return None
        inside=n0+np.arange(memb*nb).reshape(memb,nb)

        def gather(rows,cols):
            r=np.broadcast_to(rows[:,:,None],(len(rows),rows.shape[1],cols.shape[1]))
            c=np.broadcast_to(cols[:,None,:],r.shape)
            return np.asarray(A[r.ravel(),c.ravel()]).ravel().reshape(r.shape)

        blocks=gather(inside,inside)
        if not np.array_equal(blocks,blocks.transpose(0,2,1)):
            return None
        coupling=gather(inside,np.maximum(ends,0));coupling*=ends[:,None,:]>=0
        delta=float(np.min(_shifted_bound(blocks,_trial_shift(blocks))))
        if not np.isfinite(delta) or delta<=0:
            return None
        X=np.linalg.solve(blocks,coupling)
        if not np.isfinite(X).all() or np.any((X!=0)&(abs(X)<_TINY)):
            return None
        DX=blocks@X;R=coupling-DX
        g=_gamma(2*nb+4)
        Rerr=_up(_up(g*_up(abs(coupling)+_product_upper(abs(blocks),abs(X))))+_up(4*(2*nb+6)*_TINY))
        Rupper=_up(abs(R)+Rerr)
        P=coupling.transpose(0,2,1)@X
        Perr=_up(_up(g*_product_upper(abs(coupling.transpose(0,2,1)),abs(X)))+_up(4*(2*nb+6)*_TINY))
        Ps=(P+P.transpose(0,2,1))*.5
        Perr=_up(_up(_up(.5*_up(Perr+Perr.transpose(0,2,1)))+_up(g*_up(abs(P)+abs(P.transpose(0,2,1)))))+4*_TINY)
        if (not np.isfinite(Ps).all() or not np.isfinite(Perr).all()
                or not np.array_equal(Ps,Ps.transpose(0,2,1))
                or not np.array_equal(Perr,Perr.transpose(0,2,1))):
            return None
        rr=np.broadcast_to(ends[:,:,None],Ps.shape).ravel()
        cc=np.broadcast_to(ends[:,None,:],Ps.shape).ravel()
        valid=(rr>=0)&(cc>=0)
        Q=A[:n0,:n0]-sparse.coo_matrix((Ps.ravel()[valid],(rr[valid],cc[valid])),
                                      shape=(n0,n0)).tocsr()
        Q=((Q+Q.T)*.5).tocsr()
        if not np.isfinite(Q.data).all() or (Q-Q.T).nnz:
            return None
        Xa=abs(X)
        Xnorm=_spectral_upper(float(np.max(_sum_upper(Xa,axis=2,count=12))),
            float(np.max(_scatter_upper(_sum_upper(Xa,axis=1,count=nb)[ends>=0],ends[ends>=0],n0))))
        rho=_spectral_upper(float(np.max(_sum_upper(Rupper,axis=2,count=12))),
            float(np.max(_scatter_upper(_sum_upper(Rupper,axis=1,count=nb)[ends>=0],ends[ends>=0],n0))))
        absrows=_scatter_upper(abs(Ps.ravel()[valid]),rr[valid],n0)
        errrows=_scatter_upper(Perr.ravel()[valid],rr[valid],n0)
        arows=np.asarray(abs(A[:n0,:n0]).sum(axis=1)).ravel()
        arows=_up(arows/_down(1-_gamma(n0+2)))
        eta=float(np.max(_up(_up(errrows+_up(_gamma(4*memb+16)*_up(arows+absrows)))+_up(4*(4*memb+16)*_TINY))))
        penalty=float(_up(_up(Xnorm*rho)+_up(_up(rho*rho)/delta)))
        dense=Q.toarray()
        qbound=float(_shifted_bound(dense,_trial_shift(dense,eta+penalty)))
        s_lower=float(_down(_down(qbound-eta)-penalty))
        if not np.isfinite([delta,rho,Xnorm,eta,penalty,qbound,s_lower]).all() or s_lower<=0:
            return None
        return dict(internal_lower=delta,schur_lower=s_lower,reduced_coordinates=n0)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError,MemoryError):
        return None
