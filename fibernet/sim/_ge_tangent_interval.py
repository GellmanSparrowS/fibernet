# SPDX-License-Identifier: MIT
"""Directed binary64 interval residual for a stored symmetric matrix.
No enclosure of physical finite-difference error is attempted.
"""
import math
import sys
import numpy as np
from scipy.sparse import csr_matrix

up=lambda x: math.nextafter(float(x),math.inf)
down=lambda x: math.nextafter(float(x),-math.inf)

def comparison_majorant(L,transpose=False):
    T=L.T.tocsr() if transpose else L.tocsr()
    n=T.shape[0];w=np.zeros(n)
    order=range(n-1,-1,-1) if transpose else range(n)
    for i in order:
        value=1.
        for j,v in zip(T.indices[T.indptr[i]:T.indptr[i+1]],T.data[T.indptr[i]:T.indptr[i+1]]):
            if j==i:
                if v!=1.0:raise ValueError("factor is not unit triangular")
                continue
            if (j<i if transpose else j>i):raise ValueError("factor not triangular")
            value=up(value+up(abs(v)*w[j]))
        w[i]=value
    if not np.isfinite(w).all():raise ValueError("nonfinite triangular comparison bound")
    return float(w.max())

def signed_interval_times(lo,hi,value):
    value=np.asarray(value)
    return (np.nextafter(np.where(value>=0,lo*value,hi*value),-np.inf),
            np.nextafter(np.where(value>=0,hi*value,lo*value),np.inf))

def check_binary64():
    tiny=math.nextafter(0.,1.); arr=np.array([tiny],dtype=np.float64)
    if not (sys.float_info.radix==2 and sys.float_info.mant_dig==53
            and np.finfo(np.float64).nmant==52 and tiny.hex()=="0x0.0000000000001p-1022"
            and tiny>0 and tiny+tiny>tiny and tiny*1.0==tiny
            and (arr+arr)[0]>arr[0] and (arr*np.ones(1))[0]==arr[0]):
        raise ValueError("binary64 gradual underflow arithmetic unsupported")
    half=2.**-53
    if not (1.+half==1. and 1.+3*half==1.+2.**-51
            and (np.array([1.])+half)[0]==1.
            and (np.array([1.])+3*half)[0]==1.+2.**-51):
        raise ValueError("binary64 nearest rounding sanity check failed")

def directed_spd(H,scale,lu):
    """Check stored floating H for exact-real SPD conditional on IEEE operations."""
    check_binary64()
    if H.dtype!=np.float64 or H.shape[0]!=H.shape[1] or not H.has_canonical_format:
        raise ValueError("canonical square float64 matrix required")
    H=H.tocsr(copy=True)
    n=H.shape[0];d=lu.U.diagonal();L=lu.L.tocsr(copy=True)
    if L.shape!=(n,n) or L.dtype!=np.float64 or not L.has_canonical_format or d.dtype!=np.float64 or d.shape!=(n,):
        raise ValueError("canonical float64 factor required")
    LC=L.tocsc()
    if (np.asarray(scale).shape!=(n,) or np.asarray(scale).dtype!=np.float64
            or not np.array_equal(lu.perm_r,lu.perm_c)
            or not np.array_equal(np.sort(lu.perm_r),np.arange(n))):
        raise ValueError("invalid scale or symmetric permutation")
    if not np.isfinite(H.data).all() or not np.isfinite(L.data).all() or not np.isfinite(d).all() or not np.isfinite(scale).all():raise ValueError("nonfinite input")
    if np.any(scale<=0) or np.any(d<=0):return dict(proved=False,reason="nonpositive pivot or scaling")
    if (H-H.T).nnz and np.any((H-H.T).data!=0):raise ValueError("stored H is not exactly symmetric")
    if np.any(L.diagonal()!=1.0):raise ValueError("unit diagonal required")
    perm=np.argsort(lu.perm_r)
    hp=H[perm,:][:,perm].tocsr();sp=scale[perm]
    row_major=comparison_majorant(L);col_major=comparison_majorant(L,True)
    lb=down(float(d.min())/up(row_major*col_major))
    if not np.isfinite(lb) or lb<=0:return dict(proved=False,reason="nonpositive comparison lower bound")
    # Every nonzero in each exact product row is included. Directed rounding
    # surrounds each of the two multiplications and every accumulation.
    max_bound=0.;nterms=0
    for i in range(n):
        low=np.zeros(n);high=np.zeros(n);support=np.zeros(n,bool)
        for k,lik in zip(L.indices[L.indptr[i]:L.indptr[i+1]],L.data[L.indptr[i]:L.indptr[i+1]]):
            js=LC.indices[LC.indptr[k]:LC.indptr[k+1]];ljk=LC.data[LC.indptr[k]:LC.indptr[k+1]]
            p=lik*d[k]
            tlo,thi=signed_interval_times(down(p),up(p),ljk)
            low[js]=np.nextafter(low[js]+tlo,-np.inf);high[js]=np.nextafter(high[js]+thi,np.inf)
            support[js]=True;nterms+=len(js)
        slo=np.zeros(n);shi=np.zeros(n)
        js=hp.indices[hp.indptr[i]:hp.indptr[i+1]];vals=hp.data[hp.indptr[i]:hp.indptr[i+1]]
        p=sp[i]*vals
        slo[js],shi[js]=signed_interval_times(np.nextafter(p,-np.inf),np.nextafter(p,np.inf),sp[js])
        support[js]=True
        ind=np.flatnonzero(support)
        e_low=np.nextafter(slo[ind]-high[ind],-np.inf)
        e_high=np.nextafter(shi[ind]-low[ind],np.inf)
        abs_up=np.maximum(abs(e_low),abs(e_high))
        row=0.
        for v in abs_up: row=up(row+float(v))
        if not math.isfinite(row):raise ValueError("nonfinite residual enclosure")
        max_bound=max(max_bound,row)
    return dict(proved=bool(lb>max_bound),lower_bound=lb,residual_inf_upper=max_bound,margin_lower=down(lb-max_bound),
                row_bound=row_major,col_bound=col_major,product_terms=nterms)

def negative_rayleigh(H,scale,lu):
    """Find and verify one negative direction of the exact stored H.
    Triangular solve is only a candidate generator, not part of proof.
    """
    check_binary64()
    if H.format!='csr' or H.dtype!=np.float64 or H.shape[0]!=H.shape[1] or not H.has_canonical_format or not np.isfinite(H.data).all():
        raise ValueError('canonical finite square float64 CSR required')
    from scipy.sparse.linalg import spsolve_triangular
    d=lu.U.diagonal()
    choices=np.flatnonzero(d<0)
    if not len(choices):return dict(proved=False,reason="no negative pivot")
    n=H.shape[0];p=np.argsort(lu.perm_r)
    target=np.zeros(n);target[choices[np.argmin(d[choices])]]=1.
    x=spsolve_triangular(lu.L.T.tocsr(),target,lower=False,unit_diagonal=True)
    v=np.zeros(n);v[p]=scale[p]*x
    if not np.isfinite(v).all() or np.max(abs(v))==0:return dict(proved=False,reason="invalid direction")
    v/=np.max(abs(v))
    # Exact-real quadratic form on the chosen stored float64 vector.
    lo=0.;hi=0.
    for i in range(n):
        js=H.indices[H.indptr[i]:H.indptr[i+1]];a=H.data[H.indptr[i]:H.indptr[i+1]]
        p0=a*v[i]
        elo,ehi=signed_interval_times(np.nextafter(p0,-np.inf),np.nextafter(p0,np.inf),v[js])
        for e1,e2 in zip(elo,ehi):
            lo=down(lo+e1);hi=up(hi+e2)
    if not np.isfinite([lo,hi]).all():return dict(proved=False,reason="nonfinite quadratic enclosure")
    return dict(proved=bool(hi<0),quadratic_lower=lo,quadratic_upper=hi,vector_max=float(np.max(abs(v))))
