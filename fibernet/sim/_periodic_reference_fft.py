"""Private reusable periodic-lattice reference preconditioner.

One internal construction function, no new public API. Blocks describe an
SPD modulo declared translations *reference* lattice; the actual mechanical
or transport operator is unchanged. Exact station permutation supplied by
caller. Reject unresolved modes, invalid grids and incompatible gauges.
"""
import numbers
import math
import numpy as np
from scipy.fft import rfftn, irfftn
from scipy.sparse.linalg import LinearOperator

def reference_fft(shape, offsets, blocks, gauge, *, grid_index=None, pin_node=None):
    """Return inverse reference operator in zero-mean or pinned coordinates.

    shape: three integer parent-grid periods; offsets: integer translations of
    second endpoint, one directed representative per undirected stencil pair.
    blocks: average physical 2b×2b end stiffness for each offset. gauge:
    coordinate indices of constant displacement nullspace, e.g. (0,1,2).
    A pinned gauge removes these entries at pin_node; all other components
    are retained, including constant rotations. No actual stiffness added.
    """
    if len(shape)!=3 or any(isinstance(v,(bool,np.bool_)) or not isinstance(v,numbers.Integral) or v<2 for v in shape):
        raise ValueError("three integral periods >=2 required")
    shape=tuple(map(int,shape));N=math.prod(shape)
    if N<=0 or N>20_000_000:raise ValueError("reference grid exceeds budget")
    raw=np.asarray(offsets)
    if raw.ndim!=2 or raw.shape[1]!=3 or raw.dtype.kind not in 'iu':raise ValueError("integer reference stencil required")
    if raw.dtype.kind=='u' and np.any(raw>=np.asarray(shape,dtype=np.uint64)):raise ValueError('invalid reference offset')
    off=raw.astype(np.int64)
    if np.any(off<=-np.asarray(shape)) or np.any(off>=np.asarray(shape)) or np.any(np.all(off%np.asarray(shape)==0,axis=1)):
        raise ValueError("invalid reference offset")
    # Reject duplicate or reverse-equivalent offset representatives.
    unordered=[min(tuple(v%shape),tuple(-v%shape)) for v in off]
    if len(set(unordered))!=len(unordered):raise ValueError("duplicate reference stencil pair")
    B=np.asarray(blocks)
    if B.dtype.kind not in "fiu" or B.ndim!=3 or len(B)!=len(off) or B.shape[1]!=B.shape[2] or B.shape[1]%2 or B.shape[1]==0:
        raise ValueError("finite real paired reference blocks required")
    B=B.astype(np.float64);b=B.shape[1]//2
    if b>12 or not np.isfinite(B).all() or not np.any(B):raise ValueError("unresolved reference blocks")
    norm=np.linalg.norm(B)
    if np.linalg.norm(B-B.swapaxes(1,2))>1e-12*norm:raise ValueError("nonsymmetric reference blocks")
    ga=tuple(gauge)
    if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,numbers.Integral) or v<0 or v>=b for v in ga) or len(set(ga))!=len(ga):
        raise ValueError("invalid reference gauge coordinates")
    ga=np.array(ga,dtype=np.int64)
    if grid_index is None:order=np.arange(N)
    else:
        order=np.asarray(grid_index)
        if order.dtype.kind not in "iu" or order.shape!=(N,) or order.min()!=0 or order.max()!=N-1 or len(np.unique(order))!=N:raise ValueError("grid index must be a permutation")
        order=order.astype(np.int64,copy=True)
    if pin_node is not None:
        if isinstance(pin_node,(bool,np.bool_)) or not isinstance(pin_node,numbers.Integral) or not 0<=pin_node<N:raise ValueError("invalid pinned station")
        pin_node=int(pin_node)
    # Diagonal equilibration of reference symbol; constant per coordinate.
    diag=np.sum(np.diagonal(B[:,:b,:b],axis1=1,axis2=2)+np.diagonal(B[:,b:,b:],axis1=1,axis2=2),axis=0)
    if np.any(diag<=0) or not np.isfinite(diag).all():raise ValueError("unresolved reference diagonal")
    scale=1/np.sqrt(diag)
    if math.prod((shape[0],shape[1],shape[2]//2+1))*b*b>30_000_000:raise ValueError("reference spectrum exceeds memory budget")
    grid=np.stack(np.meshgrid(2*np.pi*np.fft.fftfreq(shape[0]),2*np.pi*np.fft.fftfreq(shape[1]),2*np.pi*np.fft.rfftfreq(shape[2]),indexing="ij"),axis=-1)
    S=np.zeros(grid.shape[:-1]+(b,b),np.complex128)
    for h,v in zip(B,off):
        phase=np.exp(1j*(grid@v))
        S+=h[:b,:b]+h[b:,b:]+phase[...,None,None]*h[:b,b:]+phase.conj()[...,None,None]*h[b:,:b]
    S*=scale[:,None]*scale[None,:]
    base=np.linalg.norm(S[0,0,0]);maxs=float(np.max(abs(S)))
    if not np.isfinite(S).all() or maxs<=0 or np.max(abs(S-S.swapaxes(-1,-2).conj()))>1e-11*maxs:raise ValueError("unresolved Hermitian reference")
    if len(ga):
        if np.linalg.norm(S[0,0,0,ga,:])>1e-10*max(base,maxs):raise ValueError("declared gauge is not a reference nullspace")
        S[0,0,0,ga,:]=0;S[0,0,0,:,ga]=0;S[0,0,0,ga,ga]=1
    eig=np.linalg.eigvalsh(S);emax=float(np.max(eig));emin=float(np.min(eig))
    if not np.isfinite([emax,emin]).all() or emin<=1e-13*emax:raise ValueError("reference has unresolved non-gauge modes")
    inv=np.linalg.inv(S)
    if len(ga):inv[0,0,0,ga,:]=0;inv[0,0,0,:,ga]=0
    # Input/output ordering is caller station order, never inferred from IDs.
    free=np.ones((N,b),bool)
    if pin_node is not None:free[pin_node,ga]=False
    free=free.ravel();size=int(free.sum())
    def applied(w):
        w=np.asarray(w,dtype=np.float64).reshape(-1)
        if len(w)!=size or not np.isfinite(w).all():raise ValueError("invalid reference right-hand side")
        x=np.zeros(N*b);x[free]=w;x=x.reshape(N,b)
        if len(ga):
            if pin_node is None:x[:,ga]-=x[:,ga].mean(0)
            else:x[pin_node,ga]=-x[:,ga].sum(0)
        y=np.empty_like(x);y[order]=x*scale
        F=rfftn(y.reshape(shape+(b,)),axes=(0,1,2))
        u=irfftn(np.einsum('...ij,...j->...i',inv,F),s=shape,axes=(0,1,2)).reshape(N,b)[order]*scale
        if len(ga):
            if pin_node is None:u[:,ga]-=u[:,ga].mean(0)
            else:u[:,ga]-=u[pin_node,ga]
        out=u.ravel()[free]
        if not np.isfinite(out).all():raise ValueError("nonfinite reference inverse")
        return out
    return LinearOperator((size,size),matvec=applied,rmatvec=applied,dtype=np.float64)
