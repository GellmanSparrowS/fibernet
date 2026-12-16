"""Pure fixed-position line interactions, with bounded SIMD batches for far pairs."""
from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss
from ._electrostatic_line import closest, distribution

@lru_cache
def _rule(order=24):
    t,w=leggauss(order)
    N=np.column_stack(((1-t)*.5,(1+t)*.5))
    return N,(w[:,None]*w[None,:])*.25

def interactions(x,e,q,radii,parents,coefficient,*,batch=48,reference=False):
    # Restrict this SI evaluator to a domain where squared/cubed lengths
    # and charge products remain meaningful in float64.
    if (not np.isfinite(x).all() or np.max(np.abs(x),initial=0.)>1.e6
        or not np.isfinite(q).all() or np.any(np.abs(q)>1.e100)
        or np.any((q!=0.) & (np.abs(q)<1.e-100))
        or not np.isfinite(radii).all() or np.any(radii<1.e-12) or np.any(radii>1.e6)
        or not np.isfinite(coefficient) or not 1.e-3<=coefficient<=1.e17):
        raise ValueError('inputs outside the supported SI numerical range')
    i,j=np.tril_indices(len(e),-1)
    keep=np.asarray([parents[a]!=parents[b] for a,b in zip(i,j)],dtype=bool)
    i,j=i[keep],j[keep]
    seg=x[e]
    low,high=seg.min(axis=1),seg.max(axis=1)
    lengths=np.linalg.norm(seg[:,1]-seg[:,0],axis=1)
    if np.any(lengths<1.e-12):
        raise ValueError('charged segment length below supported SI range')
    rmin=radii[i]+radii[j];s=np.maximum(lengths[i],lengths[j])
    bbox=np.maximum(np.maximum(low[i]-high[j],low[j]-high[i]),0.)
    # Absolute coordinate scale guard ensures outward-rounded classification
    # even if subtracting two poorly scaled bounding boxes.
    pad=24*np.finfo(float).eps*np.max(np.abs(seg),initial=0.)
    if np.any(pad>1.e-4*rmin):
        raise ValueError('coordinate precision cannot resolve fiber clearance')
    guaranteed=np.linalg.norm(bbox,axis=1)-pad
    far=np.zeros(len(i),bool) if reference else guaranteed>np.maximum(.30*(s+pad),rmin+pad)
    z=np.zeros((len(i),4,3));u=np.zeros(len(i));qq=coefficient*q[i]*q[j]
    for k in np.flatnonzero(~far):
        a,b=seg[i[k]],seg[j[k]]
        dist,*_=closest(a,b)
        if dist<rmin[k]-pad:raise ValueError('distinct charged fibers overlap or share a node')
        # Actual radius contact is allowed inside the finite guard.
        vv,f,_=distribution(a,b,.5*rmin[k])
        z[k]=qq[k]*f;u[k]=qq[k]*vv
    # Stay conservative for the 12-point rule: the padded bounding-box
    # distance must exceed twice the longest edge. Other far pairs retain
    # 24 points, and close pairs retain their adaptive integral above.
    very_far=far & (guaranteed>2.*(s+pad))
    for order, selected in ((12, very_far), (24, far & ~very_far)):
        far_ix=np.flatnonzero(selected)
        if not len(far_ix):
            continue
        N,W=_rule(order)
        for p in range(0,len(far_ix),batch):
            k=far_ix[p:p+batch]
            anchor=seg[i[k],0,None,:]
            ap=N@(seg[i[k]]-anchor);bp=N@(seg[j[k]]-anchor)
            d=ap[:,:,None,:]-bp[:,None,:,:]
            rho=np.linalg.norm(d,axis=-1)
            fac=qq[k,None,None]*W[None,:,:]
            u[k]=np.sum(fac/rho,axis=(1,2))
            f=(fac/rho**3)[...,None]*d
            z[k,:2]=N.T@f.sum(axis=2);z[k,2:]=-N.T@f.sum(axis=1)
    rhs=np.zeros_like(x)
    np.add.at(rhs,np.column_stack((e[i],e[j])).ravel(),z.reshape(-1,3))
    return rhs,float(u.sum()),int(len(i)),int(np.count_nonzero(far))
