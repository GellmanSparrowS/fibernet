"""Bounded-work vectorized finite-sheet line loads for smooth geometry.
Exact adaptive original integrator remains fallback, not a silent clipping."""
from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss
from ._electrostatic_collector import field_potential,sheet_line,segment_rectangle_distance

_MAX_ADAPTIVE_SHEET_SEGMENTS=2048

@lru_cache
def _rule(n):
    t,w=leggauss(n);return (t+1)*.5,w*.5

def sheet_load_batch(x,e,q,rad,extents,sigma,eps_r=1.):
    x=np.asarray(x,float);e=np.asarray(e);q=np.asarray(q,float);rad=np.asarray(rad,float)
    h=np.asarray(extents,float);scale=float(h.max());a=x[e[:,0]];b=x[e[:,1]];length=np.linalg.norm(b-a,axis=1)
    pad=24*np.finfo(float).eps*max(scale,np.max(abs(x[e]),initial=0.))
    low=np.minimum(a[:,2],b[:,2])
    if np.any(low<1e-12) or np.any(pad>1e-4*rad):raise ValueError('sheet clearance outside supported SI range')
    for i in np.flatnonzero(low<rad-pad):
        if segment_rectangle_distance(a[i],b[i],h)<rad[i]-pad:raise ValueError('fiber overlaps finite sheet')
    f=np.zeros_like(x);energy=0.;adaptive=0;quadrature=0
    if not sigma:return f,energy,dict(collector_adaptive_segments=0,collector_quadrature_segments=0)
    # Smooth supported domain: centerline height resolved relative to length;
    # analytic finite-sheet corner formula avoided far from collector.
    safe=(low>=.25*length)&(np.maximum(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))<18*scale)
    fallback=list(np.flatnonzero(~safe))
    if len(fallback)>_MAX_ADAPTIVE_SHEET_SEGMENTS:raise ValueError('adaptive sheet quadrature work budget exceeded')
    def integrate(ix,n):
        t,w=_rule(n);aa=a[ix]/scale;bb=b[ix]/scale;p=aa[:,None,:]*(1-t[None,:,None])+bb[:,None,:]*t[None,:,None]
        E,phi=field_potential(p,h/scale,sigma,eps_r)
        U=np.einsum('t,nt->n',w,phi)
        fa=np.einsum('t,ntk->nk',w*(1-t),E);fb=np.einsum('t,ntk->nk',w*t,E)
        return U,np.stack((fa,fb),axis=1)
    ix=np.flatnonzero(safe)
    for start in range(0,len(ix),1024):
        j=ix[start:start+1024];u16,f16=integrate(j,16);u32,f32=integrate(j,32)
        en=np.abs(u16-u32)<=2e-10*np.maximum(abs(u32),1e-12)
        fn=np.linalg.norm((f16-f32).reshape(-1,6),axis=1)<=2e-10*np.maximum(np.linalg.norm(f32.reshape(-1,6),axis=1),1e-12)
        ok=en&fn
        selected=j[ok];np.add.at(f,e[selected].ravel(),(q[selected,None,None]*f32[ok]).reshape(-1,3));energy+=float(np.sum(q[selected]*scale*u32[ok]));quadrature+=len(selected)
        fallback.extend(j[~ok].tolist())
        if len(fallback)>_MAX_ADAPTIVE_SHEET_SEGMENTS:raise ValueError('adaptive sheet quadrature work budget exceeded')
    for i in fallback:
        fs,u=sheet_line(a[i],b[i],h,q[i],sigma,eps_r);np.add.at(f,e[i],fs);energy+=u;adaptive+=1
    return f,energy,dict(collector_adaptive_segments=adaptive,collector_quadrature_segments=quadrature)
