"""Uniform, non-polarizable finite rectangle. All positions/fields SI."""
import numpy as np
from functools import lru_cache
from scipy.integrate import quad_vec
from numpy.polynomial.legendre import leggauss
EPS0 = 8.8541878128e-12

def field_potential(points, half_extent, sigma, eps_r=1.):
    p=np.asarray(points,dtype=float); a,b=np.asarray(half_extent,float)
    if p.shape[-1]!=3 or not np.all(np.isfinite(p)) or not np.isfinite([a,b,sigma,eps_r]).all():
        raise ValueError('invalid rectangular sheet arguments')
    z=p[...,2]
    if min(a,b,eps_r)<=0 or np.any(z<=0):
        raise ValueError('positive extent, permittivity and height required')
    phi=np.zeros_like(z);field=np.zeros_like(p)
    for i in (-1,1):
        x=i*a-p[...,0]
        for j in (-1,1):
            y=j*b-p[...,1]
            r=np.sqrt(x*x+y*y+z*z)
            I=np.arcsinh(y/np.hypot(x,z))
            J=np.arcsinh(x/np.hypot(y,z))
            W=np.arctan2(x*y,z*r)
            s=i*j
            phi+=s*(x*I+y*J-z*W)
            field+=s*np.stack((I,J,W),axis=-1)
    m=sigma/(4*np.pi*EPS0*eps_r)
    return field*m,phi*m

def cuts(A,B,h):
    v=B-A
    return sorted(set(float((s*h[i]-A[i])/v[i]) for i in (0,1) if v[i] for s in (-1,1)
                      if 0<(s*h[i]-A[i])/v[i]<1))

def segment_rectangle_distance(A,B,h):
    A,B,h=np.asarray(A,float),np.asarray(B,float),np.asarray(h,float)
    pts=[0.,*cuts(A,B,h),1.]
    v=B-A
    best=np.inf
    for a,b in zip(pts[:-1],pts[1:]):
        p=A+(a+b)*.5*v
        sign=np.sign(p[:2]);active=np.abs(p[:2])>h
        N=np.r_[active,True]
        offset=np.r_[h*sign,0.]
        dv=v[N];c0=(A-offset)[N]
        t=np.clip(-c0@dv/(dv@dv),a,b) if np.any(dv) else a
        q=A+t*v
        best=min(best,np.linalg.norm(np.r_[(np.abs(q[:2])-h).clip(0),q[2]]))
    return best

@lru_cache
def rule(n):
    g,w=leggauss(n)
    return np.stack(np.meshgrid(g,g,indexing="ij"),axis=-1).reshape(-1,2),np.outer(w,w).ravel()

def sheet_line(A,B,extent,Q,sigma,eps):
    A,B,h=np.asarray(A,float),np.asarray(B,float),np.asarray(extent,float)
    # Normalize geometry and field to avoid a mixed-unit absolute error test.
    scale=h.max();A,B,h=A/scale,B/scale,h/scale
    if min(A[2],B[2])<=0:raise ValueError('collector model requires centerlines above the sheet plane')
    # Freeze far choice for this whole segment; far analytic corner terms
    # would suffer cancellation. A smooth integrand with panel extent/d <=.05.
    far=segment_rectangle_distance(A,B,h)>=20.
    if far:
        p,w=rule(12);p=np.column_stack((p*h,np.zeros(len(p))));f=np.prod(h)*w
    def kernel(t):
        x=(1-t)*A+t*B
        if far:
            d=x-p;r=np.linalg.norm(d,axis=1)
            E=np.sum((f/r**3)[:,None]*d,axis=0);phi=np.sum(f/r)
            pref=sigma/(4*np.pi*EPS0*eps);E*=pref;phi*=pref
        else:
            E,phi=field_potential(x,h,sigma,eps)
        return np.r_[phi,(1-t)*E,t*E]
    r,er,info=quad_vec(kernel,0.,1.,epsabs=1e-12,epsrel=2e-9,points=cuts(A,B,h),limit=96,full_output=True)
    if not info.success:raise RuntimeError('unable to integrate finite-sheet load at requested tolerance')
    return Q*r[1:].reshape(2,3),float(Q*scale*r[0])

def sheet_load(x,e,q,extents,sigma,eps_r=1.):
    f=np.zeros_like(x);u=0.
    for (a,b),Q in zip(e,q):
        fs,us=sheet_line(x[a],x[b],extents,Q,sigma,eps_r)
        np.add.at(f,[a,b],fs);u+=us
    return f,u
