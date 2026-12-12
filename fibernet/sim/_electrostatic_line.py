"""Private force/energy reference for distinct straight line segments in free space."""
import numpy as np
from scipy.integrate import quad_vec

def closest(a,b):
    v=a[1]-a[0]; w=b[1]-b[0]; c=a[0]-b[0]
    aa=v@v; bb=w@w
    if min(aa,bb)<=0:raise ValueError('degenerate segment')
    points=[(0.,np.clip((c@w)/bb,0,1)),(1.,np.clip(((c+v)@w)/bb,0,1)),
            (np.clip(-(c@v)/aa,0,1),0.),(np.clip(-((c-w)@v)/aa,0,1),1.)]
    across=np.cross(v,w)
    if across@across>0:
        # Direct cross method avoids squaring the conditioning of the angle.
        s=-np.dot(np.cross(c,w),across)/(across@across)
        t=-np.dot(np.cross(c,v),across)/(across@across)
        if 0<s<1 and 0<t<1:points.append((s,t))
    dd,s,t=min((np.linalg.norm(c+s*v-t*w),s,t) for s,t in points)
    return dd,s,t

def distribution(a,b,min_distance, tol=4e-10):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if a.shape!=(2,3) or b.shape!=a.shape or not np.isfinite([a,b]).all() or not np.isfinite(min_distance) or min_distance<=0:
        raise ValueError('finite distinct segments and positive distance guard required')
    origin=a[0].copy(); scale=max(np.linalg.norm(a[1]-a[0]),np.linalg.norm(b[1]-b[0]))
    if scale<=0:raise ValueError('zero length')
    a=(a-origin)/scale;b=(b-origin)/scale
    dd,s0,t0=closest(a,b)
    if dd<min_distance/scale:
        raise ValueError('unsupported near-coincidence or overlap')
    if min(np.linalg.norm(a[1]-a[0]),np.linalg.norm(b[1]-b[0]))<1.e-6:
        raise ValueError('near-pair segment lengths differ by more than 1e6; subdivide the longer segment')
    def integrate(a,b,t0):
        dA=a[1]-a[0]; dB=b[1]-b[0]; L=np.linalg.norm(dB);w=dB/L
        def kernel(t):
            d=a[0]+t*dA-b[0]
            lo=d@w;hi=lo-L
            n=d-lo*w; rho=np.linalg.norm(n)
            R0=np.hypot(rho,lo);R1=np.hypot(rho,hi)
            # Stable reciprocal difference; no physical denominator clipping.
            parallel=L*(lo+hi)/(R0*R1*(R0+R1))
            if lo*hi>0:
                if rho<.05*min(abs(lo),abs(hi)):
                    # Positive magnitudes on outside ray. Stable log1p for weak far interaction.
                    a0,a1=min(abs(lo),abs(hi)),max(abs(lo),abs(hi))
                    Ra,Rb=np.hypot(rho,a0),np.hypot(rho,a1)
                    U=np.log1p((a1-a0)*(1+(a1+a0)/(Ra+Rb))/(a0+Ra))
                else:
                    U=np.arcsinh(lo/rho)-np.arcsinh(hi/rho)
                c=L*(lo+hi)/(R0*R1*(lo*R1+hi*R0))
                perpendicular=c*n
            else:
                if rho==0:raise ValueError('intersecting centerlines')
                U=np.arcsinh(lo/rho)-np.arcsinh(hi/rho)
                perpendicular=((lo/R0-hi/R1)/rho)*(n/rho)
            F=(parallel*w+perpendicular)/L
            return np.r_[U/L,(1-t)*F,t*F]
        s0=(a[0]-b[0])@w; ds=dA@w
        landmarks=[t0]
        if ds!=0:landmarks+= [-s0/ds,(L-s0)/ds]
        points=sorted(set(float(x) for x in landmarks if 0.<x<1.))
        val,err,info=quad_vec(kernel,0.,1.,epsabs=tol*.1,epsrel=tol,points=points,limit=96,full_output=True)
        if not info.success or not np.isfinite(val).all():
            raise RuntimeError('outer quadrature failed requested tolerance')
        return val[0],val[1:].reshape(2,3),int(info.neval)
    ua,fa,na=integrate(a,b,s0);ub,fb,nb=integrate(b,a,t0)
    f=np.vstack((fa,fb));c1=np.vstack((a,b))
    if (abs(ua-ub)>4e-9*max(abs(ua),abs(ub))
        or np.linalg.norm(f.sum(0))>4e-9*np.linalg.norm(f)
        or np.linalg.norm(np.cross(c1,f).sum(0))>4e-9*np.linalg.norm(f)):
        raise RuntimeError('independent near-pair force and energy cross-check failed')
    return .5*(ua+ub)/scale, f/(scale*scale),na+nb
