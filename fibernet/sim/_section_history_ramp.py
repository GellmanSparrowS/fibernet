# SPDX-License-Identifier: MIT
"""Pure shared endpoint-ramp constitutive arithmetic, without a solver backend."""
from numbers import Integral, Real
import numpy as np

_MAX_TIME_STEPS=256


def _reject_masks(value):
    if np.ma.isMaskedArray(value):
        if np.any(np.ma.getmaskarray(value)):
            raise ValueError("history may not contain masked coordinates")
        value=value.data
    if isinstance(value,(list,tuple)):
        for item in value:_reject_masks(item)
    elif isinstance(value,np.ndarray) and value.dtype==object:
        for item in value.ravel():_reject_masks(item)



def _binary64(value):
    if not isinstance(value,Real) or isinstance(value,(bool,np.bool_)):
        raise ValueError("history requires real times and strains")
    try:
        x=float(value)
    except (OverflowError,ValueError) as exc:
        raise ValueError("history value outside binary64") from exc
    if (not np.isfinite(x) or (value!=0 and x==0) or 0<abs(x)<np.finfo(float).tiny
        or (isinstance(value,Integral) and int(x)!=int(value))
        or (isinstance(value,np.floating) and value.dtype.itemsize>8 and type(value)(x)!=value)):
        raise ValueError("history value not resolved in binary64")
    return x



def _history_inputs(times_s,macro_strain_history):
    _reject_masks(times_s);_reject_masks(macro_strain_history)
    t0=np.asarray(times_s,dtype=object);s0=np.asarray(macro_strain_history,dtype=object)
    if t0.ndim!=1 or not 2<=len(t0)<=_MAX_TIME_STEPS+1 or s0.shape!=(len(t0),6):
        raise ValueError("expected bounded time vector and matching six-mode strain history")
    t=np.array([_binary64(v) for v in t0]);s=np.array([_binary64(v) for v in s0.ravel()]).reshape(s0.shape)
    norm=np.linalg.norm(s,axis=1)
    dt=np.diff(t)
    if (t[0]!=0 or np.any(dt<np.finfo(float).tiny) or np.any(s[0]) or np.any(norm>.02)
        or np.any((norm==0)&np.any(s!=0,axis=1))):
        raise ValueError("history must begin at a stress-free zero strain and time; increasing finite times, gradient norm <=.02")
    return t,s



def _ramp_coefficients(law,dt):
    """Restricted exact local linear-generalized-strain ramp, not global equilibrium."""
    if law.parallel_viscosity:
        raise ValueError("linear-ramp section history excludes parallel dashpots")
    dt=_binary64(dt)
    if dt<=0:
        raise ValueError("unresolved exact-ramp dt")
    moduli=np.array([e for e,_ in law.branches])
    x=np.array([dt/tau for _,tau in law.branches])
    if not np.isfinite(x).all() or np.any((x<1e-8)|(x>1e4)):
        raise ValueError("exact-ramp branch step outside tested range")
    a=np.exp(-x);phi=-np.expm1(-x)/x
    psi=np.empty_like(x);A=np.empty_like(x);B=np.empty_like(x);C=np.empty_like(x)
    # The positive Gram integral avoids subtractive loss for very small x.
    u,w=np.polynomial.legendre.leggauss(12);u=(u+1)/2;w=w/2
    for i,v in enumerate(x):
        if v<.1:
            f=np.exp(-v*u);g=-np.expm1(-v*u)/v
            psi[i]=np.dot(w,g);A[i]=np.dot(w,f*f);B[i]=np.dot(w,f*g);C[i]=np.dot(w,g*g)
        else:
            psi[i]=(1-phi[i])/v;A[i]=-np.expm1(-2*v)/(2*v)
            B[i]=(phi[i]-A[i])/v;C[i]=(1-2*phi[i]+A[i])/v**2
    rem=C-B*B/A
    tangent=law.equilibrium_modulus+float(moduli@phi)
    if not np.isfinite(tangent) or tangent<=0 or not np.all(rem>0):
        raise ValueError("unresolved exact-ramp coefficients")
    return moduli,x,a,phi,psi,A,B,rem,tangent



def _ramp_trial(law,s,old,d0,dt,coeff):
    e,x,a,phi,psi,A,B,rem,tangent=coeff
    shape=(len(e),)+(1,)*s.ndim
    e,x,a,phi,psi,A,B,rem=(t.reshape(shape) for t in (e,x,a,phi,psi,A,B,rem))
    # Store elastic Maxwell strains directly: subtracting viscous strain
    # from total strain loses the late-time branch signal during a hold.
    ds=s-old;d1=a*d0+phi*ds
    eq=law.equilibrium_modulus
    stress=eq*s+(e*d1).sum(axis=0)
    stored=.5*(eq*s*s+(e*d1*d1).sum(axis=0))
    previous=.5*(eq*old*old+(e*d0*d0).sum(axis=0))
    # Factor the change using the committed elastic strain representation.
    # Compute the real-arithmetic increment without loss at tiny dt/tau.
    # Keep the decaying endpoint formula for the actual represented state;
    # d0+dd would cancel at large dt/tau.
    dd=np.expm1(-x)*d0+phi*ds
    # The stable real increment must agree with the represented state change
    # to within a conservative floating-point roundoff scale, independently
    # of the local physical identity tolerance.
    dd_roundoff=(16*np.finfo(float).eps)*np.abs(d0)+(16*np.finfo(float).eps)*np.abs(a*d0)+(16*np.finfo(float).eps)*np.abs(phi*ds)+(16*np.finfo(float).eps)*np.abs(d1)
    if (not np.isfinite(dd).all() or not np.isfinite(dd_roundoff).all()
            or np.any(np.abs((d1-d0)-dd)>dd_roundoff)):
        raise ValueError("unresolved represented Maxwell strain increment")
    increment=.5*eq*(s+old)*ds+.5*(e*(d1+d0)*dd).sum(axis=0)
    physical=(e*x*(A*(d0+B/A*ds)**2+rem*ds**2)).sum(axis=0)
    work=.5*eq*(s+old)*ds+(e*ds*(phi*d0+psi*ds)).sum(axis=0)
    return dict(stress=stress,elastic_branch_strain=d1,stored_energy_density=stored,
                previous_stored_energy_density=previous,stored_energy_increment_density=increment,physical_dissipation_density=physical,
                numerical_dissipation_density=np.zeros_like(s),endpoint_work_density=work,
                tangent=tangent)

