# SPDX-License-Identifier: MIT
"""Pure shared endpoint-ramp constitutive arithmetic, without a solver backend."""
from numbers import Integral, Real
from dataclasses import dataclass
from collections.abc import Mapping
import numpy as np

_MAX_TIME_STEPS=256


def _reject_masks(value):
    if np.ma.isMaskedArray(value):
        if np.any(np.ma.getmaskarray(value)):
            raise ValueError("history may not contain masked coordinates")
        value=value.data
    # NumPy converts ns-resolution datetime/timedelta arrays into ordinary
    # Python integers for dtype=object, silently losing their units.
    if isinstance(value,np.ndarray) and value.dtype.kind in ("m","M"):
        raise ValueError("history requires explicit real seconds and strains")
    if isinstance(value,(list,tuple)):
        for item in value:_reject_masks(item)
    elif isinstance(value,np.ndarray) and value.dtype==object:
        for item in value.ravel():_reject_masks(item)



def _binary64(value):
    if not isinstance(value,Real) or isinstance(value,(bool,np.bool_,np.timedelta64,np.datetime64)):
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



@dataclass(frozen=True)
class _ClockLaw:
    law: object
    clock_id: int
    @property
    def branches(self): return self.law.branches
    @property
    def equilibrium_modulus(self): return self.law.equilibrium_modulus
    @property
    def parallel_viscosity(self): return self.law.parallel_viscosity


def _clock_key(v):
    if isinstance(v, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(v, Integral) or int(v) < 0:
        raise ValueError("thermal clock IDs must be nonnegative integers")
    return int(v)


def _normalize_reduced_times(norm_laws,t,reduced_times_s):
    """Resolve one optional common vector or stable physical edge-ID map.
    Exact equivalent clocks are interned; no numerical approximation or
    caller-owned array is retained. Explicit reduced time is in seconds.
    """
    if reduced_times_s is None:
        return dict.fromkeys(norm_laws,0),{0:t}
    def clock(raw):
        _reject_masks(raw)
        a=np.asarray(raw,dtype=object)
        if a.shape!=t.shape:
            raise ValueError("reduced time must follow physical history time grid")
        v=np.array([_binary64(x) for x in a])
        if v[0]!=0 or np.any(np.diff(v)<np.finfo(float).tiny):
            raise ValueError("positive finite reduced time intervals required")
        # Copy before use. Canonicalize the zero so +0 and -0 share one family.
        v[0]=0.
        return np.frombuffer(v.tobytes(),dtype=np.float64).reshape(v.shape)
    if not isinstance(reduced_times_s,Mapping):
        return dict.fromkeys(norm_laws,0),{0:clock(reduced_times_s)}
    # Validate exact physical edge keys before any large per-edge clock copy.
    if len(reduced_times_s)!=len(norm_laws):
        raise ValueError("reduced time must cover exactly the physical edge IDs")
    snapshot={}
    for k,v in reduced_times_s.items():
        i=_clock_key(k)
        if i in snapshot:raise ValueError("duplicate physical edge clock")
        snapshot[i]=v
    if set(snapshot)!=set(norm_laws):
        raise ValueError("reduced time must cover exactly the physical edge IDs")
    by_value={};by_identity={};edge_clocks={};clocks={}
    for k in sorted(snapshot):
        raw=snapshot[k];ident=id(raw)
        # Snapshot values keep their identity alive throughout admission. This
        # avoids repeatedly checking shared clock objects in large networks.
        cid=by_identity.get(ident)
        if cid is None:
            v=clock(raw);key=v.tobytes()
            cid=by_value.get(key)
            if cid is None:
                if len(clocks)>=4096:raise ValueError("reduced time family budget")
                cid=len(clocks);by_value[key]=cid;clocks[cid]=v
            by_identity[ident]=cid
        edge_clocks[k]=cid
    return edge_clocks,clocks


def _reduced_time_preflight(reference,norm_laws,edge_clocks,clocks,t):
    """Retain the native absolute E contrast bound on actual reduced increments.
    Group by normalized spectrum AND clock; absolute E extrema are not lost
    when identical normalized laws represent different physical moduli."""
    extrema={}
    for key,law in norm_laws.items():
        pair=(law,edge_clocks[key]);E=reference[key].youngs_modulus
        lo,hi=extrema.get(pair,(E,E));extrema[pair]=(min(lo,E),max(hi,E))
        if len(extrema)>4096:raise ValueError("thermal material-clock family budget")
    maximum=1.
    for h in range(1,len(t)):
        lo=float("inf");hi=0.;cached={}
        for (law,clock_id),(Emin,Emax) in extrema.items():
            a=clocks[clock_id];dt=float(a[h]-a[h-1]);key=(law,dt)
            if key not in cached:cached[key]=_ramp_coefficients(law,dt)[-1]
            tangent=cached[key];lo=min(lo,Emin*tangent);hi=max(hi,Emax*tangent)
        if not 0<lo<=hi or hi/lo>1000:
            raise ValueError("actual reduced-time endpoint tangent contrast exceeds supported range")
        maximum=max(maximum,hi/lo)
    return maximum
