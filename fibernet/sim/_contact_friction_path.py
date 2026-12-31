# SPDX-License-Identifier: MIT
"""Private rate-independent isotropic tangent-spring path integration.
Exact straight displacement path at a constant Coulomb spring radius. For linearly varying radius, solve the exact elastic/yield event and
analytical sliding orientation; integrate the positive dissipation with
independently refined quadrature. Three-vector inputs share a contact
frame; moving-frame objective transport is handled by the caller.
"""
import numpy as np
from scipy.spatial.transform import Rotation

def _shrink(s,r,k):
    mag=np.linalg.norm(s,axis=1);now=np.minimum(mag,r)
    scale=np.divide(now,mag,out=np.ones_like(mag),where=mag>0)
    # Work-conjugate pressure-induced plastic return at zero displacement:
    # dissipate released spring energy exactly, never create energy.
    loss=.5*k*(mag-now)*(mag+now)
    return s*scale[:,None],loss

def _constant_radius(s,delta,r,k):
    """Exact radial evolution on circular yield surface, not endpoint projection."""
    S=s.copy();diss=np.zeros(len(r));L=np.linalg.norm(delta,axis=1)
    live=(r>0)&(L>0)
    if not np.any(live):return S,diss
    ii=np.flatnonzero(live);s=s[ii];l=L[ii];r=r[ii];u=delta[ii]/l[:,None]
    a=np.sum(s*u,axis=1);ss=np.sum(s*s,axis=1)
    gap=np.maximum((r-np.sqrt(ss))*(r+np.sqrt(ss)),0.)
    root=np.sqrt(a*a+gap)
    exit_dist=np.where(a<0,root-a,np.divide(gap,root+a,out=np.zeros_like(gap),where=(root+a)>0))
    elastic=l<=exit_dist
    out=s+l[:,None]*u
    slide=~elastic
    if np.any(slide):
        R=r[slide];ex=exit_dist[slide];q=s[slide]+ex[:,None]*u[slide]
        q=q*(R/np.linalg.norm(q,axis=1))[:,None]
        v=u[slide];c=np.clip(np.sum(q*v,axis=1)/R,0.,1.)
        t=(l[slide]-ex)/R
        # c1=tanh(atanh(c)+t), with no overflow even for long sliding.
        em=np.exp(-2*t);den=(1+c)+(1-c)*em
        c1=((1+c)-(1-c)*em)/den
        scale=2*np.exp(-t)/den
        perpendicular=q-(R*c)[:,None]*v
        out[slide]=(R*c1)[:,None]*v+scale[:,None]*perpendicular
        # Integral of radial traction times sliding displacement. For short
        # t use log1p/log-cosh expansion to avoid cancellation near c=0.
        z=np.empty_like(t);small=t<.5
        z[small]=np.log1p(2*np.sinh(.5*t[small])**2+c[small]*np.sinh(t[small]))
        z[~small]=t[~small]+np.log(.5*den[~small])
        diss[ii[slide]]=k*R*R*np.maximum(z,0.)
    S[ii]=out
    return S,diss

from functools import lru_cache
@lru_cache(maxsize=6)
def _quadrature(order):
    x,w=np.polynomial.legendre.leggauss(order)
    return (x+1)/2,w/2


def _variable_radius(s,delta,a,b,k,compute_loss):
    """Straight slip, affine cap: exact yield event and orientation evolution.

    During sliding c=u dot n satisfies dc/dt=L(1-c²)/R(t), even
    when the yield radius varies. Plastic speed is L*c-dR/dt.
    An elastic-to-sliding event is unique for a straight input path because
    ||s+t*d||-R(t) is convex. Dissipation is a nonnegative scalar quadrature.
    """
    S=s+delta;loss=np.zeros(len(a));L=np.linalg.norm(delta,axis=1);dr=b-a
    # At open pressure with no displacement, released elastic energy is
    # dissipated through the shrinking internal yield surface.
    zero=L==0
    if np.any(zero):S[zero],loss[zero]=_shrink(s[zero],b[zero],k)
    sliding=(~zero)&(np.linalg.norm(S,axis=1)>b)
    if not np.any(sliding):return S,loss
    ii=np.flatnonzero(sliding);s=s[ii];d=delta[ii];a=a[ii];b=b[ii];dr=dr[ii];L=L[ii];u=d/L[:,None]
    # Robust bounded event search; the endpoints bracket the last inside
    # state. A cap growing from zero with an outward direction yields at 0.
    lo=np.zeros(len(ii));hi=np.ones(len(ii))
    for _ in range(45):
        t=(lo+hi)/2;g=np.linalg.norm(s+t[:,None]*d,axis=1)-(a*(1-t)+b*t)
        outside=g>0;hi=np.where(outside,t,hi);lo=np.where(outside,lo,t)
    hit=(lo+hi)/2;R=a*(1-hit)+b*hit;duration=1-hit;q=s+hit[:,None]*d
    origin=(a==0)&(hit<1e-12)
    R[origin]=0.;hit[origin]=0.;duration[origin]=1.
    # Direction is born along u at an opening cone apex. Otherwise normalize
    # the event state and resolve near-antiparallel directions using sin(theta)
    # rather than a rounded dot product alone.
    qnorm=np.linalg.norm(q,axis=1);n=np.divide(q,qnorm[:,None],out=u.copy(),where=qnorm[:,None]>0);n[origin]=u[origin]
    c=np.clip(np.sum(n*u,axis=1),-1.,1.)
    # Cross(s,d) is invariant along the elastic path. A tiny transverse
    # component can amplify enormously near a collapsing cap, especially
    # for negative c. Do not classify near-antiparallel as collinear.
    from fractions import Fraction
    cross=np.cross(s,d)
    snorm=np.linalg.norm(s,axis=1)
    def norm3(v):return np.hypot(np.hypot(v[:,0],v[:,1]),v[:,2])
    cn=norm3(cross);close=(cn<1e-12*snorm*L)&(~origin)
    for i in np.flatnonzero(close):
        # Exact cross on the represented binary64 inputs only in the
        # cancellation-sensitive region, regardless of platform longdouble.
        x=[Fraction(float(v)) for v in s[i]];y=[Fraction(float(v)) for v in d[i]]
        raw=(x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0])
        values=np.array([float(v) for v in raw])
        if any(v!=0 and f==0. for v,f in zip(raw,values)):raise ValueError('unresolved transverse direction')
        cross[i]=values
    cn=norm3(cross);collinear=(cn==0)|origin
    denom=qnorm*L
    sn=np.divide(cn,denom,out=np.zeros_like(cn),where=denom>0)
    if np.any((~collinear)&((denom<=0)|(sn<=0)|(sn>1+1e-9)|(abs(c*c+sn*sn-1)>1e-8))):
        raise ValueError('unresolved yield-event direction')
    sn=np.minimum(sn,1.)
    cross_unit=np.divide(cross,cn[:,None],out=np.zeros_like(cross),where=cn[:,None]>0)
    pdir=np.cross(u,cross_unit)
    if np.any(collinear):
        m=collinear;cm=np.where(c[m]>=0,1.,-1.);speed=L[m]*cm-dr[m]
        if np.any(speed<-1e-10*(L[m]+abs(dr[m]))):raise ValueError('invalid collinear yield event')
        S[ii[m]]=(b[m]*cm)[:,None]*u[m]
        loss[ii[m]]=k*.5*(R[m]+b[m])*duration[m]*np.maximum(speed,0.)
    m=~collinear
    if np.any(m):
        if np.any(R[m]<=0):raise ValueError('noncollinear zero-radius event')
        r=R[m];bm=b[m];growth=dr[m];span=duration[m];velo=L[m];z0=np.arcsinh(c[m]/sn[m]);p=pdir[m]
        def radius_at(t):
            f=t/span[:,None]
            return r[:,None]*(1-f)+bm[:,None]*f
        def alpha(t):
            x=growth[:,None]*t/r[:,None]
            radius=radius_at(t)
            # Near opening, growth*t/r can round to -1 even when the
            # actual ending radius is positive. Use log of the true convex
            # interpolation for large cap changes, log1p near equality.
            with np.errstate(divide='ignore',invalid='ignore'):
                ratio=np.divide(np.log1p(np.maximum(x,-1.)),x,out=np.ones_like(x),where=x!=0)
                near=velo[:,None]*t/r[:,None]*ratio
                far=(velo/growth)[:,None]*(np.log(radius)-np.log(r[:,None]))
            return np.where(abs(x)<.5,near,far)
        end_angle=z0+alpha(span[:,None])[:,0];end_angle[bm==0]=np.inf;cf=np.tanh(end_angle);ef=2*np.exp(-abs(end_angle))/(1+np.exp(-2*abs(end_angle)))
        S[ii[m]]=bm[:,None]*(cf[:,None]*u[m]+ef[:,None]*p)
        def integral(order):
            x,w=_quadrature(order);t=span[:,None]*x;radius=radius_at(t)
            cc=np.tanh(z0[:,None]+alpha(t));speed=velo[:,None]*cc-growth[:,None]
            if np.any(speed<-1e-9*(velo[:,None]+abs(growth[:,None]))):raise ValueError('invalid friction sliding event')
            return k*span*((radius*np.maximum(speed,0.))@w)
        if not compute_loss:return S,loss
        resolved=(~np.isfinite(end_angle))|(end_angle-z0>16.)
        old=integral(8);scale=k*np.maximum(r,bm)*(velo+abs(growth))*span
        for order in (16,32,64,128,256):
            val=integral(order)
            unresolved=(abs(val-old)>1e-9*scale+1e-30)&(~resolved)
            if not np.any(unresolved):break
            old=val
        else:
            # Near cone opening the angle can change in a very thin end
            # interval. Adaptive scalar quadrature only on unresolved rows.
            from scipy.integrate import quad
            from warnings import catch_warnings,simplefilter
            from scipy.integrate import IntegrationWarning
            for j in np.flatnonzero(unresolved):
                def scalar(f):
                    radius=r[j]*(1-f)+bm[j]*f;t=span[j]*f
                    x=growth[j]*t/r[j]
                    aa=velo[j]*t/r[j]*(np.log1p(x)/x if x else 1.) if abs(x)<.5 else (velo[j]/growth[j])*(np.log(radius)-np.log(r[j]))
                    return k*span[j]*radius*max(0.,velo[j]*np.tanh(z0[j]+aa)-growth[j])
                with catch_warnings():
                    simplefilter("error",IntegrationWarning)
                    v,err=quad(scalar,0.,1.,epsabs=1e-10*scale[j]+1e-30,epsrel=1e-9,limit=100)
                if not np.isfinite(v) or err>1e-9*scale[j]+1e-30:raise ValueError('variable-radius dissipation quadrature unresolved')
                val[j]=v
        # Comparing global quadrature orders alone can miss an angular
        # boundary layer that lies before the first abscissa of both rules.
        # For large angular evolution, independently integrate subintervals
        # defined by the analytically invertible orientation solution.
        for j in np.flatnonzero(resolved):
            rj,bj,gj,sj,vj,eta=map(float,(r[j],bm[j],growth[j],span[j],velo[j],z0[j]))
            if not sj>0.:raise ValueError('invalid sliding duration')
            points=[0.,1.]
            for angle in (-36.,-18.,-9.,-4.,-2.,-1.,0.,1.,2.,4.,9.,18.,36.):
                evolve=(angle-eta)/vj
                if evolve<=0.:continue
                exponent=gj*evolve
                if exponent>700.:continue
                tau=rj*evolve if gj==0. else rj*np.expm1(exponent)/gj
                f=tau/sj
                if 0.<f<1.:points.append(float(f))
            points=np.unique(points)
            def composite(order,refine):
                gx,gw=_quadrature(order)
                u=(np.arange(refine)[:,None]+gx[None,:])/refine
                widths=np.diff(points);f=(points[:-1,None,None]+widths[:,None,None]*u[None,:,:]).reshape(-1)
                radius=rj*(1-f)+bj*f
                x=gj*(sj*f)/rj
                with np.errstate(divide='ignore',invalid='ignore'):
                    near=vj*(sj*f)/rj*np.divide(np.log1p(np.maximum(x,-1.)),x,out=np.ones_like(x),where=x!=0)
                    far=(vj/gj)*(np.log(radius)-np.log(rj)) if gj!=0. else near
                a=np.where(abs(x)<.5,near,far)
                speed=vj*np.tanh(eta+a)-gj
                if np.any(speed<-1e-9*(vj+abs(gj))):raise ValueError('invalid friction sliding event')
                terms=(k*sj*radius*np.maximum(speed,0.)).reshape(len(widths),refine,len(gx))
                return float(np.sum(widths*np.sum(terms*gw[None,None,:],axis=(1,2))/refine))
            for refine in (1,2,4,8,16):
                low=composite(16,refine);high=composite(32,refine)
                if np.isfinite(high) and abs(high-low)<=1e-10*scale[j]+1e-30:break
            else:raise ValueError('orientation-resolved friction quadrature unresolved')
            val[j]=high
        loss[ii[m]]=val
    return S,loss

def integrate_tangential_friction_path(s,delta,cap0,cap1,k,*,compute_loss=True):
    """Integrate a straight slip increment and affine Coulomb radius.

    The caller supplies tangent vectors in a common transported frame.
    Cap values are the elastic spring-displacement yield radii (m); k is
    tangent stiffness (N/m), returned dissipation is J. Contact onset,
    opening and frame transport belong to the equilibrium/contact owner.
    compute_loss=False is for trial residuals only, never accepted history.
    """
    if type(compute_loss) is not bool:raise ValueError('compute_loss must be bool')
    for value in (s,delta,cap0,cap1):
        if np.ma.isMaskedArray(value) or np.asarray(value).dtype.kind not in 'fiu':raise ValueError('unmasked real friction inputs required')
    if isinstance(k,(bool,np.bool_)) or not isinstance(k,(int,float,np.integer,np.floating)):raise ValueError('real tangent stiffness required')
    s=np.asarray(s,float);delta=np.asarray(delta,float);r0=np.asarray(cap0,float);r1=np.asarray(cap1,float)
    if s.ndim!=2 or s.shape[1]!=3 or delta.shape!=s.shape or r0.shape!=(len(s),) or r1.shape!=r0.shape:
        raise ValueError('paired contact arrays expected')
    if not (np.isfinite(s).all() and np.isfinite(delta).all() and np.isfinite(r0).all() and np.isfinite(r1).all() and np.isfinite(k) and k>0 and np.all(r0>=0) and np.all(r1>=0)):raise ValueError('invalid friction path')
    # Fail closed outside the bounded binary64 pilot domain rather than
    # lose nonzero norms, cap energies, or displacements through underflow.
    for x in (s,delta,r0,r1,np.asarray([k])):
        a=np.abs(x)
        if np.any((a!=0)&((a<1e-100)|(a>1e100))):raise ValueError('friction path outside resolved numeric range')
    if np.any(s[r0==0]!=0):raise ValueError('nonzero spring at zero initial cap')
    mag=np.linalg.norm(s,axis=1)
    if np.any(mag-r0>128*np.finfo(float).eps*np.maximum(mag,r0)):raise ValueError('initial state violates yield surface')
    # Only binary64-roundoff-sized initial projection is allowed; account
    # its positive energy release rather than silently deleting history.
    S,loss=_shrink(s,r0,k)
    # Constant pressure cases are exact without local subdivision.
    constant=(r0==r1)
    if np.any(constant):
        S[constant],increment=_constant_radius(S[constant],delta[constant],r0[constant],k);loss[constant]+=increment
    variable=~constant
    if np.any(variable):
        S[variable],increment=_variable_radius(S[variable],delta[variable],r0[variable],r1[variable],k,compute_loss);loss[variable]+=increment
    if not np.isfinite(S).all() or not np.isfinite(loss).all() or np.any(loss<0) or np.any(np.linalg.norm(S,axis=1)-r1>1e-10*r1) or np.any(S[r1==0]!=0):raise ValueError('unresolved friction path')
    return S,loss



def transport_tangential_spring(s,old_normal,new_normal,*,spin_rad=0.):
    """Transport world tangent spring by declared spin then shortest normal arc.

    `spin_rad` is the prescribed rotation about the old normal, not inferred
    from normals. Zero spin is parallel transport along the shortest arc.
    Inputs have shape (N,3), normals unit length, and s tangent to old normal.
    Refuse large normal turns rather than choosing an ambiguous rotation.
    This is a frame update only, not slip integration or contact matching.
    """
    def checked(v):
        if np.ma.isMaskedArray(v) or np.ma.is_masked(v):raise ValueError('masked contact-frame input')
        if isinstance(v,np.ndarray):
            if v.dtype.kind not in 'fiu':raise ValueError('real numeric contact-frame inputs required')
            if v.dtype.kind in 'iu' and (np.any(v>2**53) or (v.dtype.kind=='i' and np.any(v<-(2**53)))):raise ValueError('unresolved integer contact-frame input')
            with np.errstate(over='ignore',under='ignore',invalid='ignore'):
                a=v.astype(float,copy=False)
            if v.dtype.kind=='f' and v.dtype.itemsize>8 and np.any(a.astype(v.dtype)!=v):raise ValueError('unresolved extended contact-frame input')
        elif isinstance(v,(list,tuple)):
            # Preserve each scalar contract before NumPy coerces mixed types.
            a=np.asarray([checked(z) for z in v],dtype=float)
        elif isinstance(v,(int,float,np.integer,np.floating)) and not isinstance(v,(bool,np.bool_)) and (not isinstance(v,np.generic) or v.dtype.kind in 'fiu'):
            if isinstance(v,(int,np.integer)) and abs(int(v))>2**53:raise ValueError('unresolved integer contact-frame input')
            a=np.asarray(float(v))
            if isinstance(v,np.floating) and v.dtype.itemsize>8 and np.longdouble(a)!=v:raise ValueError('unresolved extended contact-frame input')
        else:raise ValueError('real numeric contact-frame inputs required')
        if not np.isfinite(a).all() or np.any((a!=0)&(abs(a)<np.finfo(float).tiny)):raise ValueError('nonfinite or subnormal contact-frame input')
        return a
    values=[checked(v) for v in (s,old_normal,new_normal,spin_rad)]
    q,n0,n1,spin=values
    if q.ndim!=2 or q.shape[1]!=3 or n0.shape!=q.shape or n1.shape!=q.shape:raise ValueError('contact frames require equal (N,3) arrays')
    if spin.ndim==0:spin=np.full(len(q),float(spin))
    if spin.shape!=(len(q),) or np.any(abs(spin)>np.pi):raise ValueError('bounded per-contact spin required')
    if np.any(abs(np.linalg.norm(n0,axis=1)-1)>1e-10) or np.any(abs(np.linalg.norm(n1,axis=1)-1)>1e-10):raise ValueError('unit contact normals required')
    # Use a scaled norm to avoid underflow in the tangency test.
    magnitude=np.max(abs(q),axis=1,initial=0.);qs=np.divide(q,magnitude[:,None],out=np.zeros_like(q),where=magnitude[:,None]>0)
    if np.any(abs(np.sum(qs*n0,axis=1))>1e-9*np.linalg.norm(qs,axis=1)):raise ValueError('spring not tangent to old normal')
    c=np.sum(n0*n1,axis=1)
    if np.any(c<.5):raise ValueError('normal rotation exceeds supported increment')
    w=np.cos(spin)[:,None]*qs+np.sin(spin)[:,None]*np.cross(n0,qs)+(1-np.cos(spin))[:,None]*n0*np.sum(qs*n0,axis=1)[:,None]
    a=np.cross(n0,n1);p=w+np.cross(a,w)+np.cross(a,np.cross(a,w))/(1+c)[:,None];p-=n1*np.sum(n1*p,axis=1)[:,None]
    before=np.linalg.norm(qs,axis=1);after=np.linalg.norm(p,axis=1)
    if np.any(abs(after-before)>1e-9*before):raise ValueError('contact-frame transport norm unresolved')
    result=p*magnitude[:,None]
    if not np.isfinite(result).all() or np.any((result!=0)&(abs(result)<np.finfo(float).tiny)):raise ValueError('unrepresentable transported spring')
    scaled=np.divide(result,magnitude[:,None],out=np.zeros_like(result),where=magnitude[:,None]>0)
    if np.any(abs(np.linalg.norm(scaled,axis=1)-before)>1e-9*before) or np.any(abs(np.sum(scaled*n1,axis=1))>1e-9*before):raise ValueError('rescaled spring norm or tangent unresolved')
    return result


def _corotational_increment(d0,d1,spin_a,spin_b,spring):
    arrays=(d0,d1,spin_a,spin_b,spring)
    if any(not isinstance(x,np.ndarray) or x.dtype!=np.float64 or x.ndim!=2 or x.shape[1]!=3 or x.shape!=d0.shape or not np.isfinite(x).all() for x in arrays):
        raise ValueError('equal finite binary64 (N,3) rows')
    if max(np.linalg.norm(spin_a,axis=1).max(initial=0),np.linalg.norm(spin_b,axis=1).max(initial=0))>.2:
        raise ValueError('bounded contact increments')
    l0=np.linalg.norm(d0,axis=1);l1=np.linalg.norm(d1,axis=1)
    if np.any(l0<=0) or np.any(l1<=0):raise ValueError('resolved normals required')
    n0=d0/l0[:,None];n1=d1/l1[:,None]
    qa=Rotation.from_rotvec(spin_a).as_quat();qb=Rotation.from_rotvec(spin_b).as_quat()
    # Hemisphere alignment gives shortest equal-weight SO(3) geodesic midpoint.
    qb=np.where(np.sum(qa*qb,axis=1)[:,None]<0,-qb,qb);qm=qa+qb;qm/=np.linalg.norm(qm,axis=1)[:,None]
    mean=Rotation.from_quat(qm)
    nr=mean.apply(n0);sr=mean.apply(spring)
    s=transport_tangential_spring(sr,nr,n1)
    delta=d1-mean.apply(d0);delta-=n1*np.sum(delta*n1,axis=1)[:,None]
    return delta,s


class FixedSampleHistory:
    """Sparse nonzero spring state on immutable material-sample row IDs.

    Internal fixed-quadrature path helper, not a general contact matcher.
    Zero spring states are implicit. Each gather is a sorted disjoint
    material-ID range; old nonzero histories must occur in its live union
    (old or current positive cap). A solver constructs a new snapshot only
    after accepting the physical state. No index remapping is inferred.
    """
    __slots__=('_capacity','_ids_bytes','_spring_bytes')
    def __setattr__(self,name,value):raise AttributeError('fixed history snapshots are immutable')
    def __init__(self,capacity,ids,spring_m):
        if isinstance(capacity,(bool,np.bool_)) or not isinstance(capacity,(int,np.integer)) or (isinstance(capacity,np.generic) and capacity.dtype.kind not in 'iu') or not 0<=int(capacity)<=np.iinfo(np.int64).max:
            raise ValueError('bounded exact history capacity required')
        if not isinstance(ids,np.ndarray) or np.ma.isMaskedArray(ids) or ids.ndim!=1 or ids.dtype.kind not in 'iu':
            raise ValueError('exact unmasked 1D integer history IDs required')
        if not isinstance(spring_m,np.ndarray) or np.ma.isMaskedArray(spring_m) or spring_m.dtype!=np.float64 or spring_m.shape!=(len(ids),3):
            raise ValueError('unmasked binary64 spring rows required')
        capacity=int(capacity)
        if np.any(ids<0) or np.any(ids>=capacity) or np.any(ids[1:]<=ids[:-1]):
            raise ValueError('history IDs must be strictly sorted within capacity')
        if not np.isfinite(spring_m).all() or np.any(np.all(spring_m==0,axis=1)) or np.any((spring_m!=0)&(abs(spring_m)<np.finfo(float).tiny)):
            raise ValueError('nonzero finite resolved spring rows required')
        object.__setattr__(self,'_capacity',capacity)
        object.__setattr__(self,'_ids_bytes',np.ascontiguousarray(ids,dtype=np.int64).tobytes())
        object.__setattr__(self,'_spring_bytes',np.ascontiguousarray(spring_m).tobytes())
    @property
    def ids(self):return np.frombuffer(self._ids_bytes,dtype=np.int64)
    @property
    def spring_m(self):return np.frombuffer(self._spring_bytes,dtype=np.float64).reshape(-1,3)
    @property
    def capacity(self):return self._capacity
    def gather(self,live_ids,*,start,stop):
        for v in (start,stop):
            if isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) or (isinstance(v,np.generic) and v.dtype.kind not in 'iu'):raise ValueError('exact range bounds required')
        start,stop=int(start),int(stop)
        if not 0<=start<=stop<=self._capacity:raise ValueError('history range outside capacity')
        if not isinstance(live_ids,np.ndarray) or np.ma.isMaskedArray(live_ids) or live_ids.ndim!=1 or live_ids.dtype.kind not in 'iu' or np.any(live_ids<start) or np.any(live_ids>=stop) or np.any(live_ids[1:]<=live_ids[:-1]):
            raise ValueError('sorted exact live IDs within range required')
        live_ids=live_ids.astype(np.int64,copy=False)
        ids=self.ids;lo,hi=np.searchsorted(ids,np.array([start,stop],dtype=np.int64));old=ids[lo:hi]
        out=np.zeros((len(live_ids),3))
        if len(old):
            loc=np.searchsorted(live_ids,old)
            if np.any(loc>=len(live_ids)) or not np.array_equal(live_ids[loc],old):
                raise ValueError('nonzero fixed-sample history omitted from live union')
            out[loc]=self.spring_m[lo:hi]
        return out


class FixedPatchPairTrial:
    """Detached trial values; only a loss-computing accepted trial is history."""
    __slots__=('spring_m','force_a_N','moment_a_Nm','moment_b_Nm','normal_energy_J','spring_energy_J','dissipation_J')
    def __init__(self,s,f,ma,mb,en,es,d):
        self.spring_m=s;self.force_a_N=f;self.moment_a_Nm=ma;self.moment_b_Nm=mb
        self.normal_energy_J=en;self.spring_energy_J=es;self.dissipation_J=d


def advance_fixed_patch_pairs(a,b,old_a,old_b,spin_a,spin_b,old_spring,
                              radius_sum_m,reference_weight_m2,
                              normal_density_N_per_m3,tangent_density_N_per_m3,
                              friction_coefficient,*,compute_loss=True):
    """Internal fixed material-pair pressure/friction and common-point wrench.

    Centerline points are metres. Spatial incremental rotations are radians.
    All arrays are owned binary64 rows, with per-pair nonnegative Coulomb
    coefficient and positive stiffness densities/reference area weights.
    Returned force acts on A; B receives its opposite. Rotational moments
    use current common midpoint. Slip uses midpoint lever arms and endpoint
    tangent with declared average spin, so temporal refinement is necessary.
    This is not global equilibrium, hard contact, or event detection.
    """
    def array(v,shape):
        if not isinstance(v,np.ndarray) or np.ma.isMaskedArray(v) or v.dtype!=np.float64 or v.shape!=shape or not np.isfinite(v).all():
            raise ValueError('owned finite binary64 fixed-pair arrays required')
        return v
    if not isinstance(a,np.ndarray) or a.ndim!=2 or a.shape[1]!=3:raise ValueError('pair coordinates require (N,3)')
    n=len(a);sh=(n,3)
    a,b,old_a,old_b,spin_a,spin_b,old_spring=[array(v,sh) for v in (a,b,old_a,old_b,spin_a,spin_b,old_spring)]
    R,w,kn,kt,mu=[array(v,(n,)) for v in (radius_sum_m,reference_weight_m2,normal_density_N_per_m3,tangent_density_N_per_m3,friction_coefficient)]
    if type(compute_loss) is not bool or np.any(R<1e-10) or np.any(R>1.) or np.any(w<1e-24) or np.any(w>1.) or np.any(kn<1e-9) or np.any(kn>1e24) or np.any(kt<1e-9) or np.any(kt>1e24) or np.any(mu<0) or np.any(mu>2.) or np.any((mu>0)&(mu<1e-12)) or max(np.max(np.linalg.norm(spin_a,axis=1),initial=0.),np.max(np.linalg.norm(spin_b,axis=1),initial=0.))>.2:
        raise ValueError('fixed pair physical coefficients or increment outside supported domain')
    d=a-b;od=old_a-old_b;dist=np.linalg.norm(d,axis=1);odist=np.linalg.norm(od,axis=1)
    if np.any(dist<.2*R) or np.any(odist<.2*R) or not np.isfinite([dist,odist]).all():raise ValueError('unresolved pair centerline distance')
    normal=d/dist[:,None];on=od/odist[:,None]
    pen=np.minimum((dist-R)*(dist+R)/(2*R),0.);open_=np.minimum((odist-R)*(odist+R)/(2*R),0.)
    p=-kn*pen*dist/R;op=-kn*open_*odist/R
    cap=mu*p/kt;ocap=mu*op/kt
    if not all(np.isfinite(v).all() for v in (p,op,cap,ocap,kn*w,kt*w)) or np.any((pen<0)&(p<=0)) or np.any((open_<0)&(op<=0)) or np.any((mu>0)&(p>0)&(cap<=0)) or np.any((mu>0)&(op>0)&(ocap<=0)) or np.any((kn*w)<=0) or np.any((kt*w)<=0):raise ValueError('fixed pair pressure/cap scaling unresolved')
    live=(cap>0)|(ocap>0);s=np.zeros_like(old_spring);diss=np.zeros(n)
    if np.any(old_spring[~live]!=0):raise ValueError('nonzero history outside live support')
    if np.any(live):
        da=spin_a[live];db=spin_b[live]
        delta,s0=_corotational_increment(od[live],d[live],da,db,old_spring[live])
        sn,loss=integrate_tangential_friction_path(s0,delta,ocap[live],cap[live],1.,compute_loss=compute_loss)
        s[live]=sn
        if compute_loss:diss[live]=kt[live]*w[live]*loss
    Ft=-(kt*w)[:,None]*s;F=(p*w)[:,None]*normal+Ft
    ma=np.cross(-.5*d,Ft);mb=np.cross(.5*d,-Ft)
    en=.5*kn*w*pen**2;es=.5*kt*w*np.sum(s*s,axis=1)
    if not all(np.isfinite(v).all() for v in (F,ma,mb,en,es,diss,s)) or np.any(s[cap==0]!=0):
        raise ValueError('unresolved fixed-pair trial output')
    return FixedPatchPairTrial(s,F,ma,mb,en,es,diss if compute_loss else None)

