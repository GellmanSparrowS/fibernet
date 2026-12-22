"""Private smooth-reference and continuous SE(3) geometry for the native frame."""
from functools import lru_cache
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss

@lru_cache(None)
def gauss(n):
    return leggauss(n)

def sampled_reference(points, subdivisions):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<2 or not np.isfinite(points).all():
        raise ValueError("invalid curve sample coordinates")
    rel=points-points[0]
    chord=np.linalg.norm(np.diff(rel,axis=0),axis=1)
    if np.min(chord)<=1e-12*max(chord):raise ValueError("coincident or unresolved sample point")
    s=np.r_[0.,np.cumsum(chord)]
    s=s/s[-1]
    knots=np.concatenate([np.linspace(a,b,subdivisions+1)[:-1] for a,b in zip(s[:-1],s[1:])]+[[s[-1]]])
    if len(points)==2:
        xyz=rel[0]+knots[:,None]*(rel[-1]-rel[0])
        tangents=np.broadcast_to((rel[-1]-rel[0])/chord[0],xyz.shape).copy()
        lengths=np.diff(knots)*chord[0]
    else:
        spl=CubicSpline(s,rel,axis=0)
        xyz=spl(knots)
        speed=np.linalg.norm(spl(knots,1),axis=1)
        if not np.isfinite(speed).all() or speed.min()<1e-8*max(chord.sum(),speed.max()):
            raise ValueError("curve spline has unresolved tangent")
        tangents=spl(knots,1)/speed[:,None]
        lengths=[]
        for a,b in zip(knots[:-1],knots[1:]):
            estimates=[]
            for n in (16,32):
                x,w=gauss(n);v=np.linalg.norm(spl((a+b)/2+(b-a)*x/2,1),axis=1)
                if np.min(v)<1e-8*max(chord.sum(),speed.max()):raise ValueError("curve spline has unresolved speed")
                estimates.append(float((b-a)/2*(w@v)))
            if abs(estimates[1]-estimates[0])>1e-9*estimates[1]:
                raise ValueError("curve arc length quadrature unresolved")
            lengths.append(estimates[1])
        lengths=np.asarray(lengths)
    # Rotation-minimizing discrete transport at sampled tangents, plus constant
    # twist gauge selected only to keep the native XYZ coordinate charts regular.
    t=tangents[0];axis=np.eye(3)[int(np.argmin(abs(t)))]
    y=axis-t*(axis@t);y/=np.linalg.norm(y)
    frames=[np.column_stack((t,y,np.cross(t,y)))]
    for a,b in zip(tangents[:-1],tangents[1:]):
        cross=np.cross(a,b);d=float(np.clip(a@b,-1,1));sin=np.linalg.norm(cross)
        if d<-.97:raise ValueError("too large tangent turn; refine the curve")
        rot=np.eye(3) if sin<=1e-14 else Rotation.from_rotvec(cross/sin*np.arctan2(sin,d)).as_matrix()
        yy=rot@frames[-1][:,1];yy-=b*(b@yy);yy/=np.linalg.norm(yy)
        frames.append(np.column_stack((b,yy,np.cross(b,yy))))
    frames=np.asarray(frames)
    best=None
    for phi in np.arange(32)*2*np.pi/32:
        twist=Rotation.from_rotvec(np.array([phi,0.,0.])).as_matrix()
        candidate=frames@twist
        score=float(np.max(abs(candidate[:,0,2])))
        if best is None or score<best[0]:best=(score,candidate)
    if best[0]>=np.sin(1.3):raise ValueError("reference curve near native rotation singularity")
    frames=best[1]
    angles=Rotation.from_matrix(frames).as_euler("XYZ")
    return xyz+points[0],frames,angles,lengths

def left_jacobian(v):
    theta=np.linalg.norm(v);x,y,z=v
    K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    if theta<1e-4:
        a=.5-theta**2/24+theta**4/720
        b=1/6-theta**2/120+theta**4/5040
    else:
        a=(1-np.cos(theta))/theta**2
        b=(theta-np.sin(theta))/theta**3
    return np.eye(3)+a*K+b*(K@K)

def geometry_quality(points,sub,stations=9):
    points=np.asarray(points,float);origin=points[0].copy();rel=points-origin
    chord=np.linalg.norm(np.diff(rel,axis=0),axis=1)
    xyz,R,angles,L=sampled_reference(rel,sub)
    if len(points)==2:
        expected=np.array([[a+(b-a)*f for f in np.linspace(0.,1.,stations)]
                          for a,b in zip(xyz[:-1],xyz[1:])])
        return dict(positions=xyz+origin,local_positions=xyz,frames=R,angles=angles,lengths=L,target=expected,predicted=expected.copy(),
                    max_deviation_m=0.,max_relative_arclength_error=0.,minimum_speed=float(chord[0]))
    s=np.r_[0.,np.cumsum(chord)];s/=s[-1]
    spline=CubicSpline(s,rel,axis=0)
    # Evaluate speed at endpoints and real stationary roots of its squared quartic.
    # This is a floating diagnostic, not formal root isolation.
    speeds=[]
    for k,h in enumerate(np.diff(s)):
        v=np.array([spline.c[2,k],2*h*spline.c[1,k],3*h*h*spline.c[0,k]])
        squared=sum((np.convolve(v[:,j],v[:,j]) for j in range(3)),np.zeros(5))
        roots=np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(squared))
        candidate=[0.,1.]+[float(a.real) for a in roots if abs(a.imag)<1e-9 and 0<a.real<1]
        speeds.extend(float(np.linalg.norm(v[0]+t*v[1]+t*t*v[2])) for t in candidate)
    if min(speeds)<1e-8*max(chord.sum(),max(speeds)):raise ValueError("spline has near-zero speed")
    knots=np.concatenate([np.linspace(a,b,sub+1)[:-1] for a,b in zip(s[:-1],s[1:])]+[[s[-1]]])
    x,w=gauss(32)
    def arc(a,b):
        v=np.linalg.norm(spline((a+b)/2+(b-a)*x/2,1),axis=1)
        return float((b-a)/2*(w@v))
    target=[];predicted=[];arc_err=[]
    for i,(a,b,ell) in enumerate(zip(knots[:-1],knots[1:],L)):
        theta=Rotation.from_matrix(R[i].T@R[i+1]).as_rotvec()
        screw=np.linalg.solve(left_jacobian(theta),R[i].T@(xyz[i+1]-xyz[i]))
        arc_err.append(abs(np.linalg.norm(screw)/ell-1))
        f=np.linspace(0.,1.,stations)
        tt=[a if z==0 else b if z==1 else brentq(lambda t:arc(a,t)-z*ell,a,b,xtol=5e-15) for z in f]
        target.append(spline(tt))
        predicted.append(np.array([xyz[i]+R[i]@(left_jacobian(z*theta)@(z*screw)) for z in f]))
    target=np.array(target);predicted=np.array(predicted)
    return dict(positions=xyz+origin,local_positions=xyz,frames=R,angles=angles,lengths=L,target=target,predicted=predicted,
                max_deviation_m=float(np.max(np.linalg.norm(predicted-target,axis=2))),
                max_relative_arclength_error=max(arc_err),minimum_speed=min(speeds))

def curvature_bound(spline,a,b,depth=0):
    # Quadratic Bézier controls of derivative. Every derivative belongs
    # to the convex hull, hence min projection bounds its magnitude.
    va,vm,vb=spline(np.array([a,(a+b)/2,b]),1)
    speed=float(np.linalg.norm(vm))
    controls=np.array([va,2*vm-.5*(va+vb),vb])
    lower=float(np.min(controls@(vm/speed))) if speed>0 else 0.
    scale=float(np.max(np.linalg.norm(controls,axis=1)))
    if lower<=.05*scale:
        if depth>=12:raise ValueError("cannot bound reference tangent")
        mid=(a+b)/2
        return max(curvature_bound(spline,a,mid,depth+1),curvature_bound(spline,mid,b,depth+1))
    # Projection of acceleration perpendicular to unit tangent is <= norm.
    # acceleration is affine, maximum norm at one endpoint.
    return float(np.max(np.linalg.norm(spline([a,b],2),axis=1)))/lower**2

def reference_bound(points,sub,stations=9):
    if type(stations) is not int or stations<2:raise ValueError("at least two stations")
    q=geometry_quality(points,sub,stations)
    points=np.asarray(points,float)
    if len(points)==2:
        return dict(**q,interpolation_bound_m=0.,segment_bounds_m=np.zeros(len(q["lengths"])))
    rel=points-points[0];chord=np.linalg.norm(np.diff(rel,axis=0),axis=1)
    s=np.r_[0.,np.cumsum(chord)];s/=s[-1]
    spline=CubicSpline(s,rel,axis=0)
    knots=np.concatenate([np.linspace(a,b,sub+1)[:-1] for a,b in zip(s[:-1],s[1:])]+[[s[-1]]])
    R=q['frames'];xyz=q['local_positions'];L=q['lengths']
    errs=np.max(np.linalg.norm(q['predicted']-q['target'],axis=2),axis=1)
    bounds=[]
    for i,(a,b,ell) in enumerate(zip(knots[:-1],knots[1:],L)):
        k=curvature_bound(spline,a,b)
        theta=Rotation.from_matrix(R[i].T@R[i+1]).as_rotvec()
        screw=np.linalg.solve(left_jacobian(theta),R[i].T@(xyz[i+1]-xyz[i]))
        second=ell**2*k+np.linalg.norm(theta)*np.linalg.norm(screw)
        # Error vector e(f), second derivative bounded by sum. Linear
        # interpolation of e(f) has magnitude <= largest sampled norm.
        # ||e-Lin[e]|| <= M*h^2/8 in Euclidean norm by Green's kernel.
        bounds.append(float(errs[i]+second/(8*(stations-1)**2)))
    return dict(**q,interpolation_bound_m=max(bounds),segment_bounds_m=np.array(bounds))

def select_reference_bounded(points,initial_sub,spatial_tolerance_m,arclength_relative_tolerance=1e-3,max_sub=16):
    """Use both continuous interpolation estimate and arc-length mismatch."""
    if not np.isfinite(spatial_tolerance_m) or spatial_tolerance_m<=0 or not np.isfinite(arclength_relative_tolerance) or arclength_relative_tolerance<=0:
        raise ValueError("positive spatial and relative tolerances required")
    if type(initial_sub) is not int or not 1<=initial_sub<=max_sub:raise ValueError("invalid initial subdivision")
    sub=initial_sub;attempts=[]
    while sub<=max_sub:
        for stations in (9,17,33):
            try:q=reference_bound(points,sub,stations)
            except ValueError as exc:
                if str(exc) not in ("curve arc length quadrature unresolved","too large tangent turn; refine the curve","cannot bound reference tangent"):raise
                attempts.append((sub,stations,str(exc)));break
            sampled=q["max_deviation_m"];upper=q["interpolation_bound_m"];arc=q["max_relative_arclength_error"]
            attempts.append((sub,stations,sampled,upper,arc))
            if upper<=spatial_tolerance_m and arc<=arclength_relative_tolerance:return q,sub,attempts
            if sampled>spatial_tolerance_m or arc>arclength_relative_tolerance:break
        if sub==max_sub:break
        sub=min(max_sub,2*sub)
    raise ValueError("reference geometry approximation unresolved within subdivision budget: "+str(attempts))

def current_station_geometry(m,chain,output,Lr):
    """Read one native pose snapshot and obtain its continuous segment arcs."""
    xyz=np.array([m.GetNodeOutput(n,output.Position) for n in chain])
    rot=np.array([m.GetNodeOutput(n,output.RotationMatrix).reshape(3,3) for n in chain])
    if not np.isfinite(xyz).all() or not np.isfinite(rot).all() or np.any(
        np.linalg.norm(np.swapaxes(rot,1,2)@rot-np.eye(3),axis=(1,2))>1e-10
    ) or np.any(abs(np.linalg.det(rot)-1)>1e-10):
        raise ValueError("invalid native station position or director matrix")
    lengths=[]
    for p,q,R,S in zip(xyz[:-1],xyz[1:],rot[:-1],rot[1:]):
        w=Rotation.from_matrix(R.T@S).as_rotvec()
        if np.linalg.norm(w)>np.pi-1e-6:
            raise ValueError("native SE3 element rotation near logarithm ambiguity")
        v=np.linalg.solve(left_jacobian(w),R.T@((q-p)*Lr))
        lengths.append(float(np.linalg.norm(v)))
    lengths=np.asarray(lengths)
    if np.any(lengths<=0) or not np.isfinite(lengths).all():raise ValueError("invalid native segment arclength")
    return xyz*Lr,rot,lengths


def current_segment_lengths(m,chain,output,Lr):
    xyz,_,lengths=current_station_geometry(m,chain,output,Lr)
    return xyz[-1]-xyz[0],lengths
