# SPDX-License-Identifier: MIT
"""Private optional CPU derivative of the existing native segment energy."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.linalg import eigh, cho_factor, cho_solve
try:
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import enable_x64
except ModuleNotFoundError as exc:
    if exc.name in ("jax", "jaxlib"):
        raise ImportError("The experimental periodic tangent requires optional JAX and JAXlib.") from exc
    raise

def skew(x):
    a,b,c=x
    return jnp.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])
def exp(v):
    t=jnp.dot(v,v);K=skew(v)
    def small(t):
        return 1-t/6+t*t/120-t**3/5040,.5-t/24+t*t/720-t**3/40320
    def large(t):
        q=jnp.sqrt(t);return jnp.sin(q)/q,(1-jnp.cos(q))/t
    A,B=lax.cond(t<1e-6,small,large,t)
    return jnp.eye(3)+A*K+B*(K@K)
def log(Q):
    v=.5*jnp.array([Q[2,1]-Q[1,2],Q[0,2]-Q[2,0],Q[1,0]-Q[0,1]])
    t=jnp.dot(v,v)
    factor=lax.cond(t<1e-6,lambda t:1+t/6+3*t*t/40+5*t**3/112,
                    lambda t:jnp.arcsin(jnp.sqrt(t))/jnp.sqrt(t),t)
    return factor*v
def inv_J(v):
    t=jnp.dot(v,v);K=skew(v)
    coeff=lax.cond(t<1e-6,lambda t:1/12+t/720+t*t/30240+t**3/1209600,
                    lambda t:(1-.5*jnp.sqrt(t)/jnp.tan(.5*jnp.sqrt(t)))/t,t)
    return jnp.eye(3)-.5*K+coeff*(K@K)

def energy(w,a,b,R,S,ell,section,L):
    v=w.reshape(2,6)
    x=a+L*v[0,:3];y=b+L*v[1,:3]
    Q=exp(v[0,3:])@R;T=exp(v[1,3:])@S
    rot=log(Q.T@T);d=inv_J(rot)@(Q.T@(y-x))
    q=jnp.concatenate([d-jnp.array([ell,0.,0.]),rot])
    return .5*jnp.dot(section,q*q)/ell

one=jax.value_and_grad(energy)
Hessian=jax.hessian(energy)
batch=jax.jit(jax.vmap(lambda a,b,R,S,ell,section,L:
    (*one(jnp.zeros(12),a,b,R,S,ell,section,L),Hessian(jnp.zeros(12),a,b,R,S,ell,section,L))))

def _require_finite(*values):
    if not all(np.isfinite(v).all() for v in values):
        raise ValueError("unrepresentable periodic tangent diagnostic")


def _norm(value):
    """Euclidean/Frobenius norm without intermediate squaring overflow."""
    scale=float(np.max(abs(value),initial=0.))
    _require_finite(scale)
    if scale == 0.:
        return 0.
    value=float(np.linalg.norm(value/scale))*scale
    _require_finite(value)
    return value


def forward_tangent(graph, result):
    # A floating-point exception in scale reconstruction or Schur diagnostics
    # is a numerical rejection, never a false pass through a comparison.
    try:
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            return _forward_tangent(graph,result)
    except FloatingPointError as exc:
        raise ValueError("unrepresentable periodic tangent diagnostic") from exc


def _forward_tangent(graph, result):
    data, L, energy_ref = result["_tangent_data"]
    vol = result["reference_volume_m3"]
    _require_finite(L,energy_ref,vol)
    if min(L,energy_ref,vol)<=0:
        raise ValueError("invalid periodic tangent SI scales")
    node = {k:i for i,k in enumerate(sorted(graph.nodes))}
    count = len(node)
    args = [[] for _ in range(7)]
    maps=[]; lifts=[]
    for eid, (xyz, Q, _, _) in result["edge_station_pose_by_id"].items():
        ell, coeff, jump = data[eid]
        edge = graph.edges[eid]
        n = len(ell)
        ix=[node[edge.node_i], *range(count,count+n-1), node[edge.node_j]]
        count += n-1
        for k in range(n):
            # The trace-positive principal logarithm is resolved throughout
            # this bounded neighborhood; no arbitrary periodic branch choice.
            if Rotation.from_matrix(Q[k].T@Q[k+1]).magnitude()>.5:
                raise ValueError("periodic tangent outside the resolved segment log domain")
            arg=(xyz[k]/L, xyz[k+1]/L, Q[k], Q[k+1], ell[k], coeff, 1.)
            for values,v in zip(args,arg):values.append(v)
            maps.append(np.r_[6*ix[k]+np.arange(6),6*ix[k+1]+np.arange(6)])
            B=np.zeros((12,9))
            if k==n-1:
                for c in range(3):B[6+c,3*c:3*c+3]=jump
            lifts.append(B)
    with enable_x64(), jax.default_device(jax.devices("cpu")[0]):
        u,g,h=[np.asarray(v) for v in batch(*map(np.asarray,args))]
    if any(v.dtype!=np.float64 or not np.isfinite(v).all() for v in (u,g,h)):
        raise ValueError("periodic tangent requires finite float64 derivatives")
    H=np.zeros((6*count,6*count));K=np.zeros((6*count,9));D=np.zeros((9,9))
    G=np.zeros(6*count); gabs=np.zeros_like(G);p=np.zeros(9);pabs=np.zeros(9)
    for ix,B,hh,gg in zip(maps,lifts,h,g):
        np.add.at(H,np.ix_(ix,ix),hh)
        np.add.at(G,ix,gg);np.add.at(gabs,ix,abs(gg))
        np.add.at(K,ix,hh@B)
        D+=B.T@hh@B
        p+=B.T@gg;pabs+=abs(B.T@gg)
    # Anchor translation, not rotation. The native gauge uses stable
    # minimum node ID; any image difference is a global F-dependent translation.
    H,K,G,gabs=H[3:,3:],K[3:],G[3:],gabs[3:]
    _require_finite(H,K,D,G,gabs,p,pabs)
    if np.any(H.diagonal()<=0):
        raise ValueError("periodic tangent needs a positive micro Hessian")
    eps=np.finfo(float).eps
    dx=1/np.sqrt(H.diagonal())
    scaled=dx[:,None]*H*dx
    scaleH=_norm(scaled)
    if _norm(scaled-scaled.T)>2e-10*scaleH:
        raise ValueError("the periodic micro Hessian is not symmetric")
    scaled=.5*(scaled+scaled.T)
    # Compare the physical equilibrium and macro Piola/energy to the exact
    # native endpoint before accepting the condensed Hessian.
    h0=np.sqrt(np.max(H.diagonal()))
    gradient,gradient_scale=np.max(abs(dx*G)),np.max(abs(dx*gabs))
    gradient_limit=5e-7*gradient_scale+256*eps*h0
    _require_finite(gradient,gradient_limit)
    if gradient>gradient_limit:
        raise ValueError("native endpoint is not stationary for the differentiated energy")
    native_p=result["first_piola_Pa"].ravel()*vol/energy_ref
    piola_limit=5e-7*_norm(pabs)+256*eps*np.sqrt(np.max(abs(D)))*h0
    _require_finite(native_p,piola_limit)
    if _norm(p-native_p)>piola_limit:
        raise ValueError("periodic tangent Piola gradient disagrees with native reaction")
    native_energy=result["strain_energy_J"]/energy_ref
    derivative_energy=float(u.sum())
    energy_limit=5e-7*max(native_energy,abs(derivative_energy))+1024*eps**2*h0*h0
    _require_finite(native_energy,derivative_energy,energy_limit)
    if abs(derivative_energy-native_energy)>energy_limit:
        raise ValueError("periodic tangent energy disagrees with native energy")
    # Resolve the positive spectrum relative to roundoff. Never regularize,
    # silently discard mechanisms, or impose a positive *macro* Hessian.
    lo,hi=eigh(scaled,subset_by_index=[0,0],eigvals_only=True)[0],eigh(
        scaled,subset_by_index=[len(scaled)-1,len(scaled)-1],eigvals_only=True)[0]
    lower=lo-128*eps*len(scaled)*hi
    if not (np.isfinite(lower) and lower>0):
        raise ValueError("negative or unresolved periodic micro mode")
    Y=dx[:,None]*K
    X=cho_solve(cho_factor(scaled,lower=True),Y)
    HX=scaled@X
    R=HX-Y
    _require_finite(X,HX,Y,R)
    residual=_norm(R)
    residual_limit=1e-9*_norm(HX)+1e-9*_norm(Y)
    _require_finite(residual_limit)
    if residual>residual_limit:
        raise ValueError("periodic tangent micro solve is not in equilibrium")
    # Evaluate the reduced energy on the computed micro response (Ritz form).
    # In exact arithmetic its error relative to the Schur complement is
    # R.T @ inv(scaled) @ R, hence at most ||R||²/lambda_min. Bound the
    # roundoff in the large canceling terms separately.
    mixed=Y.T@X
    elastic=X.T@HX
    T=D-mixed-mixed.T+elastic
    size=_norm(T)
    if size<=0:
        raise ValueError("unresolved periodic condensed tangent")
    error=(residual/np.sqrt(lower))*residual/np.sqrt(lower)
    error+=128*eps*_norm(D)+256*eps*_norm(mixed)+128*eps*_norm(elastic)
    _require_finite(error)
    if error>2e-5*size or _norm(T-T.T)>2e-8*size:
        raise ValueError("periodic tangent condensation lost numeric resolution")
    out=.5*(T+T.T)*(energy_ref/vol)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite SI periodic tangent")
    return out
