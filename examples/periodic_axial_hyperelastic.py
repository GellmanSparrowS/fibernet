"""Finite-compressibility axial networks: a synthetic, tensile-only example.

The rod assumes homogeneous free lateral contraction for a compressible
Neo-Hookean or Gent energy, not a beam or a continuum Tet4 solve. A scalar
stationary volume ratio is eliminated at every bar; Young's modulus
controls the rest tangent and Poisson's ratio controls finite bulk response.
The finite-compressibility response at nu=.499 is a reduced-model result,
not a native tetrahedral result. Geometry is a bounded, periodic 3D axial
truss; no bending, contact, compression or buckling is modeled. This is an
executable research example, not a new FiberNet solver interface.
"""
from dataclasses import dataclass
from fractions import Fraction
from collections.abc import Mapping
from numbers import Integral, Real
from itertools import product
import numpy as np
from scipy.sparse import csr_matrix,eye,kron
from scipy.linalg import solve
from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import homogenize_periodic_truss
from fibernet.units import LENGTH_FACTORS

KINDS = frozenset(('gent','NH','finite_gent','finite_NH'))

def _integer(x):
    return isinstance(x,Integral) and not isinstance(x,(bool,np.bool_))

def _real(x):
    if not isinstance(x,Real) or isinstance(x,(bool,np.bool_)):
        return False
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError,ValueError,OverflowError):
        return False


def _finite_array(x,label):
    message=f'{label} must contain finite real inputs'
    remaining=4096

    def inspect(value,depth=0):
        nonlocal remaining
        remaining-=1
        if remaining<0 or depth>6 or np.ma.isMaskedArray(value):
            raise ValueError(message)
        if isinstance(value,(list,tuple)):
            for child in value:
                inspect(child,depth+1)
        elif isinstance(value,np.ndarray):
            remaining-=value.size
            # Object-array elements must be scalar. In particular, an array
            # stored inside an object-array cell cannot be coerced to a scalar.
            if remaining<0 or not all(_real(child) for child in value.flat):
                raise ValueError(message)
        elif not _real(value):
            raise ValueError(message)

    inspect(x)
    a=np.asarray(x,dtype=object)
    if not a.size or not all(_real(v) for v in a.flat):
        raise ValueError(message)
    return a.astype(float)


def _matrix(x,label):
    a=_finite_array(x,label)
    if a.shape!=(3,3):
        raise ValueError(f'{label} must contain finite real inputs')
    return a



def free_lateral_batch(lam,E,nu,jm=None,margin=1e-8):
    lam,E,nu=np.broadcast_arrays(_finite_array(lam,'stretch'),_finite_array(E,'E'),_finite_array(nu,'nu'))
    if not _real(margin):raise ValueError('margin must be a finite real scalar')
    margin=float(margin)
    finite=lambda *a:all(np.isfinite(x).all() for x in a)
    if (not finite(lam,E,nu,margin) or np.any((lam<.8)|(lam>1.6)|(E<=0.)|(nu<=-.5)|(nu>=.4999))
            or not 0<margin<.01):
        raise ValueError('bounded free-lateral material or stretch domain')
    inv=np.zeros_like(lam)
    if jm is not None:
        jm=np.broadcast_to(_finite_array(jm,"Gent Jm"),lam.shape)
        if not finite(jm) or np.any(jm<=0):raise ValueError('positive finite Gent Jm required')
        inv=1/jm
    mu=E/(2*(1+nu));K=E/(3*(1-2*nu)); ly=np.log(lam)
    def parts(y):
        a0=np.expm1(ly-y/3)
        r=1+a0; a=r*r;c=1/r
        q=a0*a0*(r+2)/r
        return np.exp(y),np.expm1(y),a,c,a0*(r+1+c),q,1-inv*q
    def grad(y):
        J,j,a,c,D,q,z=parts(y)
        if np.any(z<=0):raise ValueError('unresolved Gent locking bracket')
        G=K*J*j-mu*D/(3*z)
        Gy=K*J*(2*J-1)+mu*(2*a+c)/(9*z)+2*mu*D*D*inv/(9*z*z)
        return G,Gy
    yiso=3*ly; bound=np.zeros_like(lam)
    locked=parts(bound)[-1] <= 2*margin
    if np.any(locked):
        # Use t from unrelaxed J=1 toward exact isochoric isotropy z=1.
        lo=np.zeros_like(lam);hi=np.ones_like(lam)
        for _ in range(52):
            mid=(lo+hi)/2;bad=parts(mid*yiso)[-1] < 2*margin
            lo=np.where(locked&bad,mid,lo)
            hi=np.where(locked&~bad,mid,hi)
        bound=np.where(locked,hi*yiso,bound)
    lo=np.minimum(yiso,bound);hi=np.maximum(yiso,bound)
    if np.any(grad(lo)[0]>5e-15*E) or np.any(grad(hi)[0]<-5e-15*E):
        raise ValueError('unresolved free-lateral stationary root within locking margin')
    y=(lo+hi)/2
    for k in range(70):
        G,Gy=grad(y)
        if not finite(G,Gy) or np.any(Gy<=0):raise ValueError('unresolved lateral local minimum')
        # Constitutive round-off bound: material-scale evaluation plus
        # propagation through the represented log-volume root.
        roundoff=64*np.finfo(float).eps*(E+Gy*abs(y))
        active=abs(G)>roundoff
        if not np.any(active):break
        lo=np.where(active&(G<0.),y,lo);hi=np.where(active&(G>=0.),y,hi)
        yn=y-G/Gy
        y=np.where(active,np.where((yn>lo)&(yn<hi),yn,(lo+hi)/2),y)
    else:raise ValueError('free-lateral batch root did not converge')
    J,j,a,c,D,q,z=parts(y)
    if np.any(z<margin):raise ValueError('unresolved Gent locking margin')
    W=(.5*mu*q if jm is None else -.5*mu*jm*np.log1p(-q/jm))+.5*K*j*j
    P=mu*D/(lam*z)
    Gly=-mu/(3*lam)*((2*a+c)/z+2*D*D*inv/(z*z))
    Pl=mu/(lam*lam)*((a+2*c)/z+2*D*D*inv/(z*z))
    T=Pl-Gly*Gly/Gy
    if not finite(W,P,T,J,G) or np.any(T<=0.):raise ValueError('nonpositive or unresolved relaxed axial tangent')
    return W,P,T,J,z,G


def law(lam,mu,jm,kind='gent',nu=None):
    if not isinstance(kind,str) or kind not in KINDS:raise ValueError('unknown axial material law')
    if kind in ('finite_gent','finite_NH'):
        return free_lateral_batch(lam,3*mu,nu,jm if kind=='finite_gent' else None)[:3]
    if np.any(lam<=0.) or not np.isfinite(lam).all():raise ValueError('invalid stretch')
    x=lam-1.
    z=x*x*(lam+2)/lam
    w=x*(1+1/lam+1/lam**2)
    if kind=='NH':return .5*mu*z,mu*w,mu*(1+2/lam**3)
    r=1-z/jm
    if np.any(r<=1e-8) or not np.isfinite(r).all():raise ValueError('Gent locking margin unresolved')
    return -.5*mu*jm*np.log1p(-z/jm),mu*w/r,mu*((1+2/lam**3)/r+2*w*w/(jm*r*r))

@dataclass
class Network:
    graph: object
    box: np.ndarray
    shift: dict
    jm: dict
    unit: str='m'
    def __post_init__(self):
        # Exact represented SI geometry is shared as a convention with linear truss.
        if not isinstance(self.graph,StructureGraph) or self.graph.dimension!=3:
            raise ValueError('expected a 3D StructureGraph')
        if not isinstance(self.unit,str) or self.unit not in LENGTH_FACTORS:
            raise ValueError('explicit known length unit required')
        self.ids=tuple(sorted(self.graph.edges));ids=self.ids
        if not isinstance(self.shift,Mapping) or not isinstance(self.jm,Mapping):
            raise ValueError('expected stable edge-ID mappings')
        if (not all(_integer(k) and k in self.graph.edges for m in (self.shift,self.jm) for k in m)
                or set(self.jm)!=set(ids) or not all(_real(x) and 0<x<=1000 for x in self.jm.values())):
            raise ValueError('invalid image or Gent Jm stable-ID mapping')
        if np.ma.isMaskedArray(self.box):
            raise ValueError('invalid periodic box')
        box=np.asarray(self.box,dtype=object)
        if box.shape!=(3,) or not all(_real(x) for x in box):
            raise ValueError('invalid periodic box')
        self.box=box.astype(float)
        scale=LENGTH_FACTORS[self.unit]
        if np.any((self.box*scale<1e-12)|(self.box*scale>1e6)):
            raise ValueError('invalid periodic box SI dimensions')
        nodes=tuple(sorted(self.graph.nodes));ix={k:i for i,k in enumerate(nodes)}
        n=len(nodes);m=len(ids)
        if n<2 or m<1 or m>64 or 3*n>192:raise ValueError('bounded straight 3D reference')
        scale=LENGTH_FACTORS[self.unit]; self.v=float(np.prod(np.asarray(self.box)*scale))
        rows=[];cols=[];signs=[];d=[];a=[];mu=[];nu=[];j=[]
        for k,eid in enumerate(ids):
            e=self.graph.edges[eid]
            if e.internal_points is not None and np.size(e.internal_points):raise ValueError('expect straight bars')
            u,w=e.node_i,e.node_j;raw=self.shift.get(eid,(0,0,0))
            if (np.ma.isMaskedArray(raw) or not isinstance(raw,(list,tuple,np.ndarray)) or np.ndim(raw)!=1
                    or len(raw)!=3 or not all(_integer(z) and abs(int(z))<=16 for z in raw)):
                raise ValueError('invalid bounded integer image shift')
            arc=tuple(map(int,raw))
            p,q=(self.graph.nodes[x].position for x in (u,w))
            if any(len(x)!=3 or not all(_real(r) for r in x) for x in (p,q)):
                raise ValueError('invalid node position')
            mat=e.material
            if (not isinstance(mat,Material) or mat.is_anisotropic or not _real(mat.youngs_modulus)
                    or not 0<mat.youngs_modulus<=1e13 or not _real(mat.poissons_ratio)
                    or not -.5<mat.poissons_ratio<.4999
                    or not _real(e.radius) or not 0<e.radius*scale<=1e6):
                raise ValueError('invalid isotropic material or circular section')
            d.append([scale*float(Fraction(float(q[l]))-Fraction(float(p[l]))+
                     Fraction(float(self.box[l]))*arc[l]) for l in range(3)])
            a.append(np.pi*(e.radius*scale)**2);mu.append(mat.youngs_modulus/3);nu.append(mat.poissons_ratio)
            j.append(self.jm[eid]);rows.extend([k,k]);cols.extend([ix[u],ix[w]]);signs.extend([-1.,1.])
        self.d=np.asarray(d);self.L=np.linalg.norm(d,axis=1)
        self.nu=np.asarray(nu)
        self.a,self.mu,self.J=np.asarray(a),np.asarray(mu),np.asarray(j)
        if (not np.isfinite([*self.d.ravel(),*self.a,*self.mu,*self.J,self.v]).all()
            or min(self.L)<1e-12 or max(self.L)>1e6 or min(self.a)<=0 or min(self.J)<=0 or min(self.mu)<=0 or self.v<=0):
            raise ValueError('invalid geometry or material data')
        b=csr_matrix((signs,(rows,cols)),shape=(m,n))
        self.B=kron(b[:,1:],eye(3),format='csr')
        self.T=self.B.toarray().reshape(m,3,3*(n-1))
        self.EA={k:float(a*3*mu) for k,a,mu in zip(ids,self.a,self.mu)}
        linear=homogenize_periodic_truss(self.graph,self.box,self.EA,self.shift,length_unit=self.unit)
        if linear.compatibility_rank!=self.B.shape[1]:
            raise ValueError('rank-deficient reference micro geometry')
    def _axial_response(self, stretch, kind):
        return law(stretch,self.mu,self.J,kind,self.nu)

    def state(self,F,u,kind):
        F=_matrix(F,'F')
        if not np.isfinite(np.linalg.det(F)) or np.linalg.det(F)<=0:
            raise ValueError('invalid F')
        u=_finite_array(u,"micromotion")
        if u.shape!=(self.B.shape[1],):
            raise ValueError('invalid micromotion')
        x=self.d@F.T+(self.B@u).reshape(-1,3)
        l=np.linalg.norm(x,axis=1);lam=l/self.L
        if np.any(lam<=1e-12):raise ValueError('unresolved bar collapse')
        e=x/l[:,None]
        W,wp,wpp=self._axial_response(lam,kind)
        f=self.a[:,None]*wp[:,None]*e
        ee=e[:,:,None]*e[:,None,:]
        k=self.a[:,None,None]*(wpp[:,None,None]/self.L[:,None,None]*ee+
            wp[:,None,None]/l[:,None,None]*(np.eye(3)-ee))
        gg=self.B.T@f.ravel()
        h=np.einsum('mip,mij,mjq->pq',self.T,k,self.T,optimize=True)
        U=np.dot(self.a*self.L,W);P=f.T@self.d/self.v
        if not (np.isfinite(U) and all(np.isfinite(x).all() for x in (P,gg,h,lam,f,k))):
            raise ValueError('nonfinite axial equilibrium evaluation')
        return U,P,gg,h,lam,f,k
    def equilibrate(self,F,kind='gent',nstep=12):
        if not _integer(nstep) or not 1<=nstep<=120:
            raise ValueError('positive bounded integer nstep required')
        if not isinstance(kind,str) or kind not in KINDS:
            raise ValueError('unknown axial material law')
        F=_matrix(F,'F')
        u=np.zeros(self.B.shape[1]); energy=[]; force_scale=float(np.max(self.a*self.mu))
        for t in np.linspace(0.,1.,nstep+1):
            Ft=np.eye(3)+t*(F-np.eye(3))
            for k in range(45):
                U,P,g,H,lam,f,K=self.state(Ft,u,kind)
                if np.linalg.norm(g,np.inf)<=6e-13*force_scale: break
                v=np.linalg.eigvalsh(H)
                if not np.isfinite(v).all() or v[0]<=1e-10*v[-1]:raise ValueError('negative or unresolved micro mode')
                du=solve(H,-g,assume_a='pos')
                for h in .5**np.arange(30):
                    try:trial=self.state(Ft,u+h*du,kind)
                    except ValueError:continue
                    if trial[0]<=U+(1e-4*h)*(g@du) or np.linalg.norm(trial[2])<.3*np.linalg.norm(g):
                        u+=h*du;break
                else:raise ValueError('line search did not resolve')
            else:raise ValueError('Newton iteration budget')
            if np.min(lam)<1-1e-11:raise ValueError('accepted step leaves tensile-only pilot domain')
            if np.min(np.linalg.eigvalsh(H))<=1e-10*np.max(np.linalg.eigvalsh(H)):
                raise ValueError('negative or unresolved equilibrium mode')
            energy.append(U)
        f_scale=max(np.linalg.norm(f,np.inf),np.finfo(float).eps*force_scale)
        if np.linalg.norm(g,np.inf)>1e-7*f_scale and np.linalg.norm(g,np.inf)>3e-15*force_scale:
            raise ValueError('physical equilibrium unresolved')
        return u,self.state(F,u,kind),np.asarray(energy)
    def directional_tangent(self,F,u,D,kind):
        _,_,_,H,_,_,k=self.state(F,u,kind)
        D=_matrix(D,"macro increment")
        dx=self.d@D.T
        df=np.einsum('mij,mj->mi',k,dx)
        du=solve(H,-(self.B.T@df.ravel()),assume_a='pos')
        return np.einsum('mij,mj->mi',k,dx+(self.B@du).reshape(-1,3)).T@self.d/self.v

def frame(variant='base',unit='m',reverse=False,rebase=False,nu_layout=None,jm_first=None):
    L=.004
    pos=np.array([[0.,0.,0.],[.5,.5,.5],[0.,.5,.5]])*L
    k=np.array([[1,2,0],[-1,0,1],[1,-1,-1]],int) if rebase else np.zeros((3,3),int)
    base=2**54+73; ed=[]; sh={}; jm={}
    unit_scale=LENGTH_FACTORS[unit]
    for pair,(a,b) in enumerate(((0,1),(0,2),(1,2))):
        raw=(pos[b]-pos[a])/L
        se=tuple(map(np.asarray,product(*[(0,-1) if z==.5 else ((0,1) if z==-.5 else (0,)) for z in raw])))
        for j,img in enumerate(se):
            # Assign both values among equal-length, equal-radius diametrical
            # body diagonals; swap the assignment without changing inventory.
            flag=bool(j%2) if variant=='base' else bool((j//2)%2)
            J=(jm_first if jm_first is not None else (.45 if flag else 2.)) if pair==0 else 1.2
            eid=base+100+len(ed);u,v=a,b
            if reverse:u,v=v,u;img=-img
            img=img+k[u]-k[v];sh[eid]=tuple(img);jm[eid]=J
            vnu=.49 if nu_layout is None else (nu_layout(pair,j) if callable(nu_layout) else nu_layout)
            mat=Material(youngs_modulus=45e6*(1+.12*pair),poissons_ratio=vnu)
            ed.append(dict(id=eid,node_i=base+u,node_j=base+v,radius=(42e-6/(1+.12*pair))/unit_scale,material=mat.to_dict()))
    nd=[dict(id=base+j,position=(x/unit_scale).tolist()) for j,x in enumerate(pos+k*L)]
    if reverse:ed.reverse();nd.reverse()
    return Network(StructureGraph.from_dict(dict(dimension=3,nodes=nd,edges=ed)),np.full(3,L/unit_scale),sh,jm,unit)


MIXED_MODE = np.array([[1.,.2,.08],[.2,.72,.04],[.08,.04,.53]])


def material_layouts():
    """Swap nu only; equal in each joint (E, nu, Jm, radius, length) inventory."""
    def distribution(pair,j,phase):
        if pair != 0:
            return .31
        return .12 if (j//phase)%2 else .46
    return (frame(nu_layout=lambda p,j:distribution(p,j,1),jm_first=.7),
            frame(nu_layout=lambda p,j:distribution(p,j,2),jm_first=.7))


if __name__ == '__main__':
    F=np.eye(3)+.24*MIXED_MODE
    for nu in (.05,.499):
        cell=frame(nu_layout=nu)
        _,a,_=cell.equilibrate(F,'finite_gent')
        _,b,_=cell.equilibrate(F,'gent')
        print(f"nu={nu:.3f}: finite-bulk/incompressible Piola difference "
              f"{100*np.linalg.norm(a[1]-b[1])/np.linalg.norm(b[1]):.4f}%")
    a,b=material_layouts()
    _,ua,_=a.equilibrate(F,'finite_gent')
    _,ub,_=b.equilibrate(F,'finite_gent')
    f0=np.linalg.norm(ua[5],axis=1);f1=np.linalg.norm(ub[5],axis=1)
    print(f"Equal material inventory, different placement: largest bar-force change "
          f"{1e3*max(abs(f0-f1)):.3f} mN; full Piola change "
          f"{100*np.linalg.norm(ua[1]-ub[1])/np.linalg.norm(ua[1]):.4f}%")
