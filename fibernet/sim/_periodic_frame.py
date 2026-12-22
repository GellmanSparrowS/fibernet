# SPDX-License-Identifier: MIT
"""Bounded sparse, linear welded 3D Euler–Bernoulli cell reference."""
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral, Real
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import LinearOperator, onenormest, splu
from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.fracture._beam import circular_properties, element_stiffness
from fibernet.units import LENGTH_FACTORS

__all__ = ["PeriodicFrameHomogenization", "homogenize_periodic_frame"]
_ORDER = ("xx","yy","zz","yz","xz","xy")
_I = np.eye(3)
_O = np.zeros((3,3))
_VOIGT = ((0,0),(1,1),(2,2),(1,2),(0,2),(0,1))

@dataclass(frozen=True)
class PeriodicFrameHomogenization:
    """World Cartesian engineering Voigt order, stiffness in Pa."""
    stiffness: np.ndarray
    affine_stiffness: np.ndarray
    stress_stiffness: np.ndarray
    voigt_order: tuple[str, ...]
    stiffness_unit: str
    cell_measure_SI: float
    equilibrium_force_relative: float
    equilibrium_moment_relative: float
    energy_stress_relative: float
    scaled_normal_condition_estimate: float
    principal_mode_roundoff_indicator_Pa: float
    principal_modes_above_indicator: int
    ignored_nonwinding_components: int
    beam_model: str
    kinematic_stiffness_rank: int

def _id(x):
    if not isinstance(x, Integral) or isinstance(x, (bool,np.bool_)):
        raise TypeError("exact integer edge IDs required")
    return int(x)

def _finite_real(x):
    if not isinstance(x,Real) or isinstance(x,(bool,np.bool_)):return False
    try:return math.isfinite(float(x))
    except (ValueError,OverflowError,TypeError):return False

def _cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])

def _winding_basis(wind):
    """Exact integer winding span basis of dimension at most three."""
    a=next((v for v in wind if any(v)),None)
    if a is None:return ()
    b=next((v for v in wind if any(_cross(a,v))),None)
    if b is None:return (a,)
    normal=_cross(a,b)
    c=next((v for v in wind if sum(x*y for x,y in zip(normal,v))),None)
    return (a,b) if c is None else (a,b,c)


def _add_rational_rank(pivots,row):
    """Eliminate only six engineering strain entries with exact fractions."""
    for k,v in sorted(pivots.items()):
        if row[k]:
            q=row[k]
            row=[a-q*b for a,b in zip(row,v)]
    k=next((j for j,a in enumerate(row) if a),None)
    if k is not None:
        q=row[k];pivots[k]=[a/q for a in row]


def _rank_rows_from_winding(basis,cell):
    """Symmetric macrostrain restrictions on the physical winding span."""
    physical=[tuple(sum(x*y for x,y in zip(row,v)) for row in cell) for v in basis]
    for i,w in enumerate(physical):
        for v in physical[i:]:
            yield [w[a]*v[b] if a==b else (w[a]*v[b]+w[b]*v[a])/2 for a,b in _VOIGT]

def _readonly(a):
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)

def homogenize_periodic_frame(graph, cell, image_shift, *, length_unit, material_override=None, beam_model="euler_bernoulli"):
    """Homogenize straight, fully welded isotropic circular beams at small strain.

    Cell is three positive orthogonal lengths or a right-handed 3×3 matrix with
    column cell vectors. Graph positions, radii, and cell use length_unit.
    Shifts are three signed lattice integers by stable edge ID for node_j
    relative to node_i. Unspecified shifts are zero; no minimum-image inference.
    One Material overrides all edges, or a stable edge-ID mapping overrides a
    subset. Material properties are in SI; the input graph is unchanged.

    The default Euler–Bernoulli model neglects transverse shear deformation.
    Choose beam_model='timoshenko' for the circular Timoshenko approximation
    with shear coefficient 0.9. Both are small-strain beam theories.
    Periodic translations and microrotations relax under symmetric macrostrain,
    with no imposed macro curvature. Nonwinding components contribute zero.
    Numerical checks guard the equilibrated result, not material calibration,
    statistical RVE convergence, or a certified weak-direction error bound.
    kinematic_stiffness_rank is exact for positive, fully welded linear beam
    energies; it need not equal the count of numerically resolved modes.
    """
    if not isinstance(beam_model,str) or beam_model not in ("euler_bernoulli","timoshenko"):
        raise ValueError("unsupported beam_model")
    if not isinstance(graph,StructureGraph) or graph.dimension != 3:
        raise ValueError("expected a three-dimensional StructureGraph")
    if not isinstance(length_unit,str) or length_unit not in LENGTH_FACTORS:
        raise ValueError("explicit supported length_unit required")
    if not 1<=len(graph.edges)<=2500 or not 1<=len(graph.nodes)<=2500:
        raise ValueError("periodic frame size exceeds supported range")
    raw=np.asarray(cell, dtype=object)
    if raw.shape not in ((3,), (3,3)) or not all(_finite_real(x) for x in raw.flat):
        raise ValueError("expected three periods or a real 3-by-3 cell")
    c=np.asarray(raw,float)
    if c.shape==(3,):
        if np.any(c<=0):raise ValueError("orthogonal periods must be positive")
        c=np.diag(c)
    fac=Fraction(float(LENGTH_FACTORS[length_unit]))
    c_exact=[[Fraction(float(x))*fac for x in row] for row in c]
    c_SI=np.asarray(c)*float(fac)
    volume=float(np.linalg.det(c_SI)); h=np.cbrt(volume)
    if not np.isfinite(volume) or volume<=0 or not 1e-10<=h<=1e3 or np.linalg.cond(c_SI)>1e4:
        raise ValueError("right-handed, numerically resolved bounded 3D cell required")
    if not isinstance(image_shift,Mapping):raise TypeError("image_shift must be an edge-ID mapping")
    edges=set(graph.edges); shifts={}
    for key,v in image_shift.items():
        key=_id(key)
        if key not in edges:raise ValueError("unknown shifted edge ID")
        try: v=tuple(v)
        except TypeError as exc:raise ValueError("expected three signed image integers") from exc
        if len(v)!=3:raise ValueError("expected three signed image integers")
        v=tuple(_id(x) for x in v)
        if any(abs(x)>10**6 for x in v):raise ValueError("image shift outside supported range")
        shifts[key]=v
    if material_override is None or isinstance(material_override,Material):
        override={k:material_override for k in edges} if material_override is not None else {}
    elif isinstance(material_override,Mapping):
        override={_id(k):v for k,v in material_override.items()}
        if set(override)-edges:raise ValueError("unknown material override edge ID")
    else:raise TypeError("material_override must be a Material or edge-ID mapping")
    ids=sorted(graph.nodes); rows={k:i for i,k in enumerate(ids)}
    xyz={}
    for k in ids:
        v=graph.nodes[k].position
        if len(v)!=3 or not all(_finite_real(x) for x in v):
            raise ValueError("expected finite three-dimensional coordinates")
        xyz[k]=tuple(Fraction(float(x))*fac for x in v)
    inc={k:[] for k in ids}; prepared=[]
    for key,e in sorted(graph.edges.items()):
        if e.internal_points is not None and np.size(e.internal_points):
            raise ValueError("subdivide curved geometry into explicit straight edges")
        i,j=e.node_i,e.node_j; shift=shifts.get(key,(0,0,0))
        inc[i].append((j,shift));inc[j].append((i,tuple(-x for x in shift)))
        d=np.array([float(b-a+sum(x*s for x,s in zip(row,shift)))
                    for a,b,row in zip(xyz[i],xyz[j],c_exact)])
        L=float(np.linalg.norm(d))
        if not _finite_real(e.radius):raise ValueError("finite real radius required")
        radius=float(e.radius)*float(fac)
        if not (1e-10<=L<=1e3 and 1e-5<=radius/L<=.1 and 1e-6<=L/h<=1e6):
            raise ValueError("edge length or radius outside supported slender-beam range")
        m=override.get(key,e.material)
        if not isinstance(m,Material) or m.is_anisotropic:
            raise ValueError("isotropic circular beam material is required")
        E,nu,G=m.youngs_modulus,m.poissons_ratio,m.shear_modulus
        if not all(_finite_real(x) for x in (E,nu,G)) or not (1e3<=E<=1e13 and -.95<nu<.499):
            raise ValueError("material outside supported isotropic range")
        if not np.isclose(G,E/(2*(1+nu)),rtol=1e-10,atol=0):
            raise ValueError("inconsistent isotropic shear modulus")
        prepared.append((i,j,d,circular_properties(radius,float(E),float(nu))))
    comp={}; gauge=set(); ignored=0; strain_pivots={}
    # Exact integer winding from a spanning-tree lift. Rank-one components
    # retain one free common rigid rotation; pin one nonzero axis component.
    for root in ids:
        if root in comp:continue
        lift={root:(0,0,0)}; todo=[root]; wind=[]
        while todo:
            u=todo.pop()
            for v,s in inc[u]:
                x=tuple(a+b for a,b in zip(lift[u],s))
                if v not in lift:lift[v]=x;todo.append(v)
                elif x!=lift[v]:wind.append(tuple(a-b for a,b in zip(x,lift[v])))
        basis=_winding_basis(wind);rank=len(basis)
        for constraint in _rank_rows_from_winding(basis,c_exact):_add_rational_rank(strain_pivots,constraint)
        comp.update({k:rank for k in lift})
        r=6*rows[root]
        if rank==0:
            ignored+=1
            gauge.update(6*rows[k]+a for k in lift for a in range(6))
        else:
            gauge.update(range(r,r+3))
            if rank==1:
                v=[sum(x*y for x,y in zip(row,basis[0])) for row in c_exact]
                gauge.add(r+3+max(range(3),key=lambda a:abs(v[a])))
    rr=[];cc=[];vv=[];blocks=[]; affine_sum=np.zeros((6,6))
    for i,j,d,section in prepared:
        K=element_stiffness(np.zeros(3),d,section,model=beam_model,kappa=.9)[6:,6:]
        try:L=np.linalg.cholesky(.5*(K+K.T)).T
        except np.linalg.LinAlgError as exc:raise ValueError("edge section energy is not numerically resolved") from exc
        x,y,z=d; cross=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        P=np.block([[-_I,cross/h,_I,_O],[_O,-_I/h,_O,_I/h]])
        G=np.zeros((6,6))
        for k,(a,b) in enumerate(_VOIGT):
            G[a,k]=d[b] if a==b else .5*d[b]
            if a!=b:G[b,k]=.5*d[a]
        Q=L@G
        affine_sum+=Q.T@Q
        if comp[i]==0:continue
        T=L@P; r,cj=np.nonzero(T)
        dof=np.r_[6*rows[i]+np.arange(6),6*rows[j]+np.arange(6)]
        rr.extend((r+6*len(blocks)).tolist()); cc.extend(dof[cj].tolist()); vv.extend(T[r,cj].tolist())
        blocks.append(Q)
    if not np.isfinite(affine_sum).all():raise ValueError("nonfinite affine cell energy")
    if not blocks:
        z=_readonly(np.zeros((6,6)))
        return PeriodicFrameHomogenization(z,_readonly(affine_sum/volume),z,_ORDER,"Pa",volume,0.,0.,0.,0.,0.,0,ignored,beam_model,0)
    B=coo_matrix((vv,(rr,cc)),shape=(6*len(blocks),6*len(ids))).tocsc()
    G=np.vstack(blocks)
    keep=np.array([i for i in range(B.shape[1]) if i not in gauge],dtype=int)
    B0=B[:,keep]
    norm=np.sqrt(np.asarray(B0.power(2).sum(axis=0)).ravel())
    if not np.isfinite(norm).all() or np.any(norm<=0):
        raise ValueError("unresolved periodic frame compatibility")
    A=(B0@diags(1/norm)).tocsc(); K=(A.T@A).tocsc()
    try:
        lu=splu(K)
        inv=LinearOperator(K.shape,matvec=lu.solve,rmatvec=lambda v:lu.solve(v,trans="T"))
        cond=float(onenormest(inv))*float(abs(K).sum(axis=0).max())
        if not np.isfinite(cond) or cond>1e10:raise ValueError("ill-conditioned scaled normal equations")
        W=lu.solve(-np.asarray(A.T@G))
    except RuntimeError as exc:raise ValueError("unresolved periodic frame equilibrium") from exc
    if not np.isfinite(W).all():raise ValueError("nonfinite micro solution")
    R=G+A@W
    f=(np.arange(B.shape[1])%6)<3
    C=R.T@R/volume; S=G.T@R/volume
    Aff=affine_sum/volume
    if not (np.isfinite(C).all() and np.isfinite(Aff).all() and np.isfinite(S).all()):
        raise ValueError("nonfinite periodic energy")
    ev,V=np.linalg.eigh(C)
    indicator=256*np.finfo(float).eps*max(1.,cond)*np.linalg.norm(Aff)
    # Check Cartesian and principal strain directions; near-null responses
    # normalized by an explicit roundoff indicator rather than dividing noise.
    Rdirs=np.column_stack((R,R@V)); imbalance=B.T@Rdirs
    response_norm=np.maximum(np.linalg.norm(Rdirs,axis=0),np.sqrt(max(0.,indicator*volume)))
    def equilibrium(mask):
        norms=np.linalg.norm(B[:,mask].data)*response_norm
        numer=np.linalg.norm(imbalance[mask],axis=0)
        return float(np.max(np.divide(numer,norms,out=np.zeros_like(numer),where=norms>0)))
    ef,em=equilibrium(f),equilibrium(~f)
    denom=np.linalg.norm(Aff)
    hm=float(np.linalg.norm(C-S)/denom) if denom else 0.
    resolved=ev>indicator
    exact_rank=len(strain_pivots)
    if np.count_nonzero(resolved)>exact_rank:raise ValueError("numerical effective rank contradicts welded kinematics")
    if np.any(resolved):
        Z=V[:,resolved]; err=Z.T@(C-S)@Z
        lam=ev[resolved];scale=np.sqrt(lam[:,None]*lam[None,:])
        hm=max(hm,float(np.max(abs(err/scale))))
    if not np.isfinite([ef,em,hm,indicator]).all() or max(ef,em,hm)>1e-8:
        raise ValueError("periodic equilibrium or resolved energy consistency not resolved")
    return PeriodicFrameHomogenization(
        _readonly(C),_readonly(Aff),_readonly(S),_ORDER,"Pa",volume,
        ef,em,hm,cond,float(indicator),int(np.count_nonzero(resolved)),ignored,beam_model,exact_rank)
