# SPDX-License-Identifier: MIT
"""Bounded sparse, linear welded 3D Euler–Bernoulli cell reference."""
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral, Real
from typing import Optional
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import LinearOperator, onenormest, splu
from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.fracture._beam import circular_properties, element_stiffness
from fibernet.units import LENGTH_FACTORS

__all__ = ["PeriodicFrameHomogenization", "PeriodicFrameThermoelastic", "PeriodicThermalDesignOperator", "homogenize_periodic_frame"]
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
    node_ids: tuple[int, ...] = ()
    translation_fluctuation_m: Optional[np.ndarray] = None
    rotation_response_rad: Optional[np.ndarray] = None

@dataclass(frozen=True)
class PeriodicThermalDesignOperator:
    """Fixed-geometry operators for an edge CTE vector a in 1/K.

    The columns follow edge_ids. S @ a is the constrained stress in Pa/K.
    B @ a is the free expansion in engineering Voigt coordinates in 1/K.
    The free mismatch coefficient is 0.5 * d.T @ M @ d in J/m³/K²,
    where d = a - mean(a). Center first to avoid uniform-mode cancellation.
    B and M are None unless the six macrostrain directions are resolved
    and the residual strain matrix singular-value ratio exceeds 1e-4.
    """
    edge_ids: tuple[int, ...]
    constrained_stress_operator_Pa: np.ndarray
    stress_free_expansion_operator: Optional[np.ndarray]
    stress_free_mismatch_gram_Pa: Optional[np.ndarray]


@dataclass(frozen=True)
class PeriodicFrameThermoelastic:
    """Uniform-temperature effective mechanical coefficients in engineering Voigt order.

    Energy density is 0.5*e.T@C@e + e.T@s*dT + Q*dT**2, where C is
    mechanical.stiffness, s is constrained_stress_Pa_per_K, and Q is
    constrained_energy_density_J_per_m3_per_K2. The free expansion vector
    and stress-free mismatch energy are returned only for resolved full
    mechanical rank. The nonwinding energy is included in Q and, when
    available, the stress-free mismatch coefficient. None implies that a
    unique full stress-free expansion was not established, not zero energy.
    """
    mechanical: PeriodicFrameHomogenization
    constrained_stress_Pa_per_K: np.ndarray
    constrained_energy_density_J_per_m3_per_K2: float
    stress_free_expansion_per_K: Optional[np.ndarray]
    stress_free_internal_energy_density_J_per_m3_per_K2: Optional[float]
    thermal_equilibrium_relative: float
    thermal_energy_conjugacy_relative: float
    nonwinding_internal_energy_density_J_per_m3_per_K2: float
    cte_design_operator: Optional[PeriodicThermalDesignOperator] = None


def _cte_design_operator(A, factor, R, G, edge_ids, volume, cond, full_rank):
    """Generate every thermal column with the already factored micro system."""
    from scipy.linalg import lstsq

    if cond > 1e8:
        raise ValueError("scaled micro conditioning exceeds the CTE design range")
    iso = np.array([1., 1., 1., 0., 0., 0.])
    n = len(edge_ids)
    if G.shape != (6*n, 6):
        raise ValueError("CTE design edges do not match winding energy rows")
    aff = np.zeros((6*n, n))
    rows = np.arange(6*n)
    aff[rows, rows//6] = -(G@iso)
    micro = A@factor.solve(-np.asarray(A.T@aff))
    raw = aff+micro
    # The equal-CTE state is identical to a known isotropic macrostrain.
    # Admit the direct result before correcting only its roundoff drift.
    common = raw.sum(axis=1)+R@iso
    common_scale = np.linalg.norm(raw)+np.linalg.norm(R@iso)
    if not np.isfinite(common_scale) or np.linalg.norm(common)>1e-8*common_scale:
        raise ValueError("unresolved common CTE design direction")
    residual = raw-common[:,None]/n
    normA = float(np.linalg.norm(A.data))
    column_scale = np.maximum(np.linalg.norm(residual,axis=0),
        np.linalg.norm(aff,axis=0)*np.sqrt(256*np.finfo(float).eps*max(1.,cond)))
    err = np.linalg.norm(A.T@residual,axis=0)
    if not np.isfinite([*column_scale,*err]).all() or np.any(err>1e-8*normA*column_scale):
        raise ValueError("unresolved micro equilibrium in CTE design operator")
    stress = R.T@residual/volume
    if not np.isfinite(stress).all():
        raise ValueError("nonfinite constrained CTE design operator")
    if not full_rank:
        return PeriodicThermalDesignOperator(tuple(edge_ids),_readonly(stress),None,None)

    strain,_,rank,singular = lstsq(R,-residual,lapack_driver="gelsd",cond=1e-4)
    if rank!=6 or singular[-1]<=1e-4*singular[0]:
        # No numerical pseudoinverse or false unique free expansion claim.
        return PeriodicThermalDesignOperator(tuple(edge_ids),_readonly(stress),None,None)
    relaxed = residual+R@strain
    # A uniform CTE leaves zero mismatch. Center both relaxed factor and
    # its public quadratic evaluation to protect nearly uniform inputs.
    relaxed -= relaxed.mean(axis=1,keepdims=True)
    err = np.linalg.norm(R.T@relaxed,axis=0)
    scale = np.linalg.norm(R)*np.maximum(np.linalg.norm(residual,axis=0),
                                        np.linalg.norm(relaxed,axis=0))
    gram = relaxed.T@relaxed/volume
    if (not np.isfinite(strain).all() or not np.isfinite(gram).all() or
            np.linalg.norm(strain.sum(axis=1)-iso)>1e-7 or
            not np.isfinite([*scale,*err]).all() or np.any(err>1e-9*scale)):
        raise ValueError("unresolved free expansion CTE design operator")
    return PeriodicThermalDesignOperator(tuple(edge_ids),_readonly(stress),
                                          _readonly(strain),_readonly(gram))


def _factor_residual(B0):
    norm=np.sqrt(np.asarray(B0.power(2).sum(axis=0)).ravel())
    if not np.isfinite(norm).all() or np.any(norm<=0):
        raise ValueError("unresolved periodic frame compatibility")
    A=(B0@diags(1/norm)).tocsc()
    K=(A.T@A).tocsc()
    try:
        lu=splu(K)
    except RuntimeError as exc:
        raise ValueError("unresolved periodic frame equilibrium") from exc
    inv=LinearOperator(K.shape,matvec=lu.solve,rmatvec=lambda v:lu.solve(v,trans="T"))
    cond=float(onenormest(inv))*float(abs(K).sum(axis=0).max())
    if not np.isfinite(cond) or cond>1e10:
        raise ValueError("ill-conditioned scaled normal equations")
    return A,lu,cond,norm


def _internal_thermal_component(items, alpha):
    """Project one contractible component; remove all six root DOFs."""
    a0=alpha[items[0][-1]]
    scale=max(abs(alpha[k]-a0) for *_,k in items)
    ids=sorted({j for i,j,*_ in items}|{i for i,j,*_ in items})
    if scale==0 or len(items)==len(ids)-1:
        return 0.,0.,0. # identical CTE or connected tree: exact compatibility
    rows={i:k for k,i in enumerate(ids)}
    ir=[];jc=[];vv=[];GG=[];tt=[]
    for b,(i,j,d,L,T,Q,k) in enumerate(items):
        r,c=np.nonzero(T)
        dof=np.r_[6*rows[i]+np.arange(6),6*rows[j]+np.arange(6)]
        ir.extend(r+6*b);jc.extend(dof[c]);vv.extend(T[r,c])
        GG.append(Q)
        tt.append(L@np.r_[d*((a0-alpha[k])/scale),0.,0.,0.])
    B=coo_matrix((vv,(ir,jc)),shape=(6*len(items),6*len(ids))).tocsc()
    G=np.vstack(GG); t=np.concatenate(tt)
    A,lu,cond,_=_factor_residual(B[:,6:])
    rt=t+A@lu.solve(-np.asarray(A.T@t))
    # Physically check all nodal forces/moments, even at gauge, plus zero
    # homogenized mechanical stress on all strain directions.
    d=max(np.linalg.norm(rt),np.linalg.norm(t)*np.sqrt(256*np.finfo(float).eps*max(1.,cond)))
    def relative(num,den):return float(num/den) if den else (0. if num==0 else np.inf)
    f=(np.arange(B.shape[1])%6)<3;eq=0.
    for k in (f,~f):
        M=B[:,k];eq=max(eq,relative(np.linalg.norm(M.T@rt),np.linalg.norm(M.data)*d))
    energy=float(rt@rt)
    hm=max(relative(np.linalg.norm(G.T@rt),np.linalg.norm(G)*d),
           relative(abs(energy-t@rt),np.linalg.norm(t)*d))
    energy=0.5*energy*scale**2
    if not np.isfinite([eq,hm,energy]).all() or max(eq,hm)>1e-8:
        raise ValueError("unresolved nonwinding thermal mismatch energy")
    return energy,eq,hm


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

def homogenize_periodic_frame(graph, cell, image_shift, *, length_unit, material_override=None, beam_model="euler_bernoulli", thermal_expansion_per_K_by_edge_id=None, return_cte_design_operator=False):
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
    with no imposed macro curvature. Nonwinding components contribute zero
    relaxed effective stiffness (they may contribute to the affine estimate).
    Numerical checks guard the equilibrated result, not material calibration,
    statistical RVE convergence, or a certified weak-direction error bound.
    kinematic_stiffness_rank is exact for positive, fully welded linear beam
    energies; it need not equal the count of numerically resolved modes.

    For a single connected component with at least two independent winding
    directions, the result also exposes relaxed microfluctuation and rotation
    responses to each of the six engineering strain columns. Arrays have shape
    (n_nodes, 3, 6) in stable node-ID order. The smallest-ID node has zero
    translational fluctuation (translation gauge); total displacement is
    macrostrain @ reference_position_m + fluctuation. Across a periodic edge,
    use the lifted reference chord (p_j - p_i + cell @ shift) and the
    difference of the two periodic fluctuations. The total affine displacement
    depends on the chosen image; the fluctuations do not. Rotations are small,
    axial-vector rotations in radians, not finite orientation matrices.
    Other components have unconstrained rigid motions, so the fields are
    None and node_ids is empty rather than implying a unique changed geometry.
    With thermal expansion, these columns describe mechanical strain only.

    A complete thermal_expansion_per_K_by_edge_id map opts into uniform
    prescribed temperature and returns typed thermoelastic coefficients.
    CTE is axial, signed and in 1/K. Energy coefficients multiply DeltaT²,
    not DeltaT²/2; they describe mechanical energy, not heat capacity.
    Stress-free coefficients are None if any mechanical mode is unresolved.
    Contractible components contribute no effective stress or stiffness.
    In thermal mode any stored internal mismatch energy from their closed
    loops is computed separately without changing the mechanical matrix.

    The opt-in CTE design operator needs a complete thermal map and at most
    256 nodes and edges; it rejects nonwinding components and uses the same
    fixed geometry, material properties, reference cell, and solver gauge.
    It is not a derivative of temperature-dependent E, geometry or CTE.
    """
    if not isinstance(beam_model,str) or beam_model not in ("euler_bernoulli","timoshenko"):
        raise ValueError("unsupported beam_model")
    if not isinstance(graph,StructureGraph) or graph.dimension != 3:
        raise ValueError("expected a three-dimensional StructureGraph")
    if not isinstance(length_unit,str) or length_unit not in LENGTH_FACTORS:
        raise ValueError("explicit supported length_unit required")
    if not 1<=len(graph.edges)<=2500 or not 1<=len(graph.nodes)<=2500:
        raise ValueError("periodic frame size exceeds supported range")
    if type(return_cte_design_operator) is not bool:
        raise ValueError("return_cte_design_operator must be a bool")
    if return_cte_design_operator and (thermal_expansion_per_K_by_edge_id is None or
                                       max(len(graph.nodes),len(graph.edges))>256):
        raise ValueError("CTE design operator needs a complete thermal map and at most 256 nodes and edges")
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
    thermal=thermal_expansion_per_K_by_edge_id is not None
    alpha={}
    if thermal:
        amap=thermal_expansion_per_K_by_edge_id
        if not isinstance(amap,Mapping) or len(amap)!=len(edges):
            raise ValueError("thermal expansion requires a complete edge-ID mapping")
        for key,value in amap.items():
            key=_id(key)
            if key not in edges or not _finite_real(value) or abs(value)>1e-2:
                raise ValueError("thermal expansion needs finite supported 1/K coefficients by edge ID")
            value=float(value)
            if value!=0 and abs(value)<1e-15:
                raise ValueError("thermal expansion coefficient below supported nonzero scale")
            alpha[key]=value
        if set(alpha)!=edges:
            raise ValueError("thermal expansion requires a complete edge-ID mapping")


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
        prepared.append((i,j,d,circular_properties(radius,float(E),float(nu)),key))
    comp={}; roots={}; gauge=set(); ignored=0; strain_pivots={}; component_count=0
    # Exact integer winding from a spanning-tree lift. Rank-one components
    # retain one free common rigid rotation; pin one nonzero axis component.
    for root in ids:
        if root in comp:continue
        component_count+=1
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
            if thermal: roots.update(dict.fromkeys(lift,root))
            ignored+=1
            gauge.update(6*rows[k]+a for k in lift for a in range(6))
        else:
            gauge.update(range(r,r+3))
            if rank==1:
                v=[sum(x*y for x,y in zip(row,basis[0])) for row in c_exact]
                gauge.add(r+3+max(range(3),key=lambda a:abs(v[a])))
    if return_cte_design_operator and ignored:
        raise ValueError("CTE design operator does not include nonwinding components")
    rr=[];cc=[];vv=[];blocks=[]; affine_sum=np.zeros((6,6))
    Tb=[]; thermal_blocks={}
    if thermal:
        winding=[key for i,j,d,section,key in prepared if comp[i]!=0]
        a0=alpha[min(winding)] if winding else 0.
        ascale=max((abs(alpha[k]-a0) for k in winding),default=0.)
        theta_ref=np.array([a0,a0,a0,0.,0.,0.])
    for i,j,d,section,key in prepared:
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
        if comp[i]==0:
            if thermal:
                thermal_blocks.setdefault(roots[i],[]).append((i,j,d,L,L@P,Q,key))
            continue
        if thermal and ascale:
            eigen=np.r_[d*((a0-alpha[key])/ascale),0.,0.,0.]
            Tb.append(L@eigen)
        T=L@P; r,cj=np.nonzero(T)
        dof=np.r_[6*rows[i]+np.arange(6),6*rows[j]+np.arange(6)]
        rr.extend((r+6*len(blocks)).tolist()); cc.extend(dof[cj].tolist()); vv.extend(T[r,cj].tolist())
        blocks.append(Q)
    if not np.isfinite(affine_sum).all():raise ValueError("nonfinite affine cell energy")
    def checklocals():
        terms=[_internal_thermal_component(items,alpha) for items in thermal_blocks.values()]
        nonwind=math.fsum(a for a,b,c in terms)/volume
        if not np.isfinite(nonwind):
            raise ValueError("nonfinite nonwinding mismatch energy")
        return nonwind,max((b for a,b,c in terms),default=0.),max((c for a,b,c in terms),default=0.)
    if not blocks:
        z=_readonly(np.zeros((6,6)))
        mechanical=PeriodicFrameHomogenization(z,_readonly(affine_sum/volume),z,_ORDER,"Pa",volume,0.,0.,0.,0.,0.,0,ignored,beam_model,0)
        if not thermal:return mechanical
        nonwind,neq,nhm=checklocals()
        return PeriodicFrameThermoelastic(mechanical,_readonly(np.zeros(6)),nonwind,None,None,neq,nhm,nonwind)
    B=coo_matrix((vv,(rr,cc)),shape=(6*len(blocks),6*len(ids))).tocsc()
    G=np.vstack(blocks)
    keep=np.array([i for i in range(B.shape[1]) if i not in gauge],dtype=int)
    B0=B[:,keep]
    A,lu,cond,normalization=_factor_residual(B0)
    try:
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
    response_ids=()
    translation=None
    rotation=None
    if component_count==1 and comp[ids[0]]>=2:
        # Unscale exactly the equilibrium solution already used for the
        # effective stiffness; no additional solve or parallel model.
        response=np.zeros((6*len(ids),6))
        response[keep]=W/normalization[:,None]
        response=response.reshape(len(ids),6,6)
        if not np.isfinite(response).all():
            raise ValueError("nonfinite periodic microfluctuation")
        response_ids=tuple(ids)
        translation=_readonly(response[:,:3,:])
        angles=response[:,3:,:]/h
        if not np.isfinite(angles).all():
            raise ValueError("nonfinite periodic microrotation")
        rotation=_readonly(angles)
    mechanical=PeriodicFrameHomogenization(
        _readonly(C),_readonly(Aff),_readonly(S),_ORDER,"Pa",volume,
        ef,em,hm,cond,float(indicator),int(np.count_nonzero(resolved)),ignored,beam_model,exact_rank,
        response_ids,translation,rotation)
    if not thermal:
        return mechanical
    # Mechanical columns and their solve above are unmodified. Reuse the
    # existing equilibrated scaled normal matrix factor for one more RHS.
    if ascale:
        thermal_aff=np.concatenate(Tb)
        if np.any(thermal_aff):
            Wt=lu.solve(-np.asarray(A.T@thermal_aff))
            rt=thermal_aff+A@Wt
        else:
            rt=thermal_aff
        r_con=ascale*rt-R@theta_ref
        g_con=ascale*thermal_aff-G@theta_ref
    else:
        r_con=-R@theta_ref
        g_con=-G@theta_ref
    hs=R.T@r_con/volume
    constrained=float(r_con@r_con)/(2*volume)
    scalar_scale=float(np.linalg.norm(g_con))
    if ascale:
        scalar_scale=max(scalar_scale,ascale*np.linalg.norm(thermal_aff))
    floor=scalar_scale*np.sqrt(256*np.finfo(float).eps*max(1.,cond))
    response=max(floor,np.linalg.norm(r_con))
    def eq_check(component):
        M=B[:,component]
        div=np.linalg.norm(M.data)*response
        num=np.linalg.norm(M.T@r_con)
        return float(num/div) if div else (0. if num==0 else np.inf)
    teq=max(eq_check(f),eq_check(~f))
    if ascale:
        # Check mismatch separately: a large uniform part must not mask
        # bad equilibrium on the much smaller nonuniform thermal response.
        dnorm=max(np.linalg.norm(rt),np.linalg.norm(thermal_aff)*
                  np.sqrt(256*np.finfo(float).eps*max(1.,cond)))
        for component in (f,~f):
            M=B[:,component]
            d=np.linalg.norm(M.data)*dnorm
            n=np.linalg.norm(M.T@rt)
            teq=max(teq,float(n/d) if d else (0. if n==0 else np.inf))
    v_mech=float(np.linalg.norm(G))*response/volume
    v_therm=scalar_scale*response/volume
    ds=np.linalg.norm(hs-G.T@r_con/volume)
    de=abs(2*constrained-g_con@r_con/volume)
    if (v_mech==0 and ds!=0) or (v_therm==0 and de!=0):
        raise ValueError("unresolved thermal conjugacy")
    thm=max(float(ds/v_mech) if v_mech else 0.,float(de/v_therm) if v_therm else 0.)
    alpha_free=None; free=None
    if exact_rank==6 and np.all(resolved):
        if ascale:
            # Minimize in the centered projection. SVD solve avoids
            # squaring the condition of R and energy uses residual norm,
            # never subtracting two almost equivalent thermal terms.
            from scipy.linalg import lstsq
            du,_,rank,_=lstsq(R,-rt,lapack_driver="gelsd",cond=None)
            if rank!=6:raise ValueError("unresolved stress-free expansion")
            rq=rt+R@du
            free=float(rq@rq)*(ascale*ascale)/(2*volume)
            # Macro-stress recovery verifies actual relaxed energy minimizer.
            den=np.linalg.norm(R)*max(np.linalg.norm(rt),np.linalg.norm(rq))
            if den and np.linalg.norm(R.T@rq)>1e-10*den:raise ValueError("unresolved zero macro stress")
            alpha_free=theta_ref+ascale*du
        else:
            free=0.; alpha_free=theta_ref
        alpha_free=_readonly(alpha_free)
    if not np.isfinite([teq,thm,constrained,*hs]).all() or max(teq,thm)>1e-8:
        raise ValueError("unresolved periodic thermal equilibrium or energy consistency")
    if alpha_free is not None:
        if not np.isfinite(alpha_free).all() or not np.isfinite(free):
            raise ValueError("nonfinite stress-free thermoelastic result")
        if free>constrained+1e-8*max(free,constrained):
            raise ValueError("unresolved thermal energy ordering")
    nonwind,neq,nhm=checklocals()
    constrained+=nonwind
    if free is not None:free+=nonwind
    if not np.isfinite(constrained) or (free is not None and not np.isfinite(free)):
        raise ValueError("nonfinite combined thermal mismatch energy")
    operator = (_cte_design_operator(A,lu,R,G,winding,volume,cond,exact_rank==6 and np.all(resolved))
                if return_cte_design_operator else None)
    return PeriodicFrameThermoelastic(mechanical,_readonly(hs),constrained,alpha_free,free,max(teq,neq),max(thm,nhm),nonwind,operator)
