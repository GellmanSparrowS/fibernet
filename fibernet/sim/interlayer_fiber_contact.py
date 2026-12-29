"""Interlayer fiber contact by a smooth reference-length pair potential."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from fractions import Fraction
import math
from numbers import Integral

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim._roundoff import _require_gradual_underflow, _SubnormalRoundoffError
from fibernet.sim.affine_sphere_contact import _id, _number, _vector

def _density(q, radius, reach, stiffness, work):
    diameter_band=reach*(2*radius+reach)
    u=np.clip((q-radius**2)/diameter_band,0.,1.)
    # Quintic switch factored at the outside cutoff; no cancellation there.
    shape=(1.-u)**3*(1.+3*u+6*u*u)
    dshape=-30*u*u*(1-u)**2
    gap_q=(q-radius**2)/(2*radius)
    penetration=np.minimum(gap_q,0.)
    repulsion=.5*stiffness*penetration**2
    adhesion=-work*shape
    potential=repulsion+adhesion
    dq=stiffness*penetration/(2*radius)-work*dshape/diameter_band
    return potential,dq,repulsion,adhesion


EPS=np.finfo(np.float64).eps
MAX_PANEL_PRODUCT=400_000
MAX_LIVE_SAMPLES=250_000

@lru_cache(maxsize=16)
def _grid(n,order):
    q,w=np.polynomial.legendre.leggauss(order)
    t=(np.arange(n,dtype=float)[:,None]+.5*(1+q)[None,:])/n
    ends=(np.arange(n,dtype=float)[:,None]+np.array([0.,1.])[None,:])/n
    return t,ends,w*(.5/n)

def _threshold(a,b,r,s):
    # Screen only with a strict margin. All positions are bounded ±1m, and
    # evaluated affine panels use positive weights; margin covers subtraction,
    # normalization and endpoint affine rounding by a large multiple of ulp.
    return r+s+64*EPS*max(r+s,float(np.max(abs(a))),float(np.max(abs(b))),1e-10)

def _interior_repulsion(a,b,radius,stiffness,lengths,margin):
    """Closed integral when the entire repulsive ellipse is within the segments."""
    u,v=a[1]-a[0],b[1]-b[0]
    cross=np.cross(u,v)
    area=np.linalg.norm(cross)
    lu,lv=np.linalg.norm(u),np.linalg.norm(v)
    if area<=.25*lu*lv:
        return None
    normal=cross/area
    ds,dt=np.cross(v,normal)/area,np.cross(u,normal)/area
    w=a[0]-b[0]
    sc,tc=-w@ds,-w@dt
    h=w@normal
    if abs(h)>=radius-margin:
        return None
    width2=(radius-abs(h))*(radius+abs(h))
    pad=8*margin/min(lu,lv)
    extent=(radius+margin-abs(h))*(radius+margin+abs(h))
    rs,rt=np.sqrt(extent)*np.linalg.norm(ds),np.sqrt(extent)*np.linalg.norm(dt)
    if not (rs+pad<sc<1-rs-pad and rt+pad<tc<1-rt-pad):
        return None
    scale=math.pi*stiffness*lengths[0]*lengths[1]*width2**2/(4*radius**2*area)
    force=scale*h*normal
    s_term=scale*width2/6*ds
    t_term=scale*width2/6*dt
    energy=scale*width2/6
    return energy,np.stack(((1-sc)*force-s_term,sc*force+s_term,
                            -(1-tc)*force+t_term,-tc*force-t_term))


def _pair(a,b,radius,reach,stiffness,work,L,order=8,
          panel_allowance=MAX_PANEL_PRODUCT,sample_allowance=MAX_LIVE_SAMPLES):
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if a.shape!=b.shape or a.shape!=(2,3) or not np.isfinite([a,b]).all() or np.max(np.abs([a,b]))>1:
        raise ValueError("invalid segment positions")
    if not (1e-7<=radius<=.05 and 1e-8<=reach<=.025 and 0<stiffness<=1e12 and 0<=work<=1e3 and all(
            1e-7<=length<=.5 for length in L) and order in (4,8,12)):
        raise ValueError("interaction parameters outside bounded prototype domain")
    if any(not .66<=np.linalg.norm(z[1]-z[0])/l<=1.25 for z,l in zip((a,b),L)):
        raise ValueError("segment extends past its reference quadrature domain")
    support=reach if work else 0.
    bound=_threshold(a,b,radius,support)
    separation=np.maximum(a.min(axis=0)-b.max(axis=0),b.min(axis=0)-a.max(axis=0))
    if np.any(separation>bound):
        return 0.,np.zeros((4,3)),(0,0),(0.,0.)
    if work:
        plane = _thin_support_coordinates(a, b, radius + reach)
        if plane is not None:
            return _bounded_support_pair(a, b, radius, reach, stiffness, work, L,
                                         order, panel_allowance, sample_allowance, plane=plane)
    panel_width=min(radius,reach) if work else radius
    N,M=[math.ceil(2.5*length/panel_width) for length in L]
    if N*M>MAX_PANEL_PRODUCT:
        if not work:
            raise ValueError("potential contact requires too many panels; shorten the segments")
        return _bounded_support_pair(a, b, radius, reach, stiffness, work, L, order, panel_allowance, sample_allowance)
    # Repulsion can occupy a much narrower strip than a radius-based panel.
    # If all vertex pairs are inside, convexity certifies no support crossing
    # and the regular polynomial rule is already exact. Otherwise split.
    if not work and np.max(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)) > radius:
        return _bounded_support_pair(a, b, radius, reach, stiffness, work, L, order, panel_allowance, sample_allowance)
    if N*M>panel_allowance:
        raise ValueError("graph panel-scan budget exhausted; reduce the evaluated region")
    def panels(n,v,l):
        q,t,w=_grid(n,order)
        x=(1-t[:,:,None])*v[0]+t[:,:,None]*v[1]
        p=(1-q[:,:,None])*v[0]+q[:,:,None]*v[1]
        return q,x.min(axis=1),x.max(axis=1),p,w*l
    s,alo,ahi,pa,wa=panels(N,a,L[0])
    t,blo,bhi,pb,wb=panels(M,b,L[1])
    # Componentwise gaps between panel bounding boxes lower-bound any
    # distance in the panel. Subtract a full roundoff allowance on each
    # axis and round outward before squaring. This is tighter than testing
    # each axis independently, retains grazing candidates, and has no
    # effect on the discrete potential of safely separated panels.
    margin=bound-(radius+support)
    lower=np.zeros((N,M), dtype=np.float64)
    for k in range(3):
        gap=np.maximum(alo[:,k,None]-bhi[None,:,k],blo[None,:,k]-ahi[:,k,None])
        g=np.maximum(0.,np.nextafter(gap-margin,-np.inf))
        lower+=g*g
    cand=lower<=bound**2*(1+16*EPS)
    ix,jx=np.where(cand)
    if ix.size==0:
        return 0.,np.zeros((4,3)),(0,N*M),(0.,0.)
    if ix.size*order**2>MAX_LIVE_SAMPLES:
        raise ValueError("potential contact quadrature exceeds its sample budget")
    if ix.size*order**2>sample_allowance:
        raise ValueError("graph quadrature budget exhausted; reduce the evaluated region")
    # Attraction reaching Gauss points does not certify that the narrower
    # repulsive core was sampled. Resolve that term separately when a core
    # crossing is possible; keep the original attractive potential rule.
    core_bound=_threshold(a,b,radius,0.)
    outside_core=np.min(lower)>core_bound**2*(1+16*EPS)
    if not outside_core and work:
        cross=np.cross(a[1]-a[0],b[1]-b[0])
        norm=np.linalg.norm(cross)
        if norm>1e-12:
            normal=cross/norm
            lp,rp=a@normal,b@normal
            gap=max(lp.min()-rp.max(),rp.min()-lp.max())
            outside_core=gap>core_bound+128*EPS
    split_repulsion=(work and not outside_core and
        np.max(np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2))>2*radius-core_bound)
    rep_e,rep_f,rep_counts=0.,np.zeros((4,3)),(0,0)
    if split_repulsion:
        panel_left=panel_allowance-N*M
        sample_left=sample_allowance-ix.size*order**2
        closed=_interior_repulsion(a,b,radius,stiffness,L,8*(core_bound-radius))
        if closed is None:
            rep_e,rep_f,rep_counts,_=_bounded_support_pair(
                a,b,radius,reach,stiffness,0.,L,order,panel_left,sample_left)
        else:
            if panel_left<1:
                raise ValueError("graph panel-scan budget exhausted; reduce the evaluated region")
            if sample_left<order**2 or (ix.size+1)*order**2>MAX_LIVE_SAMPLES:
                raise ValueError("graph quadrature budget exhausted; reduce the evaluated region")
            rep_e,rep_f=closed
            rep_counts=(1,1)
    dv=pa[ix,:,None,:]-pb[jx,None,:,:]
    dist2=np.einsum('nijk,nijk->nij',dv,dv)
    energy,dq,repulsive,cohesive=_density(dist2,radius,reach,0. if split_repulsion else stiffness,work)
    weights=wa[None,:,None]*wb[None,None,:]
    df=-2.*(dq*weights)[:,:,:,None]*dv
    fs=np.stack([np.einsum('ni,nijz->z',1-s[ix],df),np.einsum('ni,nijz->z',s[ix],df),
                 -np.einsum('nj,nijz->z',1-t[jx],df),-np.einsum('nj,nijz->z',t[jx],df)])
    split=(rep_e+float(np.sum(repulsive*weights)),float(np.sum(cohesive*weights)))
    return rep_e+float(np.sum(energy*weights)),fs+rep_f,(int(ix.size)+rep_counts[0],N*M+rep_counts[1]),split


MAX_EDGES=2048
MAX_PAIR_PRODUCT=131_072
MAX_QUADRATURE_SAMPLES=8_000_000
MAX_PANEL_SCANS=3_000_000

@dataclass(frozen=True)
class InterlayerContactResult:
    node_ids: tuple
    forces_N: np.ndarray
    energy_J: float
    repulsive_energy_J: float
    cohesive_energy_J: float
    candidate_pairs: int
    sampled_pairs: int
    quadrature_samples: int  # Includes reserved work for support-split integration.
    scanned_panels: int
    zero_sampled_energy_candidates: int

def _seal(a):
    return np.frombuffer(a.tobytes(order='C'),dtype=a.dtype).reshape(a.shape)

class InterlayerFiberContact:
    """Evaluate a conservative soft pair potential between two disjoint edge groups.

    Coordinates and radii are in m. Work density (J/m²) scales a smooth
    reference-length × reference-length integral; it is not a calibrated
    contact-area work of adhesion. Neither within-layer contact nor curve,
    torsion, hard impact, friction, damping or contact history is included.
    Forces use quadrature of the energy derivative. The regular panel rule
    may not resolve grazing interactions. Neither impenetrability
    nor separation from symmetric overlap is guaranteed.
    """
    def __init__(
        self, graph, *, group_a_edge_ids, group_b_edge_ids,
        repulsion_stiffness_J_per_m4, work_per_pair_length_J_per_m2, interaction_range_m,
        quadrature_order=8,
    ):
        if not isinstance(graph,StructureGraph) or graph.dimension!=3:
            raise TypeError('expected a three-dimensional StructureGraph')
        if not 4<=len(graph.nodes)<=2*MAX_EDGES or not 2<=len(graph.edges)<=MAX_EDGES:
            raise ValueError('interlayer contact graph exceeds this model size')
        if not isinstance(quadrature_order,Integral) or quadrature_order not in (8,12):
            raise ValueError('quadrature_order must be 8 or 12')
        self._order=int(quadrature_order)
        ids_a=group_a_edge_ids
        ids_b=group_b_edge_ids
        if not all(isinstance(s, Sequence) and not isinstance(s, (str, bytes))
                   and 0<len(s)<=MAX_EDGES for s in (ids_a,ids_b)):
            raise ValueError("each edge group must be a nonempty bounded sequence")
        a=tuple(_id(x,'group A edge ID') for x in group_a_edge_ids)
        b=tuple(_id(x,'group B edge ID') for x in group_b_edge_ids)
        if not a or not b or len(a)*len(b)>MAX_PAIR_PRODUCT:
            raise ValueError('both groups must be nonempty and within the pair budget')
        if len(set(a+b))!=len(a)+len(b) or set(a+b)!=set(graph.edges):
            raise ValueError('edge groups must be disjoint and partition every graph edge')
        self._node_ids=tuple(_id(x,'graph node ID') for x in graph.nodes)
        ids=set(self._node_ids)
        groups=[set(),set()]
        ep=[]
        radii=[]
        row={k:i for i,k in enumerate(self._node_ids)}
        for i,edgeid in enumerate(a+b):
            ed=graph.edges[edgeid]
            if ed.internal_points is not None and len(ed.internal_points):
                raise ValueError('each edge must be straight with no internal points')
            u,v=(_id(ed.node_i,'edge endpoint'),_id(ed.node_j,'edge endpoint'))
            if u==v or not {u,v}.issubset(ids):
                raise ValueError('invalid graph edge endpoints')
            ep.append((row[u],row[v]))
            radii.append(_number(ed.radius,'edge radius in m',lower=5e-8,upper=.025))
            groups[i>=len(a)].update((u,v))
        if groups[0]&groups[1]:
            raise ValueError('the two edge groups must not share nodes')
        self._first_count=len(a)
        self._ep=_seal(np.array(ep,dtype=np.intp))
        self._radii=_seal(np.asarray(radii))
        self._reference=_seal(np.asarray([_vector(graph.nodes[k].position,'graph position') for k in self._node_ids]))
        r=self._reference[self._ep]
        self._length=_seal(np.linalg.norm(r[:,1]-r[:,0],axis=1))
        if np.any(self._length<1e-7) or np.any(self._length>.5):
            raise ValueError('reference segment length must lie in [1e-7, 0.5] m')
        self._k=_number(repulsion_stiffness_J_per_m4,'repulsion stiffness',lower=1e-9,upper=1e12)
        self._w=_number(work_per_pair_length_J_per_m2,'work per pair length',lower=0,upper=1e3)
        self._range=_number(interaction_range_m,'interaction range',lower=1e-8,upper=.025)

    @property
    def node_ids(self):
        return self._node_ids

    def evaluate(self, positions_m=None):
        try:
            _require_gradual_underflow()
        except _SubnormalRoundoffError as exc:
            raise ValueError('interlayer contact requires gradual binary64 underflow in a fresh Python process') from exc
        if positions_m is None:
            q=self._reference
        else:
            if (not isinstance(positions_m,Mapping) or len(positions_m)!=len(self._node_ids)
                    or {_id(k,'position node ID') for k in positions_m}!=set(self._node_ids)):
                raise ValueError('positions must exactly map the snapshotted node IDs')
            q=np.asarray([_vector(positions_m[i],'node position in m') for i in self._node_ids])
        seg=q[self._ep]
        lengths=np.linalg.norm(seg[:,1]-seg[:,0],axis=1)/self._length
        if np.any(lengths<.66) or np.any(lengths>1.25):
            raise ValueError('current/reference edge length is outside [0.66, 1.25]')
        lo,hi=seg.min(axis=1),seg.max(axis=1)
        n=self._first_count
        radii=self._radii[:n,None]+self._radii[None,n:]
        reaches=radii+(self._range if self._w else 0.)
        # Same conservative margin rule as the within-pair panel screen.
        reaches=reaches+64*EPS*np.maximum(reaches,max(float(abs(q).max()),1e-10))
        # A coordinate-separated pair cannot enter the kernel support.
        candidate=np.ones_like(reaches,dtype=bool)
        for k in range(3):
            candidate&=(lo[:n,k,None]-hi[None,n:,k]<=reaches)&(lo[None,n:,k]-hi[:n,k,None]<=reaches)
        out=np.zeros_like(q)
        terms=[]
        split=[]
        used=0
        samples=0
        scanned=0
        pairs,zero_candidates=self._projected_contact_pairs(seg,radii,reaches,lengths,candidate)
        for i,j in pairs:
            k=j+n
            e,f,counts,parts=_pair(
                seg[i],seg[k],radii[i,j],self._range,self._k,self._w,
                (self._length[i],self._length[k]),order=self._order,
                panel_allowance=MAX_PANEL_SCANS-scanned,
                sample_allowance=MAX_QUADRATURE_SAMPLES-samples,
            )
            samples+=self._order**2*counts[0]
            scanned+=counts[1]
            used+=bool(counts[0])
            zero_candidates+=parts==(0.,0.)
            terms.append(e)
            split.append(parts)
            np.add.at(out,self._ep[i],f[:2])
            np.add.at(out,self._ep[k],f[2:])
        energy=math.fsum(terms)
        if not math.isfinite(energy) or not np.isfinite(out).all():
            raise ValueError('interlayer contact result is nonfinite')
        repulsive=math.fsum(r for r,_ in split)
        cohesive=math.fsum(c for _,c in split)
        return InterlayerContactResult(self._node_ids,_seal(out),energy,repulsive,cohesive,
                                       int(candidate.sum()),used,samples,scanned,zero_candidates)


    def _projected_contact_pairs(self, segments, radii, reaches, ratios, candidates):
        """Screen only certified separations; leave input admission to the pair kernel."""
        pairs = np.argwhere(candidates)
        keep = np.ones(len(pairs), dtype=bool)
        n = self._first_count
        # The pair kernel also checks the current/reference norm, using a
        # scalar reduction that can round differently at the admission limits.
        near_limit = (ratios <= 0.66 + 16 * EPS) | (ratios >= 1.25 - 16 * EPS)
        for start in range(0, len(pairs), 4096):
            rows = pairs[start:start + 4096]
            i, j = rows.T
            left, right = segments[i], segments[j + n]
            u = left[:, 1] - left[:, 0]
            v = right[:, 1] - right[:, 0]
            lu = np.linalg.norm(u, axis=1)
            lv = np.linalg.norm(v, axis=1)
            tangent = np.where((lu >= lv)[:, None], u / lu[:, None], v / lv[:, None])
            cross = np.cross(u, v)
            midpoint_offset = ((right[:, 0] - left[:, 0]) +
                               (right[:, 1] - left[:, 1])) * 0.5
            transverse = (midpoint_offset -
                          np.sum(midpoint_offset * tangent, axis=1)[:, None] * tangent)
            axes = np.stack((cross, np.cross(u, cross), np.cross(v, cross), transverse), axis=1)
            norms = np.linalg.norm(axes, axis=2, keepdims=True)
            axes = np.divide(axes, norms, out=np.zeros_like(axes), where=norms > 1e-12)

            # A gap between projected segment intervals is a lower bound on
            # true separation. Skip only with slack for normalization and
            # the two projection reductions (coordinates are bounded by 1 m).
            lp = np.einsum("nij,nkj->nki", left, axes)
            rp = np.einsum("nij,nkj->nki", right, axes)
            gaps = np.maximum(lp.min(axis=2) - rp.max(axis=2),
                              rp.min(axis=2) - lp.max(axis=2))
            take = gaps.max(axis=1) <= reaches[i, j] + 128 * EPS
            take |= near_limit[i] | near_limit[j + n]
            if not self._w:
                # The repulsive model refuses oversized panel counts even
                # on a geometrically separated AABB candidate. Preserve
                # that explicit input check without working on other pairs.
                width = radii[i, j]
                pi = np.ceil(np.nextafter(2.5 * self._length[i] / width, np.inf))
                pj = np.ceil(np.nextafter(2.5 * self._length[j + n] / width, np.inf))
                take |= (pi * pj) > MAX_PANEL_PRODUCT
            keep[start:start + len(rows)] = take
        return pairs[keep], int(np.count_nonzero(~keep))

def _thin_support_coordinates(a, b, outer):
    u = a[1] - a[0]
    v = b[1] - b[0]
    d = v / np.linalg.norm(v)
    off = a[0] - b[0]
    projected_u = np.cross(d, u)
    length_u = np.linalg.norm(u)
    slope = np.linalg.norm(projected_u)
    if slope < 0.25 * length_u:
        return None
    normal = projected_u / slope
    height = abs(normal @ off)
    # Factor the cutoff gap before interval construction if the band is
    # thin enough that reconstructing a norm introduces quantized depths.
    if abs(outer - height) > 1e-8 * outer:
        return None
    # Resolve the very small subtraction using the actual encoded endpoints,
    # not a rounded norm of their difference. This is confined to thin bands.
    p0, p1, q0, q1 = [tuple(Fraction(float(x)) for x in point)
                       for point in (*a, *b)]
    aa = tuple(y - x for x, y in zip(p0, p1))
    bb = tuple(y - x for x, y in zip(q0, q1))
    ab = tuple(x - y for x, y in zip(p0, q0))
    cross = tuple(aa[(i+1)%3]*bb[(i+2)%3] - aa[(i+2)%3]*bb[(i+1)%3]
                  for i in range(3))
    area2 = sum(q*q for q in cross)
    height2 = sum(x*y for x, y in zip(ab, cross))**2 / area2
    center_s = -(np.cross(d, off) @ projected_u) / slope**2
    return height2, center_s, slope, length_u, np.cross(normal, u / length_u)



def _bounded_support_pair(a, b, radius, reach, stiffness, work, lengths,
                          order, panel_allowance, sample_allowance, *, plane=None):
    # Cohesive fallback selection is reference-based. The repulsion-only
    # branch also splits support, with a polynomial interior shortcut.
    u = a[1] - a[0]
    v = b[1] - b[0]
    vb = np.linalg.norm(v)
    d = v / vb
    off = a[0] - b[0]
    outer = radius + reach if work else radius

    def intersections(x, direction, rad):
        size = np.linalg.norm(direction)
        if size == 0.0:
            return ()
        unit = direction / size
        center = -np.dot(unit, x) / size
        perp = np.linalg.norm(np.cross(unit, x))
        cut = (rad - perp) * (rad + perp)
        if cut <= 0.0:
            return ()
        half = math.sqrt(cut) / size
        return center - half, center + half

    projected_u = np.cross(d, u)
    projected_off = np.cross(d, off)
    cutoffs = (radius, outer) if work else (radius,)
    if plane is None:
        plane = _thin_support_coordinates(a, b, outer)
    centered = plane is not None
    if centered:
        height2, center_s, slope, length_u, perpendicular_u = plane
        reserves = {rad: float(Fraction(float(rad))**2 - height2) for rad in cutoffs}

    def roots(center, cut, speed):
        if cut <= 0:
            return ()
        half = math.sqrt(cut) / speed
        lo, hi = center - half, center + half
        if lo == hi and 0. <= center <= 1.:
            raise ValueError("contact support is below the resolved segment parameter range")
        return lo, hi

    split = [0., 1.]
    for rad in cutoffs:
        if centered:
            cut = reserves[rad]
            for endpoint in (off, off - v):
                split.extend(roots(-endpoint @ u / length_u**2,
                                   cut - (endpoint @ perpendicular_u)**2, length_u))
            split.extend(roots(center_s, cut, slope))
        else:
            split.extend(intersections(off, u, rad))
            split.extend(intersections(off-v, u, rad))
            split.extend(intersections(projected_off, projected_u, rad))
    along = np.dot(d, u)
    if along != 0.0:
        shift = np.dot(d, off)
        split.extend((-shift/along, (vb-shift)/along))
    split = sorted({s for s in split if 0 <= s <= 1})
    bands = len(split) - 1
    # Pure repulsion has one band. Its fixed-outer-position energy and
    # nodal-force integrands have degree at most four in the inner variable.
    inner_order = 6 if work else 3
    band_count = 3 if work else 1
    samples = bands * (24 + 48) * band_count * inner_order
    budget_units = math.ceil(samples / order**2)
    if bands > panel_allowance:
        raise ValueError("graph panel-scan budget exhausted; reduce the evaluated region")
    if budget_units * order**2 > min(sample_allowance, MAX_LIVE_SAMPLES):
        raise ValueError("graph quadrature budget exhausted; reduce the evaluated region")
    band_width = reach * (2*radius + reach)
    # Roundoff-sensitive squaring avoided at the two support boundaries.
    def quadrature(level):
        nodes, weights = _support_rule(level)
        inner, iw = _support_rule(inner_order)
        tau = (nodes + 1)*math.pi/2
        curve = (1-np.cos(tau))/2
        jac = (math.pi/4)*np.sin(tau)
        lo, hi = np.asarray(split[:-1]), np.asarray(split[1:])
        s = (lo[:, None]+(hi-lo)[:, None]*curve).ravel()
        ws = ((hi-lo)[:, None]*jac*weights).ravel()
        x = off + s[:, None]*u
        center = x@d / vb
        if centered:
            cross_distance2 = (slope * (s - center_s))**2
        else:
            perp = np.linalg.norm(np.cross(d, x), axis=1)

        def interval(rad):
            if centered:
                width = np.sqrt(np.maximum(0., reserves[rad] - cross_distance2)) / vb
                return np.clip(-width, -center, 1-center), np.clip(width, -center, 1-center)
            width = np.sqrt(np.maximum(0., (rad-perp)*(rad+perp)))/vb
            return np.clip(center-width,0.,1.),np.clip(center+width,0.,1.)

        rlo,rhi = interval(radius)
        if work:
            blo,bhi = interval(outer)
            left = np.stack((blo,rlo,rhi),axis=1)
            right = np.maximum(left,np.stack((rlo,rhi,bhi),axis=1))
        else:
            left, right = rlo[:, None], rhi[:, None]
        half = (right-left)/2
        t = (left+right)[:,:,None]/2 + half[:,:,None]*inner
        if centered:
            planar2 = (t * vb)**2 + cross_distance2[:,None,None]
            t = t + center[:,None,None]
        ds = x[:,None,None,:]-t[:,:,:,None]*v
        norm = np.linalg.norm(ds,axis=-1)
        qdiff = planar2-reserves[radius] if centered else (norm-radius)*(norm+radius)
        pen = np.minimum(qdiff/(2*radius),0.)
        w = ws[:,None,None]*half[:,:,None]*iw*lengths[0]*lengths[1]
        rep = 0.5*stiffness*pen**2
        fp = -stiffness*pen/radius
        if work:
            red = np.clip(qdiff/band_width,0.,1.)
            outer_gap2 = reserves[outer]-planar2 if centered else (outer-norm)*(outer+norm)
            blue = np.clip(outer_gap2/band_width,0.,1.)
            coh = -work*blue**3*(1+3*red+6*red**2)
            fa = -60*work*red**2*blue**2/band_width
        else:
            coh = fa = 0.
        mag = float(np.sum(w*(np.abs(fp)+np.abs(fa))*norm))
        f = ds*((fp+fa)*w)[:,:,:,None]
        fs = np.array([np.einsum('i,ijka->a',1-s,f),np.einsum('i,ijka->a',s,f),
                       -np.einsum('ijk,ijka->a',1-t,f),-np.einsum('ijk,ijka->a',t,f)])
        en = np.array([np.sum(w*rep),np.sum(w*coh)])
        return en,fs,mag
    e0,f0,m0=quadrature(24)
    e,f,mag=quadrature(48)
    # Cancelled signed force does not mean either constituent is resolved.
    if (np.max(abs(e-e0)) > 1e-6*max(float(abs(e).sum()),float(abs(e0).sum()))
            or np.max(abs(f-f0)) > 1e-6*max(mag,m0)):
        raise ValueError("potential contact needs finer support integration; shorten the segments")
    return float(e.sum()),f,(budget_units,bands),(float(e[0]),float(e[1]))


@lru_cache(maxsize=4)
def _support_rule(order):
    return np.polynomial.legendre.leggauss(order)


# Prepared history-dependent friction uses a separate constitutive law from
# the conservative adhesive contact above.
from ._distributed_material_contact import (
    prepare_interlayer_friction, InterlayerFrictionState, InterlayerFrictionResult,
)
