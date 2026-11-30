"""Optional bounded NumPy evaluator for the unchanged affine contact potential.

SOURCE/REFERENCE CANDIDATE; representative trajectories NOT_YET_VALIDATED.
No native simulator, time integration, parameter fitting or history-mode changes.
The unchanged exact/Decimal provider owns every ambiguous or unsupported edge.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np

from ._roundoff import _require_gradual_underflow
from .affine_sphere_contact import (
    AffineSphereContact, ContactRefusal, MIN_LENGTH, MAX_COORDINATE, _id, _require, _vector,
    evaluate_affine_segment,
)


QUADRATURE_ORDERS = (16, 32)
PANEL_BLOCK = 128
PAIR_RTOL = 2e-11
ROOT_WIDTH_RTOL = 1e-10
MIN_DISTANCE_TO_ACTIVE_LENGTH = 1 / 8
MAX_FALLBACK_EDGES = 64
DEFAULT_FALLBACK_EDGES = 8
VALIDATION_STATUS = "SOURCE_REFERENCE_CANDIDATE; REPRESENTATIVE_TRAJECTORIES_NOT_YET_VALIDATED"
_GAUSS = tuple(np.polynomial.legendre.leggauss(n) for n in QUADRATURE_ORDERS)
_EPS = np.finfo(np.float64).eps


# Outward floating intervals for basic IEEE-754 binary64 arithmetic. These
# classify represented inputs; they are not quadrature/force error enclosures.
def _down(x):
    return np.nextafter(x, -np.inf)


def _up(x):
    return np.nextafter(x, np.inf)


def _add(a, b):
    return _down(a[0] + b[0]), _up(a[1] + b[1])


def _sub(a, b):
    return _down(a[0] - b[1]), _up(a[1] - b[0])


def _mul(a, b):
    products = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
    return _down(np.minimum.reduce(products)), _up(np.maximum.reduce(products))


def _div_positive(a, b):
    _require(np.all(b[0] > 0), "interval denominator is not strictly positive")
    quotients = (a[0]/b[0], a[0]/b[1], a[1]/b[0], a[1]/b[1])
    return _down(np.minimum.reduce(quotients)), _up(np.maximum.reduce(quotients))


def _square(a):
    squares = (a[0]*a[0], a[1]*a[1])
    lo = _down(np.minimum(*squares))
    # Intersection with [0,infinity) is exact range information for a square,
    # never a clamp or regularization of the physical distance/force law.
    lo = np.where((a[0] <= 0) & (a[1] >= 0), 0., np.maximum(lo, 0.))
    return lo, _up(np.maximum(*squares))


def _sum3(a):
    return _add(_add((a[0][...,0], a[1][...,0]),
                     (a[0][...,1], a[1][...,1])),
                (a[0][...,2], a[1][...,2]))


def _clip01(a):
    return np.clip(a[0], 0., 1.), np.clip(a[1], 0., 1.)


def _take(a, indices):
    return a[0][indices], a[1][indices]


def _column(a):
    return a[0][:,None], a[1][:,None]


def _sqrt_checked(a):
    """Root brackets with multiplication witnesses, not assumed sqrt accuracy.

    Each proposed lower/upper root is verified by outward interval squaring.
    A failing witness excludes the row from the fast path. This still assumes
    ordinary IEEE binary64 basic operations and gradual subnormal arithmetic.
    """
    _require(np.all(a[0] >= 0), "negative root interval")
    lo = np.where(a[0] == 0., 0., np.maximum(_down(_down(np.sqrt(a[0]))), 0.))
    hi = np.where(a[1] == 0., 0., _up(_up(np.sqrt(a[1]))))
    lo_squared_upper = _square((lo, lo))[1]
    hi_squared_lower = _square((hi, hi))[0]
    good = (((lo == 0.) | (lo_squared_upper <= a[0])) &
            ((hi_squared_lower >= a[1]) | ((hi == 0.) & (a[1] == 0.))) &
            np.isfinite(lo) & np.isfinite(hi))
    return (lo, hi), good


def _assert_ieee_platform():
    try:
        _require_gradual_underflow()
    except ArithmeticError as exc:
        raise ContactRefusal(str(exc)) from exc
    _require(np.dtype(np.float64).itemsize == 8 and _EPS == 2.**-52,
             "requires IEEE binary64 NumPy floats")
    smallest = np.nextafter(np.float64(0.), np.float64(1.))
    _require(smallest > 0. and smallest * 1. == smallest and smallest+smallest > 0. and
             np.nextafter(np.float64(1.), np.inf) == 1.+2.**-52,
             "requires gradual subnormals and IEEE nextafter")


class _ShortSegment(ContactRefusal):
    def __init__(self,row):
        self.row = row
        super().__init__("degenerate or shorter-than-1e-12 metre segment")


def _geometry(a, b, center, sphere_radius, fiber_radius):
    """Batched classified geometry; unresolved rows remain fallback candidates.

    Returns inactive/fast masks and nominal roots only for accepted fast rows.
    No unresolved geometry is ever reclassified as inactive.
    """
    count = len(a)
    zero = np.zeros(count, dtype=np.float64)
    v = _sub((b,b), (a,a))
    vv = _sum3(_square(v))
    minimum2 = _square((np.asarray(MIN_LENGTH), np.asarray(MIN_LENGTH)))
    short = vv[1] < minimum2[0]
    if np.any(short):
        raise _ShortSegment(int(np.flatnonzero(short)[0]))
    length_resolved = vv[0] >= minimum2[1]
    rho = _add((fiber_radius,fiber_radius), (sphere_radius,sphere_radius))

    # Radius-expanded AABB enclosing the entire affine segment. Only strictly
    # exterior centers are rejected; outward expansion encloses exact R+r.
    lower = _down(np.minimum(a,b)-rho[1][:,None])
    upper = _up(np.maximum(a,b)+rho[1][:,None])
    box_outside = np.any((center < lower) | (center > upper), axis=1)
    inactive = box_outside & length_resolved
    fast = np.zeros(count, dtype=bool)
    lo, hi, nominal_t0 = zero.copy(), zero.copy(), zero.copy()
    idx = np.flatnonzero((~box_outside) & length_resolved)
    if len(idx) == 0:
        return inactive, fast, lo, hi, nominal_t0

    vi, vvi, rhoi = _take(v,idx), _take(vv,idx), _take(rho,idx)
    w = _sub((np.broadcast_to(center,a[idx].shape),)*2, (a[idx],a[idx]))
    t0 = _div_positive(_sum3(_mul(w,vi)), vvi)
    nearest = _sub(w, _mul(_column(_clip01(t0)), vi))
    distance2 = _sum3(_square(nearest))
    rho2 = _square(rhoi)
    separated = distance2[0] >= rho2[1]
    active = distance2[1] < rho2[0]
    inactive[idx[separated]] = True
    # Nominal q is never obtained from ww-vw^2/vv, whose cancellation is severe.
    q = _sub(w, _mul(_column(t0), vi))
    h2 = _sum3(_square(q))
    eligible = active & (h2[0] >= minimum2[1]) & (h2[1] < rho2[0])
    sub = np.flatnonzero(eligible)
    if len(sub) == 0:
        return inactive, fast, lo, hi, nominal_t0
    selected = idx[sub]
    t0, vvi, rhoi = _take(t0,sub), _take(vvi,sub), _take(rhoi,sub)
    distance2, h2, rho2 = _take(distance2,sub), _take(h2,sub), _take(rho2,sub)
    half, root_ok = _sqrt_checked(_div_positive(_sub(rho2,h2), vvi))
    lower_root = _clip01(_sub(t0,half))
    upper_root = _clip01(_add(t0,half))
    width = _sub(upper_root,lower_root)
    root_uncertainty = _up((lower_root[1]-lower_root[0])+(upper_root[1]-upper_root[0]))
    span2 = _mul(vvi,_square(width))
    conditioning = distance2[0]*64. >= span2[1]
    distance, distance_ok = _sqrt_checked(distance2)
    penetration_lower = _down(rhoi[0]-distance[1])
    coordinate_scale = np.maximum.reduce((np.max(np.abs(a[selected]),axis=1),
        np.max(np.abs(b[selected]),axis=1), np.full(len(selected),np.max(np.abs(center))), rhoi[1]))
    # Accuracy screens, not rigorous quadrature error bounds. Extremely shallow
    # overlap is referred rather than hidden by an absolute energy tolerance.
    accuracy_guard = penetration_lower > np.maximum(1e-6*rhoi[1], 64.*_EPS*coordinate_scale/1e-9)
    accepted = (root_ok & distance_ok & (width[0] > 0.) & conditioning & accuracy_guard &
                (root_uncertainty <= ROOT_WIDTH_RTOL*width[0]))
    chosen = selected[accepted]
    fast[chosen] = True
    lo[chosen] = (lower_root[0][accepted]+lower_root[1][accepted])/2.
    hi[chosen] = (upper_root[0][accepted]+upper_root[1][accepted])/2.
    nominal_t0[chosen] = (t0[0][accepted]+t0[1][accepted])/2.
    return inactive, fast, lo, hi, nominal_t0


def _quadrature(a, b, center, rho, scale, lower, upper, projection, rule):
    count = len(a)
    split = np.clip(projection, lower, upper)
    parent = np.concatenate((np.arange(count),np.arange(count)))
    left, right = np.concatenate((lower,split)), np.concatenate((split,upper))
    nonempty = right > left
    parent,left,right = parent[nonempty],left[nonempty],right[nonempty]
    energy, sphere, first = np.zeros(count),np.zeros((count,3)),np.zeros((count,3))
    bad = np.zeros(count,dtype=bool)
    abscissae, weights = rule
    v, w = b-a, center-a
    for start in range(0,len(parent),PANEL_BLOCK):
        p = parent[start:start+PANEL_BLOCK]
        half = (right[start:start+PANEL_BLOCK]-left[start:start+PANEL_BLOCK])/2.
        midpoint = (right[start:start+PANEL_BLOCK]+left[start:start+PANEL_BLOCK])/2.
        s = midpoint[:,None]+half[:,None]*abscissae[None,:]
        quadrature_weights = half[:,None]*weights[None,:]
        offset = w[p,None,:]-s[:,:,None]*v[p,None,:]
        distance = np.sqrt(np.sum(offset*offset,axis=2))
        penetration = rho[p,None]-distance
        invalid = np.any((distance <= 0.) | (penetration <= 0.) | ~np.isfinite(distance),axis=1)
        weighted_force = (scale[p,None]*penetration/distance*quadrature_weights)[:,:,None]*offset
        e = np.sum(.5*scale[p,None]*penetration*penetration*quadrature_weights,axis=1)
        fs = np.sum(weighted_force,axis=1)
        fi = -np.sum((1.-s)[:,:,None]*weighted_force,axis=1)
        invalid |= (~np.isfinite(e) | np.any(~np.isfinite(fs),axis=1) |
                    np.any(~np.isfinite(fi),axis=1) | (e <= 0.))
        np.logical_or.at(bad,p,invalid)
        np.add.at(energy,p,e)
        np.add.at(sphere,p,fs)
        np.add.at(first,p,fi)
    return energy,sphere,first,-sphere-first,bad


@dataclass(frozen=True)
class NumpySegmentContact:
    energy: float
    sphere_force: tuple
    first_force: tuple
    second_force: tuple
    active_interval: tuple | None
    geometry_branch: str
    quadrature_relative_difference: float | None
    method: str


@dataclass(frozen=True)
class NumpyGraphContact:
    energy: float
    sphere_force: tuple
    node_forces: dict
    edge_results: dict
    statistics: dict
    validation_status: str = VALIDATION_STATUS


@dataclass(frozen=True)
class NumpyContactCoverage:
    total: int
    inactive: int
    fast: int
    reference: int


@dataclass(frozen=True)
class NumpyContactSummary:
    """Explicitly requested compact output; all physical edges are accounted.

    node_forces has rows in node_ids order and immutable detached byte storage.
    The schema describes output semantics, not native compatibility or a
    certified bound on the quadrature error. Per-edge diagnostics are omitted
    only by the explicit evaluate_summary_array request.
    """
    energy: float
    sphere_force: tuple
    node_forces: np.ndarray
    node_ids: tuple
    physical_edge_ids: tuple
    coverage: NumpyContactCoverage
    schema: str = 'affine_contact_summary/1'
    edge_diagnostics: str = 'omitted_by_explicit_summary_request'
    validation_status: str = VALIDATION_STATUS


class NumpyAffineSphereContact:
    """Optional same-law provider with a bounded reference fallback.

    Input/output ownership and stable physical IDs follow AffineSphereContact.
    max_reference_edges is a performance/domain cap, not permission to omit an
    interaction: exceeding it refuses the entire evaluation before fallback.
    """
    def __init__(self, graph, *, sphere_radius, kappa, reference_lengths, units,
                 max_reference_edges=DEFAULT_FALLBACK_EDGES):
        _assert_ieee_platform()
        _require(isinstance(max_reference_edges, Integral) and
                 not isinstance(max_reference_edges,bool) and
                 0 <= max_reference_edges <= MAX_FALLBACK_EDGES,
                 "max_reference_edges must be an integer in [0,64]")
        self._reference = AffineSphereContact(graph, sphere_radius=sphere_radius,
            kappa=kappa, reference_lengths=reference_lengths, units=units)
        self._fallback_cap = int(max_reference_edges)
        self._physical_edge_ids = tuple(e.edge_id for e in self.physical_edges)
        row = {nid:i for i,nid in enumerate(self.node_ids)}
        self._first = np.array([row[e.node_i] for e in self.physical_edges],dtype=np.intp)
        self._second = np.array([row[e.node_j] for e in self.physical_edges],dtype=np.intp)
        self._radii = np.array([e.fiber_radius for e in self.physical_edges])
        self._lengths = np.array([e.reference_length for e in self.physical_edges])
        for value in (self._first,self._second,self._radii,self._lengths):
            value.setflags(write=False)

    @property
    def node_ids(self): return self._reference.node_ids
    @property
    def physical_edges(self): return self._reference.physical_edges
    @property
    def sphere_radius(self): return self._reference.sphere_radius
    @property
    def kappa(self): return self._reference.kappa
    @property
    def units(self): return self._reference.units

    def evaluate(self, positions, center):
        _assert_ieee_platform()  # thread arithmetic modes can change after setup
        _require(isinstance(positions,Mapping), "positions must be a stable integer node-ID mapping")
        for key in positions:
            _id(key,"positions node ID")
        _require(set(positions) == set(self.node_ids), "positions must exactly map snapshotted node IDs")
        points = np.asarray([_vector(positions[nid],f"position[{nid}]") for nid in self.node_ids],dtype=np.float64).reshape((-1,3))
        center = np.asarray(_vector(center,"center"),dtype=np.float64)
        return self._evaluate_points(points,center,summary=False)

    def evaluate_summary_array(self, positions, *, node_ids, center):
        """Explicit compact array result; default mapping diagnostics unchanged.

        Require exact native-float64 ndarray XYZ rows and a strict integer ID
        tuple in the provider's exact order. Noncontiguous arrays are accepted
        through a detached C-order copy. No dtype/endian conversion or ID
        permutation is implicit. Empty graphs require shape (0,3).
        """
        _assert_ieee_platform()
        _require(type(node_ids) is tuple, "summary node_ids must be an ordered tuple")
        ids = tuple(_id(nid,"summary node ID") for nid in node_ids)
        _require(len(set(ids)) == len(ids), "summary node IDs must be unique")
        _require(ids == self.node_ids, "summary node ID order must exactly match the snapshot")
        _require(type(positions) is np.ndarray,
                 "summary positions must be an exact unmasked ndarray")
        _require(positions.dtype == np.dtype(np.float64) and positions.dtype.isnative,
                 "summary positions must have native float64 dtype; no implicit cast")
        _require(positions.shape == (len(ids),3), "summary positions must have shape (N,3)")
        points = np.array(positions,copy=True,order='C')
        _require(np.all(np.isfinite(points)), "summary positions must be finite")
        _require(np.all(np.abs(points) <= MAX_COORDINATE),
                 "summary positions exceed the +/-1 metre coordinate domain")
        center = np.asarray(_vector(center,"center"),dtype=np.float64)
        return self._evaluate_points(points,center,summary=True)

    def _evaluate_points(self, points, center, *, summary):
        # Both public inputs use this identical computation, acceptance,
        # bounded fallback, scatter and aggregate-summation path.
        count = len(self.physical_edges)
        a,b = points[self._first],points[self._second]
        with np.errstate(over='ignore',under='ignore',divide='ignore',invalid='ignore'):
            try:
                inactive, fast, lo, hi, projection = _geometry(a,b,center,self.sphere_radius,self._radii)
            except _ShortSegment as exc:
                raise ContactRefusal(f"physical edge {self.physical_edges[exc.row].edge_id}: {exc}") from exc
            idx = np.flatnonzero(fast)
            energy = np.zeros(count)
            sphere,first,second = np.zeros((count,3)),np.zeros((count,3)),np.zeros((count,3))
            pair_error = np.zeros(count)
            if len(idx):
                # Geometry underflow is interval-enclosed. Physical quadrature
                # underflow is different: even a tiny transverse component
                # cannot silently vanish. Include the common scale and every
                # sample product, not merely final energy/force arrays.
                try:
                    with np.errstate(under='raise'):
                        common = (a[idx],b[idx],center,self.sphere_radius+self._radii[idx],
                            self.kappa*self._lengths[idx],lo[idx],hi[idx],projection[idx])
                        low = _quadrature(*common,_GAUSS[0])
                        high = _quadrature(*common,_GAUSS[1])
                except FloatingPointError:
                    # The affected ufunc batch is not diagnosed edge by edge.
                    # Conservatively refer every attempted row, counting all
                    # of them against the same immutable fallback cap.
                    fast[idx] = False
                    idx = np.empty(0,dtype=np.intp)
            if len(idx):
                force_scale = np.maximum.reduce(tuple(np.max(np.abs(x),axis=1) for x in high[1:4]))
                e_error = np.abs(high[0]-low[0])/high[0]
                f_error = np.maximum.reduce(tuple(np.max(np.abs(x-y),axis=1)
                    for x,y in zip(high[1:4],low[1:4])))/force_scale
                error = np.maximum(e_error,f_error)
                accepted = (~low[4] & ~high[4] & np.isfinite(error) &
                            (error <= PAIR_RTOL) & (force_scale > 0.))
                fast[idx[~accepted]] = False
                accepted_ids = idx[accepted]
                for dest,source in zip((energy,sphere,first,second),high[:4]):
                    dest[accepted_ids] = source[accepted]
                pair_error[accepted_ids] = error[accepted]
        fallback = np.flatnonzero(~inactive & ~fast)
        _require(len(fallback) <= self._fallback_cap,
                 f"reference fallback cap exceeded: {len(fallback)} > {self._fallback_cap}; no partial forces")
        exact = {}
        for j in fallback:
            edge = self.physical_edges[j]
            try:
                result = evaluate_affine_segment(a[j],b[j],center,sphere_radius=self.sphere_radius,
                    fiber_radius=edge.fiber_radius,kappa=self.kappa,reference_length=edge.reference_length)
            except ContactRefusal as exc:
                raise ContactRefusal(f"physical edge {edge.edge_id}: {exc}") from exc
            exact[j] = result
            energy[j],sphere[j],first[j],second[j] = result.energy,result.sphere_force,result.first_force,result.second_force
        nodal = np.zeros((len(self.node_ids),3))
        np.add.at(nodal,self._first,first)
        np.add.at(nodal,self._second,second)
        total_energy = math.fsum(energy)
        total_sphere = tuple(math.fsum(sphere[:,k]) for k in range(3))
        _require(math.isfinite(total_energy) and all(math.isfinite(x) for x in total_sphere)
                 and np.all(np.isfinite(nodal)), "aggregate contact output must remain finite")
        inactive_count,fast_count = int(np.count_nonzero(inactive)),int(np.count_nonzero(fast))
        reference_count = len(fallback)
        _require(inactive_count+fast_count+reference_count == count and not np.any(inactive & fast),
                 "internal physical edge coverage mismatch")
        if summary:
            immutable_forces = np.frombuffer(nodal.tobytes(order='C'),dtype=np.float64).reshape(nodal.shape)
            return NumpyContactSummary(total_energy,total_sphere,immutable_forces,self.node_ids,
                self._physical_edge_ids,NumpyContactCoverage(count,inactive_count,fast_count,reference_count))
        results = {}
        for j,edge in enumerate(self.physical_edges):
            if j in exact:
                r = exact[j]
                interval,branch,method,estimate = r.active_interval,r.geometry_branch,'exact_decimal_fallback',None
            elif inactive[j]:
                interval,branch,method,estimate = None,'inactive_or_tangent','outward_geometry',None
            else:
                interval,branch,method,estimate = (float(lo[j]),float(hi[j])),'noncollinear','gauss16_32',float(pair_error[j])
            results[edge.edge_id] = NumpySegmentContact(float(energy[j]),tuple(sphere[j]),tuple(first[j]),tuple(second[j]),
                interval,branch,estimate,method)
        return NumpyGraphContact(total_energy,total_sphere,
            {nid:tuple(float(x) for x in nodal[i]) for i,nid in enumerate(self.node_ids)},results,
            dict(edges=count,fast_edges=fast_count,
                 proven_inactive_edges=inactive_count,reference_edges=reference_count,
                 panel_block=PANEL_BLOCK,orders=QUADRATURE_ORDERS))
