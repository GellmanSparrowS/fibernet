"""Experimental conservative quintic interface, SI. Native integration CLOSED.

Copyright (c) 2026 FiberNet Contributors. MIT; see retained LICENSE.
Original compact constitutive implementation; no LAMMPS source incorporated.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import math
import struct
from ._roundoff import _require_gradual_underflow
from .affine_sphere_contact import (
    AffineSphereContact, ContactRefusal, _require, _number, _vector,
    _geometry, evaluate_affine_segment, MIN_LENGTH, _id,
)
MODEL = 'experimental_conservative_quintic_interface/1'
MAX_EVALUATIONS = 32769
MAX_DEPTH = 18
MAX_GRAPH_EVALUATIONS = 262144
REL_DIAGNOSTIC = 2e-10
# These are bounded synthetic source domains, not calibrated material values.
MAX_WORK_PER_LENGTH = 1.0  # J/m
MIN_RANGE = 1e-9
MAX_RANGE = 0.01


def _safe(value):
    bits = struct.unpack('>Q', struct.pack('>d', value))[0]
    exponent, fraction = (bits >> 52) & 2047, bits & ((1 << 52)-1)
    _require(exponent != 2047 and not (exponent == 0 and fraction),
             'nonfinite or nonzero subnormal output; entire evaluation refused')
    return value


def _scaled(value, scale):
    result=_safe(value*scale)
    _require(value == 0 or scale == 0 or result != 0, 'nonzero product underflows to zero')
    return result


def _parameters(work_per_length, interaction_range):
    return (_safe(_number(work_per_length, 'work_per_length (J/m)', lower=0,
                    upper=MAX_WORK_PER_LENGTH)),
            _number(interaction_range, 'interaction_range (m)',
                    lower=MIN_RANGE, upper=MAX_RANGE))


def cohesive_density(gap, work_per_length, interaction_range):
    """Return density J/m and derivative N/m, with exact constant branches."""
    w, ell = _parameters(work_per_length, interaction_range)
    g = _number(gap, 'surface gap (m)')
    if w == 0 or g >= ell:
        return 0.0, 0.0
    if g <= 0:
        return -w, 0.0
    t = g / ell
    # Factored nonnegative complement avoids subtracting almost equal ones.
    complement = (1-t)**3 * (1+3*t+6*t*t)
    derivative=t*t*(1-t)*(1-t)
    _require(0<t<1 and complement>0 and derivative>0, 'interior cohesive density unresolved')
    return _scaled(-complement,w), _scaled(derivative,30*w/ell)


@dataclass(frozen=True)
class CohesiveSegment:
    energy: float
    repulsive_energy: float
    cohesive_energy: float
    sphere_force: tuple
    first_force: tuple
    second_force: tuple
    cohesive_sphere_force: tuple
    cohesive_first_force: tuple
    cohesive_second_force: tuple
    quadrature_evaluations: int
    diagnostic_error: float
    model: str = MODEL


@dataclass(frozen=True)
class CohesiveGraph:
    energy: float
    sphere_force: tuple
    node_forces: dict
    edge_results: dict
    model: str = MODEL

    @property
    def repulsive_energy(self):
        return math.fsum(edge.repulsive_energy for edge in self.edge_results.values())

    @property
    def cohesive_energy(self):
        return math.fsum(edge.cohesive_energy for edge in self.edge_results.values())

    @property
    def cohesive_sphere_force(self):
        """Net signed cohesive force vector, excluding soft repulsion."""
        return tuple(math.fsum(e.cohesive_sphere_force[k] for e in self.edge_results.values())
                     for k in range(3))


def _partition(a, b, center, sphere_radius, fiber_radius, ell):
    geometry = _geometry(a, b, center, sphere_radius, fiber_radius)
    v, vv, t0, q, h2, rho, active = geometry
    near = min(Fraction(1), max(Fraction(0), t0))
    d2 = h2 + vv*(near-t0)**2
    _require(d2 >= rho*rho/4, 'positive adhesion requires segment distance >= rho/2')
    points = {0.0, 1.0}
    represented_roots = {}
    if 0 < t0 < 1:
        points.add(float(t0))
    with localcontext() as ctx:
        ctx.prec = 80
        def dec(x): return Decimal(x.numerator)/Decimal(x.denominator)
        for radius in (rho, rho+Fraction(ell)):
            discriminant = (radius*radius-h2)/vv
            if discriminant <= 0:
                continue
            half = dec(discriminant).sqrt()
            for root in (dec(t0)-half, dec(t0)+half):
                if 0 < root < 1:
                    represented = float(root)
                    _require(0 < represented < 1, 'unresolved integration boundary')
                    _require(represented not in represented_roots,
                             'distinct integration boundaries collapse in binary64')
                    represented_roots[represented]=root
                    points.add(represented)
    points = sorted(points)
    _require(all(y>x for x,y in zip(points,points[1:])), 'unresolved partition')
    # Convert exact represented-input relative vectors once; avoid cancellation
    # from absolute interpolated coordinates under a large common translation.
    A,C=(tuple(Fraction(x) for x in z) for z in (a,center))
    relative=tuple(float(y-x) for x,y in zip(A,C))
    direction=tuple(float(x) for x in v)
    scale=max(abs(x) for x in relative+direction+(float(rho),))
    _require(32*math.ulp(scale) <= ell*1e-11,
             'geometry/range conditioning refusal; refinement cannot repair input arithmetic')
    return points,relative,direction,float(rho)


def _integrate(function, points, remaining=None):
    """Adaptive vector Simpson, normalized components; diagnostic, not enclosure."""
    count = 0
    def at(x):
        nonlocal count
        if remaining is not None:
            _require(type(remaining) is list and len(remaining)==1 and type(remaining[0]) is int
                     and 0<remaining[0]<=MAX_GRAPH_EVALUATIONS, 'graph quadrature cap')
            remaining[0]-=1
        count += 1
        _require(count <= MAX_EVALUATIONS, 'quadrature evaluation cap')
        values = tuple(function(x))
        _require(len(values)==7 and all(math.isfinite(v) for v in values), 'integrand')
        return values
    def sim(a,b,fa,fm,fb):
        return tuple((b-a)*(x+4*y+z)/6 for x,y,z in zip(fa,fm,fb))
    def rec(a,b,fa,fm,fb,whole,tol,depth):
        m=(a+b)/2; lm=(a+m)/2; rm=(m+b)/2
        _require(a<lm<m<rm<b, 'quadrature coordinate resolution')
        fl,fr=at(lm),at(rm)
        left,right=sim(a,m,fa,fl,fm),sim(m,b,fm,fr,fb)
        refined=tuple(x+y for x,y in zip(left,right))
        error=max(abs(x-y)/15 for x,y in zip(refined,whole))
        if error <= tol:
            return tuple(x+(x-y)/15 for x,y in zip(refined,whole)),error
        _require(depth < MAX_DEPTH, 'quadrature depth cap')
        l,le=rec(a,m,fa,fl,fm,left,tol/2,depth+1)
        r,re=rec(m,b,fm,fr,fb,right,tol/2,depth+1)
        return tuple(x+y for x,y in zip(l,r)),le+re
    pieces=[]; errors=[]
    for a,b in zip(points,points[1:]):
        fa,fm,fb=at(a),at((a+b)/2),at(b)
        value,error=rec(a,b,fa,fm,fb,sim(a,b,fa,fm,fb),REL_DIAGNOSTIC*(b-a),0)
        pieces.append(value);errors.append(error)
    return tuple(math.fsum(p[k] for p in pieces) for k in range(7)),count,math.fsum(errors)


def evaluate_cohesive_segment(a,b,center,*,sphere_radius,fiber_radius,kappa,
                               reference_length,work_per_length,interaction_range,_remaining=None):
    w,ell=_parameters(work_per_length,interaction_range)
    # Exact old function/result/domain at zero strength; no extra geometry checks.
    if w == 0:
        return evaluate_affine_segment(a,b,center,sphere_radius=sphere_radius,
            fiber_radius=fiber_radius,kappa=kappa,reference_length=reference_length)
    _require_gradual_underflow()
    a,b,center=(_vector(p,n) for p,n in ((a,'a'),(b,'b'),(center,'center')))
    baseline=evaluate_affine_segment(a,b,center,sphere_radius=sphere_radius,
        fiber_radius=fiber_radius,kappa=kappa,reference_length=reference_length)
    # Baseline validated physical parameters; normalize exactly as its conversion.
    length=float(reference_length)
    points,relative,direction,radius=_partition(a,b,center,float(sphere_radius),float(fiber_radius),ell)
    def normalized(s):
        r=tuple(math.fsum((u,-s*v)) for u,v in zip(relative,direction))
        d=math.sqrt(math.fsum(y*y for y in r))
        _require(d>0, 'undefined radial direction')
        g=d-radius
        if g <= 0: return (-1.,0.,0.,0.,0.,0.,0.)
        if g >= ell: return (0.,)*7
        t=g/ell; shape=(1-t)**3*(1+3*t+6*t*t)
        derivative=30*t*t*(1-t)*(1-t)
        _require(0<t<1 and shape>0 and derivative>0, 'interior cohesive integrand unresolved')
        endpoint=tuple(derivative*y/d for y in r)
        return (-shape,)+tuple((1-s)*y for y in endpoint)+tuple(s*y for y in endpoint)
    values,count,error=_integrate(normalized,points,_remaining)
    work=_scaled(w,length);energy=_scaled(values[0],work);scale=_safe(work/ell)
    first=tuple(_scaled(y,scale) for y in values[1:4])
    second=tuple(_scaled(y,scale) for y in values[4:7])
    sphere=tuple(_safe(-math.fsum((x,y))) for x,y in zip(first,second))
    _require(-w*length*(1+REL_DIAGNOSTIC*4) <= energy <= 0, 'cohesive energy bound')
    def add(left,right):return tuple(_safe(math.fsum((x,y))) for x,y in zip(left,right))
    return CohesiveSegment(_safe(math.fsum((baseline.energy,energy))),baseline.energy,energy,
        add(baseline.sphere_force,sphere),add(baseline.first_force,first),
        add(baseline.second_force,second),sphere,first,second,count,error)


def _as_cohesive_result(result):
    """Lift a purely repulsive edge without changing its energy or force."""
    if isinstance(result, CohesiveSegment):
        return result
    zero = (0., 0., 0.)
    return CohesiveSegment(result.energy, result.energy, 0.,
                           result.sphere_force, result.first_force, result.second_force,
                           zero, zero, zero, 0, 0.)


class ConservativeCohesiveInterface:
    """Own an existing immutable graph snapshot; no duplicate graph/integrator."""
    def __init__(self,graph,*,sphere_radius,kappa,reference_lengths,units,
                 work_per_length,interaction_range):
        self.work_per_length,self.interaction_range=_parameters(work_per_length,interaction_range)
        self.reference=AffineSphereContact(graph,sphere_radius=sphere_radius,kappa=kappa,
            reference_lengths=reference_lengths,units=units)
    def _has_adhesion(self):
        return self.work_per_length > 0.

    def _work_for_edge(self, edge_id):
        return self.work_per_length

    def evaluate(self,positions,center):
        if not self._has_adhesion():
            return self.reference.evaluate(positions,center)
        # Reuse the complete baseline input/ID validation before collecting output.
        _require(isinstance(positions, Mapping), "positions must be a stable integer node-ID mapping")
        for key in positions:
            _id(key, "positions node ID")
        _require(set(positions) == set(self.reference.node_ids),
                 "positions must exactly map the snapshotted graph node IDs")
        points = {nid: _vector(positions[nid], f"position[{nid}]") for nid in self.reference.node_ids}
        center = _vector(center, "center")
        results={}; remaining=[MAX_GRAPH_EVALUATIONS]
        contributions={nid:[[],[],[]] for nid in self.reference.node_ids}
        for e in self.reference.physical_edges:
            result=evaluate_cohesive_segment(points[e.node_i],points[e.node_j],center,
                sphere_radius=self.reference.sphere_radius,fiber_radius=e.fiber_radius,
                kappa=self.reference.kappa,reference_length=e.reference_length,
                work_per_length=self._work_for_edge(e.edge_id),
                interaction_range=self.interaction_range,_remaining=remaining)
            result = _as_cohesive_result(result)
            results[e.edge_id]=result
            for nid,force in ((e.node_i,result.first_force),(e.node_j,result.second_force)):
                for k,value in enumerate(force):contributions[nid][k].append(value)
        return CohesiveGraph(_safe(math.fsum(r.energy for r in results.values())),
            tuple(_safe(math.fsum(r.sphere_force[k] for r in results.values())) for k in range(3)),
            {nid:tuple(_safe(math.fsum(v)) for v in axes) for nid,axes in contributions.items()},results)
