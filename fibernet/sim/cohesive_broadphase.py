"""Optional broadphase accelerator for the unchanged conservative cohesive API.

Same constitutive model and scalar candidate evaluator; no new quadrature, force
law, integrator, native adapter or default activation. Source candidate only.
Copyright (c) 2026 FiberNet Contributors. MIT; see retained LICENSE.
"""
from collections.abc import Mapping
import math
import struct
from types import MappingProxyType

from .affine_sphere_contact import _id, _require, _vector, MIN_LENGTH, ContactRefusal
from .cohesive_interface import (
    ConservativeCohesiveInterface, CohesiveSegment, CohesiveGraph,
    evaluate_cohesive_segment, MAX_GRAPH_EVALUATIONS, REL_DIAGNOSTIC,
    _safe, _scaled, _as_cohesive_result,
)

ACCELERATOR = 'cohesive_scalar_outward_broadphase/1'


def _bits(value):
    _require(type(value) is float, 'fixed scalar parameter type changed')
    return struct.pack('>d', value)


def _backend():
    # Zero strength never reaches this import or the NumPy platform checks.
    import numpy as np
    from . import affine_sphere_contact_numpy as interval
    return np, interval


def _immutable(np, values, dtype):
    array = np.asarray(values, dtype=dtype)
    return np.frombuffer(array.tobytes(order='C'), dtype=dtype)


def _nearest_mode(np):
    # Runtime operands prevent constant folding. Never change the arithmetic mode.
    one = float(1)
    half = math.ldexp(one, -53)
    two = math.ldexp(one, -51)
    scalar = one + half == one and one + 3*half == one + two
    n_one, n_half, n_two = map(np.float64, (one, half, two))
    vector = n_one + n_half == n_one and n_one + 3*n_half == n_one + n_two
    return bool(scalar and vector)


def _zero_result(w, length, ell):
    # Retain scalar scale underflow/subnormal refusals even for distant edges.
    work = _scaled(w, length)
    _safe(work / ell)
    zero = (0.0, 0.0, 0.0)
    negative_zero = (-0.0, -0.0, -0.0)
    _require(-w*length*(1+REL_DIAGNOSTIC*4) <= 0.0, 'cohesive energy bound')
    return CohesiveSegment(0.0, 0.0, 0.0, zero, zero, zero,
                           negative_zero, zero, zero, 0, 0.0)


def _reserve_zero(remaining, count):
    # Charge the exact 5/10 logical samples that scalar Simpson would consume.
    # This preserves its graph-cap refusal; reported actual work remains zero.
    _require(type(count) is int and count in (5, 10), 'zero-panel sample charge')
    _require(remaining[0] >= count, 'graph quadrature cap')
    remaining[0] -= count


def _zero_candidates(np, interval, a, b, center, radius, radii, ell):
    """Return a conservative zero mask and scalar logical sample charges.

    All additions used for expanded support are outward rounded. The padding
    covers scalar normalized(s) rounding, not a change to physical radii.
    Unresolved length, conditioning or partition arithmetic stays scalar.
    See NUMERICS.md for the IEEE binary64/sqrt assumption and bound.
    """
    count = len(a)
    if count == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.intp)
    v = interval._sub((b, b), (a, a))
    w = interval._sub((np.broadcast_to(center, a.shape),)*2, (a, a))
    rho = interval._add((radii, radii), (radius, radius))
    scale = np.maximum.reduce((np.max(np.abs(v[0]), axis=1),
        np.max(np.abs(v[1]), axis=1), np.max(np.abs(w[0]), axis=1),
        np.max(np.abs(w[1]), axis=1), rho[1]))
    conditioned = np.asarray([32*math.ulp(float(x)) <= ell*1e-11
                              for x in scale], dtype=bool)
    magnitude = np.maximum.reduce((np.max(np.abs(a), axis=1),
        np.max(np.abs(b), axis=1), np.full(count, np.max(np.abs(center))),
        radii, np.full(count, max(MIN_LENGTH, ell, radius))))
    padding = np.asarray([64*math.ulp(4*float(x)) for x in magnitude])
    expanded_radius = float(interval._add((radius, radius), (ell, ell))[1])
    expanded_radii = interval._add((radii, radii), (padding, padding))[1]
    if not (math.isfinite(expanded_radius) and all(np.all(np.isfinite(x))
            for x in (*v, *w, *rho, scale, magnitude, padding, expanded_radii))):
        return np.zeros(count, dtype=bool), np.zeros(count, dtype=np.intp)
    inactive, _, _, _, _ = interval._geometry(
        a, b, center, expanded_radius, expanded_radii)
    chosen = np.flatnonzero(inactive & conditioned)
    zero = np.zeros(count, dtype=bool)
    charges = np.zeros(count, dtype=np.intp)
    if not len(chosen):
        return zero, charges
    vi, wi = interval._take(v, chosen), interval._take(w, chosen)
    vv = interval._sum3(interval._square(vi))
    projection = interval._div_positive(interval._sum3(interval._mul(wi, vi)), vv)
    finite = (np.isfinite(vv[0]) & np.isfinite(vv[1]) &
              np.isfinite(projection[0]) & np.isfinite(projection[1]))
    outside = finite & ((projection[1] <= 0.) | (projection[0] >= 1.))
    # A safe interior interval proves the rounded projection and every initial
    # Simpson quarter point are distinct. Tiny/near-one panels stay scalar.
    inside = finite & (projection[0] >= 2.**-500) & (projection[1] <= 1.-2.**-40)
    zero[chosen] = outside | inside
    charges[chosen[outside]] = 5
    charges[chosen[inside]] = 10
    return zero, charges


class BroadphaseCohesiveInterface:
    """Opt-in accelerator returning the original scalar cohesive result types.

    The owned scalar provider and immutable graph snapshot remain fixed. Public
    configuration replacement is refused. Hostile private-buffer mutation or
    frozen-object bypass is outside the existing trusted-provider contract.
    Every call reclassifies detached current positions; no activity/force cache
    survives a moving pose. The default scalar class is untouched.
    """
    def __init__(self, graph, *, sphere_radius, kappa, reference_lengths, units,
                 work_per_length, interaction_range):
        self._initialize(ConservativeCohesiveInterface(graph,
            sphere_radius=sphere_radius, kappa=kappa,
            reference_lengths=reference_lengths, units=units,
            work_per_length=work_per_length, interaction_range=interaction_range))

    def _initialize(self, scalar):
        self._scalar = scalar
        ref = scalar.reference
        self._binding = (self._scalar, ref, ref.node_ids, ref.physical_edges,
                         self._parameter_bits(), ref.units)
        self._cache = None
        self._cache_identity = None
        self.last_call_statistics = None

    @property
    def reference(self):
        return self._scalar.reference

    @property
    def work_per_length(self):
        return self._scalar.work_per_length

    @property
    def interaction_range(self):
        return self._scalar.interaction_range

    def _parameter_bits(self):
        return tuple(_bits(x) for x in (self.reference.sphere_radius,
            self.reference.kappa, self.work_per_length, self.interaction_range))

    def _verify_binding(self):
        scalar, ref, nodes, edges, parameters, units = self._binding
        _require(self._scalar is scalar and self.reference is ref and
            ref.node_ids is nodes and ref.physical_edges is edges and
            self._parameter_bits() == parameters and ref.units == units and
            self._cache is self._cache_identity, 'fixed cohesive configuration changed')

    def _arrays(self, np):
        if self._cache is None:
            row = {nid: i for i, nid in enumerate(self.reference.node_ids)}
            edges = self.reference.physical_edges
            self._cache = (
                _immutable(np, [row[e.node_i] for e in edges], np.intp),
                _immutable(np, [row[e.node_j] for e in edges], np.intp),
                _immutable(np, [e.fiber_radius for e in edges], np.float64),
            )
            self._cache_identity = self._cache
        return self._cache

    def evaluate(self, positions, center):
        self.last_call_statistics = None
        self._verify_binding()
        if not self._scalar._has_adhesion():
            return self._scalar.evaluate(positions, center)
        try:
            np, interval = _backend()
            interval._assert_ieee_platform()
        except (ImportError, ArithmeticError, ContactRefusal):
            result = self._scalar.evaluate(positions, center)
            self._verify_binding()
            return result
        if not _nearest_mode(np):
            # Insufficient fast-path arithmetic assumptions do not expand the
            # scalar refusal domain. Its unchanged evaluator owns this case.
            result = self._scalar.evaluate(positions, center)
            self._verify_binding()
            return result
        _require(isinstance(positions, Mapping), 'positions must be a stable integer node-ID mapping')
        for key in positions:
            _id(key, 'positions node ID')
        ref = self.reference
        _require(set(positions) == set(ref.node_ids),
                 'positions must exactly map the snapshotted graph node IDs')
        points = {nid: _vector(positions[nid], f'position[{nid}]') for nid in ref.node_ids}
        center = _vector(center, 'center')
        array = np.asarray([points[nid] for nid in ref.node_ids], dtype=np.float64).reshape((-1, 3))
        first, second, radii = self._arrays(np)
        try:
            with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
                # Use the affine provider's outward-rounded inactive proof for
                # dry edges; only wet edges need cohesive support and charges.
                wet = np.asarray([self._scalar._work_for_edge(edge.edge_id) > 0.
                                  for edge in ref.physical_edges], dtype=bool)
                if np.all(wet):
                    zeros, charges = _zero_candidates(np, interval, array[first], array[second],
                        np.asarray(center), ref.sphere_radius, radii, self.interaction_range)
                else:
                    dry = ~wet
                    zeros = np.zeros(len(first), dtype=bool)
                    charges = np.zeros(len(first), dtype=np.intp)
                    zeros[wet], charges[wet] = _zero_candidates(np, interval, array[first[wet]],
                        array[second[wet]], np.asarray(center), ref.sphere_radius, radii[wet],
                        self.interaction_range)
                    zeros[dry] = interval._geometry(array[first[dry]], array[second[dry]],
                        np.asarray(center), ref.sphere_radius, radii[dry])[0]
        except (ArithmeticError, ContactRefusal):
            # Even a vector-path refusal is decided by the original scalar path.
            result = self._scalar.evaluate(positions, center)
            self._verify_binding()
            return result
        remaining = [MAX_GRAPH_EVALUATIONS]
        results = {}
        contributions = {nid: [[], [], []] for nid in ref.node_ids}
        skipped = 0
        for j, edge in enumerate(ref.physical_edges):
            work = self._scalar._work_for_edge(edge.edge_id)
            if zeros[j] and work > 0.:
                _reserve_zero(remaining, int(charges[j]))
                result = _zero_result(work, edge.reference_length, self.interaction_range)
                skipped += 1
            elif zeros[j]:
                # The scalar dry edge would return an all-positive-zero
                # CohesiveSegment. It consumes no cohesive Simpson charge.
                zero = (0., 0., 0.)
                result = CohesiveSegment(0., 0., 0., zero, zero, zero, zero, zero, zero, 0, 0.)
                # Historical statistics count only cohesive zero-panel skips.
            else:
                result = evaluate_cohesive_segment(points[edge.node_i], points[edge.node_j], center,
                    sphere_radius=ref.sphere_radius, fiber_radius=edge.fiber_radius,
                    kappa=ref.kappa, reference_length=edge.reference_length,
                    work_per_length=work, interaction_range=self.interaction_range,
                    _remaining=remaining)
            result = _as_cohesive_result(result)
            results[edge.edge_id] = result
            for nid, force in ((edge.node_i, result.first_force), (edge.node_j, result.second_force)):
                for k, value in enumerate(force):
                    contributions[nid][k].append(value)
        output = CohesiveGraph(_safe(math.fsum(r.energy for r in results.values())),
            tuple(_safe(math.fsum(r.sphere_force[k] for r in results.values())) for k in range(3)),
            {nid: tuple(_safe(math.fsum(v)) for v in axes) for nid, axes in contributions.items()}, results)
        self._verify_binding()
        interval._assert_ieee_platform()
        _require(_nearest_mode(np), 'arithmetic rounding mode changed during evaluation')
        self.last_call_statistics = MappingProxyType(dict(
            accelerator=ACCELERATOR, total_edges=len(results), proven_zero_edges=skipped,
            scalar_edges=len(results)-skipped, actual_quadrature_evaluations=sum(
                r.quadrature_evaluations for r in results.values()),
            scalar_logical_sample_charge=MAX_GRAPH_EVALUATIONS-remaining[0]))
        return output
