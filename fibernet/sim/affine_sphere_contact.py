"""Optional conservative affine-segment / sphere soft contact, SI units.

Source/reference candidate only; representative-scene NOT_YET_VALIDATED.
This is an instantaneous potential evaluator, not an integrator or beam solver.
No native simulator, package import, graph mutation, fitting, or hidden defaults.
See docs/AFFINE_SPHERE_CONTACT.md for its deliberately bounded domain.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import math
from numbers import Integral, Real


MIN_LENGTH = 1e-12
MAX_COORDINATE = 1.0
MAX_RADIUS = 0.01
MAX_REFERENCE_LENGTH = 1.0
MAX_KAPPA = 1e18
MAX_EDGES = 10000
MAX_NODES = 20000
DECIMAL_PRECISIONS = (80, 120)
PRECISION_AGREEMENT = 2e-12
VALIDATION_STATUS = "SOURCE_REFERENCE_ONLY; REPRESENTATIVE_SCENE_NOT_YET_VALIDATED"


class ContactRefusal(ValueError):
    """The entire requested evaluation is unsupported; no partial forces exist."""


def _require(condition, message):
    if not condition:
        raise ContactRefusal(message)


def _number(value, label, *, lower=None, upper=None, positive=False):
    _require(isinstance(value, Real) and not isinstance(value, bool),
             f"{label} must be a finite real scalar")
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ContactRefusal(f"{label} is outside binary64") from exc
    _require(math.isfinite(value), f"{label} must be finite")
    _require(not positive or value > 0, f"{label} must be positive")
    _require(lower is None or value >= lower, f"{label} below supported minimum")
    _require(upper is None or value <= upper, f"{label} above supported maximum")
    return value


def _vector(value, label):
    try:
        _require(len(value) == 3, f"{label} must have exactly three coordinates")
        result = tuple(_number(x, label) for x in value)
    except TypeError as exc:
        raise ContactRefusal(f"{label} must be a three-vector") from exc
    _require(all(abs(x) <= MAX_COORDINATE for x in result),
             f"{label} exceeds the +/-1 metre coordinate domain")
    return result


def _id(value, label):
    _require(isinstance(value, Integral) and not isinstance(value, bool),
             f"{label} must be an integer stable ID")
    return int(value)


@dataclass(frozen=True)
class SegmentContact:
    energy: float
    sphere_force: tuple[float, float, float]
    first_force: tuple[float, float, float]
    second_force: tuple[float, float, float]
    active_interval: tuple[float, float] | None
    geometry_branch: str
    precision_relative_difference: float


@dataclass(frozen=True)
class PhysicalEdge:
    edge_id: int
    node_i: int
    node_j: int
    fiber_radius: float
    reference_length: float


@dataclass(frozen=True)
class GraphContact:
    energy: float
    sphere_force: tuple[float, float, float]
    node_forces: dict[int, tuple[float, float, float]]
    edge_results: dict[int, SegmentContact]
    validation_status: str = VALIDATION_STATUS


def _fraction_decimal(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def _geometry(a, b, center, sphere_radius, fiber_radius):
    # Same exact represented-input projection and predicates as reference_contact.
    A, B, C = (tuple(Fraction(x) for x in p) for p in (a, b, center))
    v = tuple(y - x for x, y in zip(A, B))
    w = tuple(y - x for x, y in zip(A, C))
    vv = sum(x * x for x in v)
    _require(vv >= Fraction(MIN_LENGTH) ** 2,
             "degenerate or shorter-than-1e-12 metre segment")
    vw = sum(x * y for x, y in zip(v, w))
    t0 = vw / vv
    t = min(Fraction(1), max(Fraction(0), t0))
    distance2 = sum((x - t * y) ** 2 for x, y in zip(w, v))
    q = tuple(x - t0 * y for x, y in zip(w, v))
    h2 = sum(x * x for x in q)
    rho = Fraction(sphere_radius) + Fraction(fiber_radius)
    active = distance2 < rho * rho
    if active:
        _require(h2 == 0 or h2 >= Fraction(MIN_LENGTH) ** 2,
                 "active near-collinear line: 0 < h < 1e-12 metre is unsupported; "
                 "exact h=0 has a separate analytic limit")
    return v, vv, t0, q, h2, rho, active


def _primitive_evaluation(geometry, reference_length, kappa, precision):
    v, vv, t0, q, h2, rho, _ = geometry
    with localcontext() as context:
        context.prec = precision
        D = _fraction_decimal
        length = D(vv).sqrt()
        t0d, h2d, rhod = D(t0), D(h2), D(rho)
        h = h2d.sqrt()
        half = D((rho * rho - h2) / vv).sqrt()
        # Clipping is the exact finite-segment domain, not singularity clamping.
        lo, hi = max(Decimal(0), t0d - half), min(Decimal(1), t0d + half)
        _require(lo < hi, "active interval unresolved at bounded Decimal precision")
        unit = tuple(D(x) / length for x in v)
        qd = tuple(D(x) for x in q)

        def primitives(s):
            y = length * (s - t0d)
            distance = (y * y + h2d).sqrt()
            if h2:
                # Signed-asinh form from the authorized independent primitive.
                z = abs(y) / h
                asinh = (z + (z * z + 1).sqrt()).ln()
                if y < 0:
                    asinh = -asinh
                j0 = rhod * asinh - y
                h2asinh = h2d * asinh
            else:
                # At h=0 q=0 exactly: never evaluate divergent J0 or 0*infinity.
                j0 = Decimal(0)
                h2asinh = Decimal(0)
            p = (rhod * rhod + h2d) * y + y ** 3 / 3 - rhod * (
                y * distance + h2asinh)
            j1 = rhod * distance - y * y / 2
            j2 = rhod * (y * distance - h2asinh) / 2 - y ** 3 / 3
            return p, j0, j1, j2

        delta = tuple(y - x for x, y in zip(primitives(lo), primitives(hi)))
        scale = Decimal(kappa) * Decimal(reference_length) / length
        energy = scale * delta[0] / 2
        _require(energy > 0, "active energy unresolved or nonpositive; no clamp allowed")
        sphere = tuple(scale * (qk * delta[1] - ek * delta[2])
                       for qk, ek in zip(qd, unit))
        # s=t0+y/L; retain the global parent endpoint shape functions exactly.
        weighted = tuple(t0d * f + scale / length * (qk * delta[2] - ek * delta[3])
                         for f, qk, ek in zip(sphere, qd, unit))
        second = tuple(-x for x in weighted)
        first = tuple(-f - g for f, g in zip(sphere, second))
        values = (energy,) + sphere + first + second
        _require(all(x.is_finite() for x in values), "nonfinite analytic result")
        return values, (lo, hi)


def evaluate_affine_segment(a, b, center, *, sphere_radius, fiber_radius,
                            kappa, reference_length):
    """Evaluate U and -grad(U) with fixed Lref, radii and kappa.

    a, b and center are instantaneous SI-metre three-vectors. The potential is
    .5*kappa*Lref*integral_0^1 max(sphere_radius+fiber_radius-|center-x(s)|,0)^2 ds.
    Endpoint forces use (1-s),s. No velocities, time step, adhesion or viscosity.
    A refusal invalidates the entire call; callers must stop rather than skip it.
    """
    a, b, center = _vector(a, "a"), _vector(b, "b"), _vector(center, "center")
    sphere_radius = _number(sphere_radius, "sphere_radius", positive=True,
                            lower=MIN_LENGTH, upper=MAX_RADIUS)
    fiber_radius = _number(fiber_radius, "fiber_radius", lower=0, upper=MAX_RADIUS)
    kappa = _number(kappa, "kappa (N/m^2)", positive=True, upper=MAX_KAPPA)
    reference_length = _number(reference_length, "fixed reference_length (m)",
                               lower=MIN_LENGTH, upper=MAX_REFERENCE_LENGTH)
    geometry = _geometry(a, b, center, sphere_radius, fiber_radius)
    if not geometry[-1]:
        zero = (0.0, 0.0, 0.0)
        return SegmentContact(0.0, zero, zero, zero, None, "inactive_or_tangent", 0.0)
    low, _ = _primitive_evaluation(geometry, reference_length, kappa, DECIMAL_PRECISIONS[0])
    high, interval = _primitive_evaluation(geometry, reference_length, kappa, DECIMAL_PRECISIONS[1])
    # Precision agreement is a bounded numerical diagnostic, not a rigorous interval
    # proof. Unit-separated scales prevent comparing joules against newtons.
    force_scale = max(abs(x) for x in high[1:])
    differences = []
    for i, (left, right) in enumerate(zip(low, high)):
        scale = high[0] if i == 0 else force_scale
        if scale:
            difference = abs(left - right) / scale
            _require(difference <= Decimal(PRECISION_AGREEMENT),
                     "80/120-digit precision agreement failed; numerical refusal")
            differences.append(float(difference))
        else:
            _require(left == right, "zero-scale force disagreement")
    values = tuple(float(x) for x in high)
    _require(all(math.isfinite(x) for x in values), "binary64 output overflow")
    _require(all(x != 0 or y == 0 for x, y in zip(values, high)),
             "nonzero analytic output underflows binary64")
    bounds = tuple(float(x) for x in interval)
    _require(bounds[0] < bounds[1], "active interval unrepresentable in binary64")
    return SegmentContact(values[0], values[1:4], values[4:7], values[7:10], bounds,
                          "exact_collinear_limit" if geometry[4] == 0 else "noncollinear",
                          max(differences, default=0.0))


class AffineSphereContact:
    """Snapshot a StructureGraph's physical-edge identities and fixed parameters.

    This optional provider does not attach itself to any solver. Evaluation takes
    an explicit mapping of instantaneous node positions, never infers index order,
    and returns detached force data for an explicit pre-step adapter.
    Existing nonempty internal-point geometry is refused: it is not an affine
    endpoint-only beam representation. Rebuild explicitly after topology changes.
    """

    def __init__(self, graph, *, sphere_radius, kappa, reference_lengths, units):
        _require(type(units) is str and units == "SI",
                 "explicit units='SI' declaration required; no implicit unit conversion")
        metadata = getattr(graph, "metadata", {})
        _require(isinstance(metadata, Mapping), "graph metadata must be a mapping")
        if "units" in metadata:
            declared = metadata["units"]
            _require(type(declared) is str and declared in ("SI", "SI: m, kg, s, N"),
                     "graph metadata units contradict SI or are unrecognized")
        if "length_unit" in metadata:
            _require(type(metadata["length_unit"]) is str and metadata["length_unit"] == "m",
                     "graph metadata length_unit must be exactly 'm'")
        _require(hasattr(graph, "nodes") and hasattr(graph, "edges"),
                 "graph must expose StructureGraph nodes and physical edges")
        _require(isinstance(graph.nodes, Mapping) and isinstance(graph.edges, Mapping),
                 "graph nodes and edges must be stable-ID mappings")
        _require(len(graph.nodes) <= MAX_NODES and len(graph.edges) <= MAX_EDGES,
                 "source provider graph cap exceeded (20000 nodes, 10000 edges)")
        self._node_ids = tuple(_id(x, "node ID") for x in graph.nodes)
        for nid, node in graph.nodes.items():
            _require(hasattr(node, "node_id") and _id(node.node_id, "node.node_id") == nid,
                     "node key and node_id disagree")
        _require(isinstance(reference_lengths, Mapping), "reference_lengths must map physical edge IDs")
        for key in reference_lengths:
            _id(key, "reference_lengths edge ID")
        _require(set(reference_lengths) == set(graph.edges),
                 "reference_lengths must exactly cover physical edge IDs")
        self._sphere_radius = _number(sphere_radius, "sphere_radius", positive=True,
                                      lower=MIN_LENGTH, upper=MAX_RADIUS)
        self._kappa = _number(kappa, "kappa (N/m^2)", positive=True, upper=MAX_KAPPA)
        edges = []
        for key, edge in graph.edges.items():
            eid, ei = _id(key, "edge key"), _id(edge.edge_id, "edge ID")
            _require(eid == ei, "physical edge key and edge_id disagree")
            ni, nj = _id(edge.node_i, "node_i"), _id(edge.node_j, "node_j")
            _require(ni in graph.nodes and nj in graph.nodes and ni != nj,
                     "physical edge has invalid or identical endpoint IDs")
            internal = getattr(edge, "internal_points", None)
            _require(internal is None or len(internal) == 0,
                     "nonempty internal_points: endpoint-only affine model required")
            radius = _number(edge.radius, "fiber_radius", lower=0, upper=MAX_RADIUS)
            length = _number(reference_lengths[key], "fixed reference_length (m)",
                             lower=MIN_LENGTH, upper=MAX_REFERENCE_LENGTH)
            edges.append(PhysicalEdge(eid, ni, nj, radius, length))
        self._physical_edges = tuple(edges)

    @property
    def units(self):
        return "SI"

    @property
    def node_ids(self):
        return self._node_ids

    @property
    def physical_edges(self):
        return self._physical_edges

    @property
    def sphere_radius(self):
        return self._sphere_radius

    @property
    def kappa(self):
        return self._kappa

    def evaluate(self, positions, center):
        _require(isinstance(positions, Mapping), "positions must be a stable integer node-ID mapping")
        for key in positions:
            _id(key, "positions node ID")
        _require(set(positions) == set(self._node_ids),
                 "positions must exactly map the snapshotted graph node IDs")
        points = {nid: _vector(positions[nid], f"position[{nid}]") for nid in self._node_ids}
        center = _vector(center, "center")
        contributions = {nid: [[], [], []] for nid in self._node_ids}
        results = {}
        for edge in self._physical_edges:
            try:
                result = evaluate_affine_segment(points[edge.node_i], points[edge.node_j], center,
                    sphere_radius=self._sphere_radius, fiber_radius=edge.fiber_radius,
                    kappa=self._kappa, reference_length=edge.reference_length)
            except ContactRefusal as exc:
                raise ContactRefusal(f"physical edge {edge.edge_id}: {exc}") from exc
            results[edge.edge_id] = result
            for nid, force in ((edge.node_i, result.first_force), (edge.node_j, result.second_force)):
                for axis, value in enumerate(force):
                    contributions[nid][axis].append(value)
        node_forces = {nid: tuple(math.fsum(axis) for axis in axes)
                       for nid, axes in contributions.items()}
        return GraphContact(math.fsum(r.energy for r in results.values()),
            tuple(math.fsum(r.sphere_force[k] for r in results.values()) for k in range(3)),
            node_forces, results)
