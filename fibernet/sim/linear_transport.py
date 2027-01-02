"""Steady scalar electrical transport with explicit edge conductances.

The model is an ideal resistor graph: equipotential junctions, constant
nonnegative conductances, and prescribed node voltages. Geometry and material
properties do not determine conductance. No transient or mechanical coupling.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from inspect import signature
import json
import math
import numbers
import warnings

import numpy as np
import scipy
from scipy.linalg import lstsq
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, MatrixRankWarning, cg, spsolve

from fibernet.core.structure_graph import StructureGraph, _reject_temporal_values
from fibernet.units import LENGTH_FACTORS
from ._transport_graph import transport_graph_snapshot
from ._roundoff import upper_sum, upper_product, evaluation_ulp
from ._roundoff import _require_gradual_for_subnormal, _SubnormalRoundoffError

class FloatingComponentError(ValueError):
    """At least one conducting component has no prescribed voltage."""


class TransportSolveError(RuntimeError):
    """Sparse solve or its independent conservation checks failed."""


def _identifier(value, label):
    if (isinstance(value, (bool, np.bool_, np.datetime64, np.timedelta64)) or
            not isinstance(value, (int, np.integer)) or
            value < 0 or value > np.iinfo(np.int64).max):
        raise ValueError(f'{label} must be a nonnegative integer ID fitting int64')
    return int(value)


def _number(value, label, nonnegative=False):
    if isinstance(value, (bool, np.bool_, np.datetime64, np.timedelta64)) or not isinstance(value, numbers.Real):
        raise ValueError(f'{label} must be a real number, not bool or a temporal value')
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f'{label} must be finite' + (' and nonnegative' if nonnegative else ''))
    try:
        _require_gradual_for_subnormal(value)
    except _SubnormalRoundoffError as exc:
        raise ValueError(f'{label}: nonzero subnormal input requires gradual underflow') from exc
    if nonnegative and value < 0:
        raise ValueError(f'{label} must be finite' + (' and nonnegative' if nonnegative else ''))
    return value


def _voltage_identity(value):
    # NumPy mixed scalar equality can first round an integer to a float.
    # Exact ratios also compare different scalar representations of one value.
    unsupported = (
        'prescribed voltage must be a Python or NumPy integer or float, or a Fraction'
    )
    if isinstance(value, (bool, np.bool_, np.timedelta64)):
        raise ValueError(unsupported)
    if isinstance(value, (int, np.integer)):
        return int(value), 1
    if isinstance(value, Fraction):
        return value.numerator, value.denominator
    if isinstance(value, (float, np.floating)):
        try:
            return value.as_integer_ratio()
        except (OverflowError, ValueError) as exc:
            raise ValueError('prescribed voltage must be finite') from exc
    raise ValueError(unsupported)


def _voltage_as_binary64(value, identity, nid):
    loss_message = (
        f'prescribed voltage for node {nid} cannot be represented exactly as binary64; '
        'shift the voltage reference before conversion or pass an intentionally rounded float'
    )
    try:
        narrowed = float(value)
    except OverflowError as exc:
        raise ValueError(loss_message) from exc
    if not math.isfinite(narrowed) or identity != narrowed.as_integer_ratio():
        raise ValueError(loss_message)
    return _number(narrowed, 'prescribed voltage')


def _metadata(value):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError('model_metadata must be a JSON dictionary')
    def keys(item):
        if isinstance(item, dict):
            if any(not isinstance(k, str) for k in item):
                raise ValueError('metadata keys must be strings')
            for v in item.values(): keys(v)
        elif isinstance(item, (list, tuple)):
            for v in item: keys(v)
    keys(value)
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (ValueError, TypeError) as exc:
        raise ValueError('model_metadata must contain finite JSON data') from exc


def _readonly(value, dtype=None):
    a = np.array(value, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class LinearTransportResult:
    """Detached electrical fields with explicit stable-ID ordering.

    Current is positive node_i→node_j. Injection is positive supplied into the
    network. Boundary injections are reactions, not free-node residuals.
    """
    node_ids: np.ndarray
    edge_ids: np.ndarray
    endpoints_by_id: np.ndarray
    conductance_S: np.ndarray
    voltage_V: np.ndarray
    current_A: np.ndarray
    node_injection_A: np.ndarray
    edge_power_W: np.ndarray
    prescribed_voltage_V: dict
    free_node_residual_A: float
    global_current_balance_A: float
    dissipated_power_W: float
    boundary_power_W: float
    provenance: dict
    status: str = 'converged'

    def to_dict(self):
        """Return detached JSON-ready fields; no mechanical quantities implied."""
        return {
            'schema': 'fibernet-linear-conductance-1', 'status': self.status,
            'node_ids': self.node_ids.tolist(), 'edge_ids': self.edge_ids.tolist(),
            'endpoints_by_id': self.endpoints_by_id.tolist(),
            'conductance_S': self.conductance_S.tolist(),
            'voltage_V': self.voltage_V.tolist(), 'current_A': self.current_A.tolist(),
            'node_injection_A': self.node_injection_A.tolist(),
            'edge_power_W': self.edge_power_W.tolist(),
            'prescribed_voltage_V': {str(k): v for k, v in self.prescribed_voltage_V.items()},
            'free_node_residual_A': self.free_node_residual_A,
            'global_current_balance_A': self.global_current_balance_A,
            'dissipated_power_W': self.dissipated_power_W,
            'boundary_power_W': self.boundary_power_W,
            'provenance': _metadata(self.provenance),
        }


def solve_linear_transport(graph, conductance_S, dirichlet_voltage_V, *,
                           length_unit, model_metadata=None, rtol=1e-10,
                           current_atol_A=0.0, power_atol_W=0.0, solver="direct"):
    """Solve a supplied resistor network with fixed nodal voltages.

    The default ``solver="direct"`` preserves the SciPy sparse direct path.
    ``solver="amg-cg"`` uses optional PyAMG with bounded resources and
    additional component energy/KCL diagnostics; it is not a pointwise error
    certificate. The same existing current and power checks apply.

    ``conductance_S`` maps every stable edge ID to a finite nonnegative value.
    Zero means inactive, and still has an output row with exactly zero current.
    A nonzero NumPy floating or Fraction conductance must not round to zero
    on binary64 conversion. Conductance is otherwise rounded as usual.
    ``dirichlet_voltage_V`` is an iterable of ``(stable node ID, voltage)``
    pairs (or a mapping). Conflicting duplicate pairs raise; identical pairs
    coalesce. Voltages must be Python or NumPy integers or floats, or
    `fractions.Fraction` values, exactly representable in binary64.
    If two voltages differ below that
    precision at their absolute level, shift the reference in the original
    precision before passing them. Every positive-conductance component,
    including singleton nodes, must have a prescribed voltage; unanchored
    components raise explicitly.

    Node rows are sorted by ID; edge rows follow graph insertion order. Values
    and geometry are copied, never rescaled. ``length_unit`` declares geometric
    provenance only; conductance remains caller-provided in S. Parallel members
    remain separate rows and contribute additively to the nodal equations.
    Each driven component is solved relative to the point in its prescribed
    voltage interval closest to zero. Absolute voltages are restored before
    computing currents and powers; conservation checks use the local gauge
    for solver roundoff. Unrepresentable restored fields are refused.
    """
    if not isinstance(length_unit, str) or length_unit not in {'m', 'cm', 'mm', 'um', 'nm'}:
        raise ValueError('declare geometry length_unit: m, cm, mm, um or nm')
    if not isinstance(solver, str) or solver not in ("direct", "amg-cg"):
        raise ValueError("finite transport solver must be direct or amg-cg")
    accelerated = solver == "amg-cg"
    if accelerated:
        from . import _finite_transport_amg as amg
        if isinstance(graph, StructureGraph):
            amg.admit_size(len(graph.nodes), len(graph.edges))
    rtol = _number(rtol, 'rtol', True)
    current_atol_A = _number(current_atol_A, 'current_atol_A', True)
    power_atol_W = _number(power_atol_W, 'power_atol_W', True)
    meta = _metadata(model_metadata)
    node_ids, edge_ids, positions, endpoints = transport_graph_snapshot(graph)
    rows = {nid: i for i, nid in enumerate(node_ids)}
    if not isinstance(conductance_S, Mapping):
        raise ValueError('conductance_S must map every stable edge ID to its conductance')
    supplied = {}
    for key, value in conductance_S.items():
        eid = _identifier(key, 'conductance edge ID')
        narrowed = _number(value, 'conductance', True)
        # Only an actual zero may remove an active edge. Keep the usual
        # binary64 rounding for nonzero values and the ordinary float fast path.
        if narrowed == 0.0 and (
                (isinstance(value, Fraction) and value.numerator != 0) or
                (isinstance(value, np.floating) and value.as_integer_ratio()[0] != 0)):
            raise ValueError(f'conductance for edge {eid}: nonzero input rounds to zero in binary64')
        supplied[eid] = narrowed
    if set(supplied) != set(edge_ids):
        raise ValueError('conductance keys must match graph edge IDs exactly (no missing or unknown IDs)')
    g = np.asarray([supplied[i] for i in edge_ids], dtype=np.float64)
    conn = np.array([(rows[a], rows[b]) for a, b in endpoints], dtype=np.int64).reshape(-1, 2)
    supplied_voltages = {}
    pairs = dirichlet_voltage_V.items() if isinstance(dirichlet_voltage_V, Mapping) else dirichlet_voltage_V
    try:
        for pair in pairs:
            if len(pair) != 2:
                raise ValueError('Dirichlet entries must be (node ID, voltage) pairs')
            nid, value = pair
            nid = _identifier(nid, 'Dirichlet node ID')
            identity = _voltage_identity(value)
            if nid not in rows:
                raise ValueError('Dirichlet node ID does not exist')
            if nid in supplied_voltages and identity != supplied_voltages[nid][1]:
                raise ValueError(f'conflicting prescribed voltages for node {nid}')
            supplied_voltages[nid] = (value, identity)
    except TypeError as exc:
        raise ValueError('Dirichlet input must contain (node ID, voltage) pairs') from exc
    prescribed = {nid: _voltage_as_binary64(value, identity, nid)
                  for nid, (value, identity) in supplied_voltages.items()}
    n, e = len(node_ids), len(edge_ids)
    if accelerated:
        amg.admit(n, g)
    active_edge_rows = np.flatnonzero(g > 0)
    active = conn[active_edge_rows]
    adjacency = coo_matrix((np.ones(len(active)),
                           (active[:, 0], active[:, 1])), shape=(n, n)).tocsr()
    component_count, labels = connected_components(adjacency, directed=False)
    anchored = {int(labels[rows[nid]]) for nid in prescribed}
    floating = [nid for nid in node_ids if int(labels[rows[nid]]) not in anchored]
    if floating:
        raise FloatingComponentError(f'positive-conductance components lack a voltage anchor; node IDs: {floating}')
    B = coo_matrix((np.tile([1., -1.], e),
                    (np.repeat(np.arange(e), 2), conn.ravel())), shape=(e, n)).tocsr()
    with np.errstate(over='ignore', invalid='ignore'):
        L = (B.T @ diags(g, dtype=np.float64) @ B).tocsc()
    if not np.isfinite(L.data).all():
        raise TransportSolveError('conductance assembly overflowed')
    is_fixed = np.zeros(n, dtype=bool)
    is_fixed[[rows[nid] for nid in prescribed]] = True
    free = np.flatnonzero(~is_fixed)
    provider = amg.require_amg() if accelerated else None
    solve_diagnostics = []
    exact_constant_components = all_fixed_components = 0
    v = np.zeros(n, dtype=np.float64)
    for nid, value in prescribed.items(): v[rows[nid]] = value
    # Keep the actual solved gauge. An arbitrary common-mode potential must
    # not inflate the allowed free-node KCL error after absolute restoration.
    local_v = np.zeros(n, dtype=np.float64)
    # Independent components are solved independently. A component with one
    # prescribed potential value has the exact constant solution, avoiding
    # roundoff-only currents in heterogeneous equipotential networks.
    # Group once, retaining the same node and edge order within each component.
    def component_groups(row_ids, row_labels):
        cuts = np.cumsum(np.bincount(row_labels, minlength=component_count))[:-1]
        return np.split(row_ids[np.argsort(row_labels, kind='stable')], cuts)

    component_rows = component_groups(np.arange(n), labels)
    component_edges = component_groups(active_edge_rows, labels[active[:, 0]])
    for members in component_rows:
        held = is_fixed[members]
        component_fixed = members[held]
        component_free = members[~held]
        if not len(component_free):
            all_fixed_components += 1
            # No solve is needed, but use the same gauge for diagnostics.
            values = v[members]
            reference = min(max(0., float(values.min())), float(values.max()))
            local_v[members] = values - reference if reference else values
            continue
        values = v[component_fixed]
        if np.all(values == values[0]):
            v[component_free] = values[0]
            exact_constant_components += 1
            continue
        # A local reference avoids solving for a common-mode offset. Keep
        # zero in the interval when endpoints straddle it, avoiding overflow
        # from subtracting opposite-sign boundary values.
        solve_reference = min(max(0., float(values.min())), float(values.max()))
        boundary_values = values - solve_reference if solve_reference else values
        local_v[component_fixed] = boundary_values
        rhs = -L[component_free, :][:, component_fixed] @ boundary_values
        if not np.isfinite(rhs).all():
            raise TransportSolveError('Dirichlet right-hand side overflowed')
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', MatrixRankWarning)
                system = L[component_free, :][:, component_free]
                if accelerated:
                    free_voltage, diagnostics = amg.solve(system, rhs, provider)
                    solve_diagnostics.append(dict(
                        component_representative_id=int(node_ids[members[0]]),
                        **diagnostics))
                else:
                    free_voltage = spsolve(system, rhs, use_umfpack=False)
        except (MatrixRankWarning, RuntimeError, ValueError) as exc:
            raise TransportSolveError('sparse transport solve failed') from exc
        local_v[component_free] = free_voltage
        with np.errstate(over='ignore', invalid='ignore'):
            v[component_free] = free_voltage + solve_reference if solve_reference else free_voltage
    with np.errstate(over='ignore', invalid='ignore'):
        dv = B @ v
        endpoint_bits = v[conn].view(np.uint64)
        distinct = ((endpoint_bits[:, 0] != endpoint_bits[:, 1]) &
                    (((endpoint_bits[:, 0] | endpoint_bits[:, 1]) & 0x7fffffffffffffff) != 0))
        if np.any((g > 0) & (dv == 0) & distinct):
            raise TransportSolveError('nonzero voltage difference is not representable')
        q = np.zeros(e, dtype=np.float64)
        q[g > 0] = g[g > 0] * dv[g > 0]
        edge_power = np.zeros(e, dtype=np.float64)
        edge_power[g > 0] = q[g > 0] * dv[g > 0]
        injection = np.asarray(B.T @ q)
        power = float(np.sum(edge_power))
        boundary_power = 0.0  # populated from stable component-local powers below
    if not all(np.isfinite(x).all() for x in (v, q, injection, edge_power, power, boundary_power)):
        raise TransportSolveError('nonfinite transport output')
    # Nonzero driven currents and dissipations must be normal float64 values.
    # Reject underflow (including subnormals with unreliable relative precision)
    # rather than certifying invented zero fields.
    driven = (g > 0) & (dv != 0)
    tiny = np.finfo(np.float64).tiny
    if np.any(np.abs(q[driven]) < tiny):
        raise TransportSolveError('current underflow: nonzero driven current is not normally representable')
    if np.any(edge_power[driven] < tiny):
        raise TransportSolveError('power underflow: nonzero dissipation is not normally representable')
    residual = float(np.max(np.abs(injection[free]))) if len(free) else 0.
    balance = float(np.sum(injection))
    incident_current = np.asarray(abs(B).T @ np.abs(q))
    # The 32*eps backward-residual margin uses the component-local solve
    # gauge. Evaluation roundoff is separately estimated from the returned
    # edge fields. Inaccurate absolute restoration cannot enlarge the budget.
    try:
        budgets = None
        if e >= 16384:
            from ._transport_roundoff import finite_roundoff_budgets
            try:
                budgets = finite_roundoff_budgets(conn, g, local_v, dv, q, rtol, current_atol_A)
            except ArithmeticError:
                # Preserve the original validator and its precise error behavior.
                budgets = None
        if budgets is not None:
            node_limits, solve_allowance, evaluation_allowance = budgets
        else:
            edge_evaluation = [upper_sum([upper_product(float(g[j]), evaluation_ulp(dv[j])),
                                         evaluation_ulp(q[j])]) if g[j] else 0.0 for j in range(e)]
            node_limits = np.zeros(n)
            solve_allowance = np.zeros(n)
            evaluation_allowance = np.zeros(n)
            u = np.finfo(float).eps / 2
            incident_rows = [[] for _ in range(n)]
            for j, (a, b) in enumerate(conn):
                incident_rows[a].append(j); incident_rows[b].append(j)
            for i, incident in enumerate(incident_rows):
                local_scale = upper_sum(upper_product(float(g[j]), upper_sum([abs(float(local_v[a])), abs(float(local_v[b]))]))
                                        for j in incident for a, b in [conn[j]])
                solve_allowance[i] = upper_product(32*np.finfo(float).eps, local_scale)
                ku = upper_product(len(incident), u)
                if ku >= 1:
                    raise ArithmeticError('nodal accumulation budget is not representable')
                gamma = math.nextafter(ku/math.nextafter(1-ku, -math.inf), math.inf) if ku else 0.0
                current_scale = upper_sum(abs(float(q[j])) for j in incident)
                evaluation_allowance[i] = upper_sum([upper_sum(edge_evaluation[j] for j in incident),
                    upper_product(gamma, current_scale)])
                node_limits[i] = upper_sum([current_atol_A, upper_product(rtol, current_scale),
                                           solve_allowance[i], evaluation_allowance[i]])
    except _SubnormalRoundoffError as exc:
        raise TransportSolveError(str(exc)) from exc
    except ArithmeticError as exc:
        raise TransportSolveError('local conservation scale overflowed') from exc
    if np.any(np.abs(injection[free]) > node_limits[free]):
        raise TransportSolveError('node-local current conservation tolerance failed (component-local gauge)')
    component_checks = []
    for members, edges in zip(component_rows, component_edges):
        component_fixed = members[is_fixed[members]]
        component_power = float(np.sum(edge_power[edges]))
        # A reference shift avoids cancellation from arbitrary voltage offsets.
        reference = v[component_fixed[0]]
        supplied_power = float(np.dot(v[component_fixed]-reference, injection[component_fixed]))
        component_balance = float(np.sum(injection[members]))
        current_limit = current_atol_A + rtol * float(np.sum(np.abs(injection[component_fixed])))
        power_limit = power_atol_W + rtol * max(abs(component_power), abs(supplied_power))
        if not all(np.isfinite(x) for x in (component_power, supplied_power, component_balance, current_limit, power_limit)):
            raise TransportSolveError('component conservation scale overflowed')
        if abs(component_balance) > current_limit or abs(component_power-supplied_power) > power_limit:
            raise TransportSolveError('component-local current conservation or power balance tolerance failed')
        component_checks.append(dict(node_ids=[node_ids[i] for i in members],
                                     current_balance_A=component_balance,
                                     current_limit_A=current_limit,
                                     dissipated_power_W=component_power,
                                     reference_shifted_boundary_power_W=supplied_power,
                                     power_limit_W=power_limit))
    boundary_power = math.fsum(item['reference_shifted_boundary_power_W']
                               for item in component_checks)
    if not np.isfinite(boundary_power):
        raise TransportSolveError('summed boundary power overflowed')
    binding = dict(node_ids=node_ids, edge_ids=edge_ids, endpoints=endpoints,
                   conductance_S=g.tolist(), prescribed_voltage_V=sorted(prescribed.items()),
                   coordinates=positions.tolist(), length_unit=length_unit)
    fingerprint = hashlib.sha256(json.dumps(binding, sort_keys=True, allow_nan=False).encode()).hexdigest()
    provenance = dict(model_kind='steady-linear-electrical-conductance',
                      validation_contract='transport-roundoff-2',
                      assumptions=['ideal equipotential junctions', 'supplied constant edge conductance',
                                   'no distributed sources or transient storage'],
                      conductance_source='caller supplied; no geometry or material inference',
                      length_unit=length_unit, geometry_conversion='none',
                      units={'conductance': 'S', 'voltage': 'V', 'current': 'A', 'power': 'W'},
                      boundary_power_convention='sum of component reference-shifted boundary supply',
                      solver='scipy.sparse.linalg.spsolve; use_umfpack=False; component-local voltage reference',
                      scipy_version=scipy.__version__, input_sha256=fingerprint,
                      tolerances=dict(rtol=rtol, current_atol_A=current_atol_A,
                                      power_atol_W=power_atol_W),
                      achieved_limits=dict(node_current_A=node_limits.tolist(), components=component_checks,
                                           roundoff_factor=32*np.finfo(float).eps,
                                           solve_roundoff_A=solve_allowance.tolist(),
                                           field_evaluation_roundoff_A=evaluation_allowance.tolist(),
                                           roundoff_coordinates='component-local solved voltage',
                                           roundoff_scope='engineering backward-residual margin; not forward accuracy'),
                      model_metadata=meta)
    if accelerated:
        try:
            dual = amg.dual_diagnostics(conn, g, v, q, edge_power, injection, is_fixed,
                                       labels, node_limits, component_count)
        except ValueError as exc:
            raise TransportSolveError(str(exc)) from exc
        provenance["solver"] = "component-local PyAMG-CG, exact constant and direct small-block paths"
        provenance["iterative_diagnostics"] = dict(
            components=solve_diagnostics, exact_constant_components=exact_constant_components,
            all_fixed_components=all_fixed_components, dual=dual)
    return LinearTransportResult(
        _readonly(node_ids, np.int64), _readonly(edge_ids, np.int64),
        _readonly(endpoints, np.int64).reshape(-1, 2), _readonly(g), _readonly(v),
        _readonly(q), _readonly(injection), _readonly(edge_power), dict(prescribed),
        residual, balance, power, boundary_power, provenance)


@dataclass(frozen=True)
class PeriodicLinearTransport:
    edge_ids: tuple[int, ...]
    winding_rank: int
    lattice_conductance_S: np.ndarray
    conductivity_S_per_m: np.ndarray
    edge_current_A_per_lattice_V: np.ndarray


def _periodic_freeze(x):
    return np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)


def _periodic_winding_basis(rows):
    # Python integers keep cross-products/determinants exact even for large
    # admitted image shifts; the compact storage itself is signed int64.
    basis = []
    cross = None
    for row in rows:
        r = tuple(map(int, row))
        if not any(r):
            continue
        if not basis:
            basis.append(r)
        elif len(basis) == 1:
            a = basis[0]
            c = (a[1]*r[2]-a[2]*r[1], a[2]*r[0]-a[0]*r[2], a[0]*r[1]-a[1]*r[0])
            if any(c):
                basis.append(r)
                cross = c
        elif sum(x*y for x,y in zip(cross,r)):
            basis.append(r)
            break
    return basis


def _periodic_winding_rank(rows):
    return len(_periodic_winding_basis(rows))


def _periodic_compact_components(node_count, ends, shifts, positive):
    """Exact original insertion-order BFS using compact integer incidence.
    
    Zero-conductance links do not connect components. Each physical edge
    retains its original row and orientation, including repeated endpoints.
    The admitted shift and node bounds make int64 lift/cycle sums exact.
    """
    edges = np.asarray(ends, dtype=np.int64)
    a,b = edges.T
    ids = np.flatnonzero(positive)
    src = np.empty(2*len(ids),dtype=np.int64)
    dst = np.empty_like(src)
    src[::2],src[1::2] = a[ids],b[ids]
    dst[::2],dst[1::2] = b[ids],a[ids]
    p = np.argsort(src, kind="stable")
    indptr = np.r_[0,np.cumsum(np.bincount(src,minlength=node_count),dtype=np.int64)]
    dest = dst[p]
    arc_edge = ids[p//2]
    arc_sign = np.where(p%2==0,1,-1).astype(np.int8)
    del src,dst,p,ids
    lifts = np.zeros((node_count,3),dtype=np.int64)
    labels = np.full(node_count,-1,dtype=np.int32)
    order = np.empty(node_count,dtype=np.int64)
    tree = np.empty((max(node_count-1,0),4),dtype=np.int64)
    bounds=[]; tail=nt=0
    for root in range(node_count):
        if labels[root]>=0:
            continue
        label=len(bounds);start=tail;ts=nt;head=tail
        labels[root]=label;order[tail]=root;tail+=1
        while head<tail:
            v=int(order[head]);head+=1
            for idx in range(int(indptr[v]),int(indptr[v+1])):
                w=int(dest[idx])
                if labels[w]>=0:
                    continue
                k=int(arc_edge[idx]);d=int(arc_sign[idx])
                labels[w]=label;order[tail]=w;tail+=1
                tree[nt]=(w,v,k,d);nt+=1;lifts[w]=lifts[v]+d*shifts[k]
        bounds.append((root,start,tail,ts,nt))
    ids=np.flatnonzero(positive)
    edge_labels=labels[a[ids]]
    if not np.array_equal(edge_labels,labels[b[ids]]):
        raise ValueError("unresolved compact conducting components")
    p=np.argsort(edge_labels,kind="stable");ids=ids[p]
    edge_ptr=np.r_[0,np.cumsum(np.bincount(edge_labels,minlength=len(bounds)),dtype=np.int64)]
    del p,edge_labels,arc_edge,arc_sign,dest,indptr
    for label,(root,start,end,ts,te) in enumerate(bounds):
        ee=ids[edge_ptr[label]:edge_ptr[label+1]]
        if not len(ee):
            continue
        cycle=shifts[ee]+lifts[a[ee]]-lifts[b[ee]]
        yield root,np.sort(order[start:end]),ee,tree[ts:te],cycle


_PERIODIC_DENSE_NODES = 128
_PERIODIC_DENSE_EDGES = 512
_PERIODIC_MAX_NODES = 288000
_PERIODIC_MAX_EDGES = 1050000
_PERIODIC_CG_MAXITER = 2000
_PERIODIC_SPARSE_STANDARD_CONTRAST = 1e4
_PERIODIC_SPARSE_MAX_CONTRAST = 1e5


class _PeriodicCGUnresolved(ValueError):
    """A sparse iteration did not satisfy its original CG tolerance."""


class _PeriodicDirectionalUnresolved(ValueError):
    """A high-contrast normalized current did not balance."""


def _periodic_sparse_component(B, D, g, tree, rank, *, extended=False):
    # Solve on the mean-zero subspace. Projecting both the matrix and the
    # Jacobi preconditioner preserves symmetry. Normalize g before entry.
    H = (B.T @ diags(g) @ B).tocsr()
    diagonal = H.diagonal()
    if np.any(diagonal <= 0.) or not np.isfinite(diagonal).all():
        raise ValueError("unresolved sparse conducting component")

    def matvec(x):
        y = H @ (x - x.mean())
        return y - y.mean()

    def precondition(x):
        y = (x - x.mean()) / diagonal
        return y - y.mean()

    system = LinearOperator(H.shape, matvec=matvec, dtype=float)
    pre = LinearOperator(H.shape, matvec=precondition, dtype=float)
    rhs = B.T @ (g[:, None] * D)
    rhs -= rhs.mean(axis=0)
    # SciPy 1.7–1.11 uses tol; recent SciPy uses rtol. Both accept atol.
    relative_keyword = "rtol" if "rtol" in signature(cg).parameters else "tol"
    phi = []
    for b in rhs.T:
        x, info = cg(system, b, M=pre, maxiter=_PERIODIC_CG_MAXITER,
                     atol=0., **{relative_keyword: 1e-12})
        if info != 0 or not np.isfinite(x).all():
            raise _PeriodicCGUnresolved("unresolved sparse periodic CG")
        phi.append(x - x.mean())
    E = D - B @ np.asarray(phi).T
    Z = np.sqrt(g)[:, None] * E
    I = g[:, None] * E
    _periodic_sparse_diagnostics(B, D, g, tree, rank, Z, I, extended=extended)
    return Z, I


def _periodic_sparse_diagnostics(B, D, g, tree, rank, Z, I, *, extended=False):
    # Independently route the residual along the exact discovery tree.
    res = B.T @ I
    # In finite precision this is an engineering consistency check, not a
    # certified lower bound. Parallel edge identity is retained.
    dual = I.copy()
    pending = res.copy()
    for v, parent, e, sign in reversed(tree):
        dual[e] -= sign * pending[v]
        pending[parent] += pending[v]
        pending[v] = 0.
    correction = (I - dual) / np.sqrt(g)[:, None]
    gap = correction.T @ correction
    C = Z.T @ Z
    lower = D.T @ dual + dual.T @ D - dual.T @ (dual / g[:, None])
    _, singular, right = np.linalg.svd(Z, full_matrices=False)
    if (not np.isfinite(singular).all() or len(singular) < rank or
            singular[rank-1] <= 1e-4 * singular[0] or
            (len(singular) > rank and singular[rank] > 1e-9 * singular[0])):
        raise ValueError("unresolved directional periodic conductance")
    directions = right[:rank].T / singular[:rank]
    if (not np.isfinite(gap).all() or not np.isfinite(lower).all() or
            np.linalg.norm(B.T @ dual) > 2e-9 * np.linalg.norm(dual) or
            np.linalg.norm(gap) > 2e-9 * np.linalg.norm(C) or
            np.linalg.norm(C - lower - gap) > 2e-9 * np.linalg.norm(C) or
            np.linalg.norm(directions.T @ gap @ directions) > 2e-9 or
            np.linalg.norm(directions.T @ (C - lower - gap) @ directions) > 2e-9):
        raise ValueError("unresolved sparse periodic energy balance")
    if extended:
        # Check each normalized winding direction separately: a strong
        # current cannot mask an unresolved weak current in a global norm.
        directional_I = I @ directions
        norms = np.linalg.norm(directional_I, axis=0)
        residual = np.linalg.norm(B.T @ directional_I, axis=0)
        if (np.any(norms <= 0) or not np.isfinite(norms).all() or
                not np.isfinite(residual).all() or
                np.any(residual > 2e-9 * norms)):
            raise _PeriodicDirectionalUnresolved("unresolved high-contrast directional current")
        # Energy-normalized winding columns can be almost parallel in the
        # Euclidean current metric. Certify every linear combination, not
        # only the individual columns, in an orthonormal current basis.
        basis, _ = np.linalg.qr(directional_I, mode="reduced")
        worst = np.linalg.norm(B.T @ basis, ord=2)
        if not np.isfinite(worst) or worst > 2e-9:
            raise _PeriodicDirectionalUnresolved("unresolved high-contrast directional current subspace")


def _periodic_sparse_amg_component(B, D, g, tree, rank):
    """Optional graph-only anchored AMG fallback for unresolved high contrast.

    The gauge change affects potentials, not currents or response. Reuse the
    exact original dual/energy/directional checks and stricter high-contrast
    directional current check. No geometry dependency or relaxed tolerance.
    """
    try:
        import pyamg
    except ImportError as exc:
        raise ValueError("unresolved sparse periodic CG; optional pyamg fallback is unavailable") from exc
    Bf = B[:, 1:]
    H = (Bf.T @ diags(g) @ Bf).tocsr()
    diagonal = H.diagonal()
    if np.any(diagonal <= 0.) or not np.isfinite(diagonal).all():
        raise ValueError("unresolved sparse conducting component")
    mg = pyamg.ruge_stuben_solver(H, max_coarse=80)
    pre = mg.aspreconditioner(cycle="V")
    rhs = Bf.T @ (g[:, None] * D)
    relative_keyword = "rtol" if "rtol" in signature(cg).parameters else "tol"
    phi = []
    for b in rhs.T:
        x, info = cg(H, b, M=pre, maxiter=_PERIODIC_CG_MAXITER,
                     atol=0., **{relative_keyword: 1e-12})
        if (info != 0 or not np.isfinite(x).all() or
                np.linalg.norm(H @ x - b) > 1e-10 * np.linalg.norm(b)):
            raise ValueError("unresolved high-contrast sparse periodic AMG")
        phi.append(x)
    # Reconstruct the residual from the physical current rather than
    # subtracting two large normal-equation terms. Retain corrections in a
    # separate potential array so weak-direction voltage corrections are not
    # rounded away when added to the original large gauge potential.
    base_drop = D - Bf @ np.asarray(phi).T
    correction = np.zeros((H.shape[0], D.shape[1]))
    for refinement in range(4):
        E = base_drop - Bf @ correction
        Z = np.sqrt(g)[:, None] * E
        I = g[:, None] * E
        try:
            _periodic_sparse_diagnostics(B, D, g, tree, rank, Z, I, extended=True)
            return Z, I
        except _PeriodicDirectionalUnresolved:
            if refinement == 3:
                raise
        residual = Bf.T @ I
        for k, b in enumerate(residual.T):
            if not np.any(b):
                continue
            delta, info = cg(H, b, M=pre, maxiter=_PERIODIC_CG_MAXITER,
                             atol=0., **{relative_keyword: 1e-12})
            if (info != 0 or not np.isfinite(delta).all() or
                    np.linalg.norm(H @ delta-b) > 1e-10*np.linalg.norm(b)):
                raise ValueError("unresolved high-contrast sparse periodic AMG refinement")
            correction[:, k] += delta
    raise ValueError("unresolved high-contrast sparse periodic AMG refinement")


def solve_periodic_linear_transport(graph, cell, image_shift, conductance_S, *, length_unit):
    """Return lattice and spatial transport under prescribed edge conductance.

    Column lattice vectors use length_unit. A shift lifts the stored end node;
    omitted shifts are zero. All edge conductances are required, including zero
    links. For d=A.T@E, edge current is I@d in stored edge orientation,
    and q=d.T@C@d is Joule power in W. Sigma=A@C@A.T/det(A).
    Node positions do not alter conductance. Disconnected components have
    independent gauges and zero-winding components contribute exact zero.
    Up to 128 nodes and 512 edges per component use weighted dense
    least squares (relative SVD cutoff 1e-10). Larger components use
    preconditioned sparse CG and current/energy diagnostics; unresolved
    iterations and directions reject. The graph is bounded to 288000 nodes and
    1050000 edges. The winding-component conductance contrast limits are
    1e12 (dense) and 1e5 (sparse); sparse contrast above 1e4 requires
    additional directional-current checks and may use optional graph-only AMG
    if ordinary CG or directional current acceptance fails. These cases may still reject. Beyond
    these limits the solver rejects
    rather than silently dropping small conducting paths. Positive conductance
    must be in 1e-100..1e100 S and the largest cell entry in 1e-12..1e6 m.
    In both lattice and spatial coordinates the smallest nonzero response
    singular value must exceed 1e-4 of the largest before Gram formation,
    to bound directional cancellation in the returned binary64 matrices.
    It is not a contact, piezoresistive, or mechanical model.
    """
    if not isinstance(graph, StructureGraph) or graph.dimension != 3 or not 1 <= len(graph.nodes) <= _PERIODIC_MAX_NODES or len(graph.edges)>_PERIODIC_MAX_EDGES:
        raise ValueError("expected bounded 3D graph (288000 nodes / 1050000 edges)")
    if not isinstance(length_unit,str) or length_unit not in LENGTH_FACTORS:
        raise ValueError("explicit length unit required")
    if np.ma.isMaskedArray(cell) or (isinstance(cell,(list,tuple)) and any(np.ma.isMaskedArray(r) for r in cell)):
        raise ValueError("unmasked 3x3 cell required")
    _reject_temporal_values(cell, "periodic transport cell")
    raw=np.asarray(cell,dtype=object)
    if raw.shape!=(3,3) or any(not isinstance(v,numbers.Real) or isinstance(v,(bool,np.bool_,np.datetime64,np.timedelta64)) for v in raw.flat):
        raise ValueError("real 3x3 cell required")
    try:
        A=np.asarray(raw,float)*LENGTH_FACTORS[length_unit]
    except (TypeError,OverflowError,ValueError) as exc:
        raise ValueError("invalid SI cell") from exc
    span=np.max(np.abs(A))
    if not np.isfinite(A).all() or not 1e-12<=span<=1e6:
        raise ValueError("cell outside supported SI range")
    An=A/span; volume=np.linalg.det(An)
    if volume<=0 or np.linalg.cond(An)>1e4:
        raise ValueError("unresolved right-handed cell")
    ids, edge_ids, positions, ends=transport_graph_snapshot(graph)
    del positions  # admission checks coordinates, but the periodic owner is graph-only
    edges=set(edge_ids)
    def admit(mapping):
        return isinstance(mapping,Mapping) and all(isinstance(k,numbers.Integral) and not isinstance(k,(bool,np.bool_,np.datetime64,np.timedelta64)) and k in edges for k in mapping)
    if not admit(image_shift) or not admit(conductance_S) or set(conductance_S)!=edges:
        raise ValueError("use known edge IDs with complete conductances")
    del admit, edges
    row={k:i for i,k in enumerate(ids)}
    large_graph = len(ids)>8000 or len(ends)>32768
    adj=None if large_graph else [[] for _ in ids]
    s=[]
    if large_graph:
        gs=np.empty(len(ends),dtype=float)
        ends_rows=np.empty((len(ends),2),dtype=np.int64)
    else:
        gs=[]
    for k,(eid,(a,b)) in enumerate(zip(edge_ids,ends)):
        v=image_shift.get(eid,(0,0,0))
        if np.ma.isMaskedArray(v) or not isinstance(v,(list,tuple,np.ndarray)) or np.ndim(v)!=1 or len(v)!=3 or any(
            not isinstance(q,numbers.Integral) or isinstance(q,(bool,np.bool_,np.datetime64,np.timedelta64)) or abs(int(q))>2**31-1 for q in v):
            raise ValueError("bounded integer shift triples required")
        s.append(tuple(map(int,v)))
        c=conductance_S[eid]
        if not isinstance(c,numbers.Real) or isinstance(c,(bool,np.bool_,np.datetime64,np.timedelta64)):
            raise ValueError("real conductance required")
        try:
            c=float(c)
        except (ValueError,OverflowError) as exc:
            raise ValueError("conductance outside supported range") from exc
        if c!=0 and not 1e-100<=c<=1e100:
            raise ValueError("conductance outside supported range")
        if large_graph:
            gs[k]=c
            ends_rows[k]=(row[a],row[b])
        else:
            gs.append(c)
            if c:
                i,j=row[a],row[b]; adj[i].append((j,k,1));adj[j].append((i,k,-1))
    def small_components():
        seen={}
        for i in range(len(ids)):
            if i in seen:
                continue
            seen[i]=(0,0,0); stack=[i]; component={i}; ee=set(); tree=[]
            while stack:
                a=stack.pop()
                for b,k,d in adj[a]:
                    ee.add(k)
                    if b not in seen:
                        seen[b]=tuple(x+d*y for x,y in zip(seen[a],s[k]))
                        component.add(b);stack.append(b);tree.append((b,a,k,d))
            ee=sorted(ee)
            cyc=[tuple(q+x-y for q,x,y in zip(s[e],seen[row[ends[e][0]]],seen[row[ends[e][1]]])) for e in ee]
            yield i,sorted(component),ee,tree,cyc
    currents=np.zeros((len(ends),3)); C=np.zeros((3,3)); winding=[]; responses=[]
    if large_graph:
        # Compact endpoint rows replace the Python endpoint snapshot and ID
        # lookup for both the dense and sparse component paths.
        del ends, row
        s=np.asarray(s,dtype=np.int64).reshape(-1,3)
        components=_periodic_compact_components(len(ids),ends_rows,s,gs>0)
        local_rows=np.empty(len(ids),dtype=np.int64)
    else:
        components=small_components()
    for i,component,ee,tree,cyc in components:
        basis=_periodic_winding_basis(cyc)
        if not basis:
            continue
        winding=_periodic_winding_basis(winding+basis)
        if large_graph:
            others=component[component!=i]
            local_rows[others]=np.arange(len(others),dtype=np.int64);local_rows[i]=len(others)
            lookup={v:k for k,v in enumerate(others)} if len(component)<=_PERIODIC_DENSE_NODES and len(ee)<=_PERIODIC_DENSE_EDGES else None
        else:
            lookup={v:k for k,v in enumerate(v for v in component if v!=i)}
        g=gs[ee] if large_graph else np.array([gs[e] for e in ee]); scale=float(g.max())
        if g.min()/scale < 1e-12:
            raise ValueError("conductance contrast outside supported winding component range")
        D=np.array(cyc,dtype=float)
        if len(component)<=_PERIODIC_DENSE_NODES and len(ee)<=_PERIODIC_DENSE_EDGES:
            B=np.zeros((len(ee),len(lookup)))
            for k,e in enumerate(ee):
                for sign,n in zip((-1,1),ends_rows[e] if large_graph else ends[e]):
                    j=lookup.get(n if large_graph else row[n])
                    if j is not None:
                        B[k,j]=sign
            sqrtg=np.sqrt(g/scale)
            M=sqrtg[:,None]*B; U=sqrtg[:,None]*D
            # QR/SVD least squares avoids squaring Laplacian conditioning.
            phi,_,rank,_=lstsq(M,U,cond=1e-10,lapack_driver="gelsd")
            if rank!=len(lookup):
                raise ValueError("unresolved conducting component")
            Z=U-M@phi
            I=sqrtg[:,None]*Z
        else:
            if g.min()/scale < 1/_PERIODIC_SPARSE_MAX_CONTRAST:
                raise ValueError("conductance contrast outside supported sparse winding component range")
            # Exact discovery tree and integer cycle rows are shared with
            # the dense owner. Use full incidence for mean-zero CG.
            rows=np.repeat(np.arange(len(ee)),2)
            if large_graph:
                cols=local_rows[ends_rows[ee]].ravel()
                local_tree=np.c_[local_rows[tree[:,0]],local_rows[tree[:,1]],np.searchsorted(ee,tree[:,2]),tree[:,3]]
            else:
                lookup[i]=len(lookup)
                cols=[lookup[row[n]] for e in ee for n in ends[e]]
                edge_lookup={e:k for k,e in enumerate(ee)}
                local_tree=[(lookup[v],lookup[p],edge_lookup[e],d) for v,p,e,d in tree]
            values=np.tile((-1.,1.), len(ee))
            B=coo_matrix((values,(rows,cols)),shape=(len(ee),len(component))).tocsr()
            extended = g.min()/scale < 1/_PERIODIC_SPARSE_STANDARD_CONTRAST
            if extended:
                try:
                    Z,I=_periodic_sparse_component(B,D,g/scale,local_tree,len(basis),
                                                   extended=True)
                except (_PeriodicCGUnresolved, _PeriodicDirectionalUnresolved):
                    Z,I=_periodic_sparse_amg_component(B,D,g/scale,local_tree,len(basis))
            else:
                # Preserve the original numerical path and output bytes for
                # all previously admitted conductance contrasts.
                Z,I=_periodic_sparse_component(B,D,g/scale,local_tree,len(basis))
        cs=Z.T@Z
        tolerance=2e-9*np.linalg.norm(cs)
        if (not np.isfinite(cs).all() or np.linalg.norm(D.T@I-cs)>tolerance or
                np.linalg.norm(B.T@I)>2e-9*np.linalg.norm(I)):
            raise ValueError("unresolved current/energy balance")
        currents[ee]=scale*I
        responses.append(np.sqrt(scale)*Z)
    winding_rank=_periodic_winding_rank(winding)
    if winding_rank:
        response=np.concatenate(responses,axis=0)
        physical_response=response@An.T
        for coordinate_response in (response,physical_response):
            singular=np.linalg.svd(coordinate_response,compute_uv=False)
            if (not np.isfinite(singular).all() or len(singular)<winding_rank or
                    singular[winding_rank-1] <= 1e-4*singular[0] or
                    (len(singular)>winding_rank and singular[winding_rank]>1e-9*singular[0])):
                raise ValueError("unresolved directional periodic conductance")
        C=response.T@response
        K=(physical_response.T@physical_response)/(span*volume)
    else:
        K=np.zeros((3,3))
    if not np.isfinite(K).all() or not np.isfinite(currents).all():
        raise ValueError("unrepresentable SI response")
    return PeriodicLinearTransport(tuple(edge_ids),winding_rank,*map(_periodic_freeze,(C,K,currents)))
