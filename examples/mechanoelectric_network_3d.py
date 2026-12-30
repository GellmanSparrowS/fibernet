# Historical braced-cubic motif retained for numerical replay; not standard BCC/Octet.
"""Stretch a complete 3D beam network and recalculate its DC resistance."""
import argparse
import json
import sys
from contextlib import redirect_stdout
from math import fsum

import numpy as np


def build_sample():
    import fibernet as fn

    graph = fn.pattern_3d(unit="bcc", legacy_geometry=True, box=(.002,) * 3, grid=(3, 3, 3), radius=.0001)
    node_ids = tuple(graph.nodes)
    edge_ids = tuple(graph.edges)
    if (len(node_ids), len(edge_ids)) != (91, 360):
        raise RuntimeError("Unexpected BCC sample topology")
    original = np.asarray([graph.nodes[n].position for n in node_ids], dtype=float)
    x = original.copy()
    # Deterministic mild disorder; keep the two mechanical grip faces planar.
    inside = (x[:, 0] != 0.) & (x[:, 0] != .006)
    wave = np.sin(np.asarray(node_ids)[:, None] * [.81, .63, 1.2] + [.2, .4, .6])
    x[inside] += .00008 * wave[inside]
    graph.set_node_positions(dict(zip(node_ids, x)))
    row_by_id = {nid: i for i, nid in enumerate(node_ids)}
    endpoints = []
    sigma, radius = [], []
    for i, eid in enumerate(edge_ids):
        edge = graph.edges[eid]
        edge.material = fn.Material(youngs_modulus=(1e9, 2e9)[i % 2], poissons_ratio=.3)
        edge.radius = (.000125, .000075)[(i // 3) % 2]
        endpoints.append((row_by_id[edge.node_i], row_by_id[edge.node_j]))
        sigma.append((1., 2.)[i % 2])
        radius.append(edge.radius)
    # Electrodes are material/ID tags from the manufactured sample, so they
    # move with the specimen even when their nodes are no longer coplanar.
    electrodes = [{nid: float(original[row, axis] == .006)
                   for row, nid in enumerate(node_ids)
                   if original[row, axis] in (0., .006)} for axis in range(3)]
    if any(len(terminals) != 32 for terminals in electrodes):
        raise RuntimeError("Expected 16 electrode nodes per face")
    return graph, node_ids, edge_ids, x, np.asarray(endpoints), electrodes, np.asarray(sigma), np.asarray(radius)


def _length(points, endpoints):
    return np.linalg.norm(points[endpoints[:, 1]] - points[endpoints[:, 0]], axis=1)


def _dc_state(graph, edge_ids, conductance, electrodes):
    from fibernet.sim.linear_transport import solve_linear_transport

    e = solve_linear_transport(graph, dict(zip(edge_ids, conductance)), electrodes, length_unit="m")
    injected = fsum(float(j) for n, j in zip(e.node_ids, e.node_injection_A)
                    if electrodes.get(int(n)) == 1.)
    if injected <= 0 or not np.isclose(injected, e.dissipated_power_W, rtol=1e-10, atol=0.):
        raise RuntimeError("One-volt contact current does not reconcile with Joule work")
    return 1. / injected, e


def _resistance(graph, edge_ids, conductance, electrodes):
    return _dc_state(graph, edge_ids, conductance, electrodes)[0]


def _attribution(reference, changed, edge_ids):
    """Pair signed unit-terminal currents on the same oriented edges."""
    def aligned(state):
        resistance, result = state
        rows = {int(e): i for i, e in enumerate(result.edge_ids)}
        order = [rows[int(e)] for e in edge_ids]
        return (resistance, result.endpoints_by_id[order],
                result.current_A[order]*resistance,
                1./result.conductance_S[order])

    r0, ends0, j0, edge0 = aligned(reference)
    r1, ends1, j1, edge1 = aligned(changed)
    if not np.array_equal(ends0, ends1):
        raise ValueError("oriented edge identity changed between electrical solves")
    delta = edge1 - edge0
    contribution = delta*j0*j1
    net = fsum(map(float, contribution))
    difference = r1-r0
    lower = fsum(map(float, delta*j1**2))
    upper = fsum(map(float, delta*j0**2))
    absolute = fsum(map(float, np.abs(contribution)))
    bound_slack = 2e-11*max(r0,r1,absolute)
    if abs(net-difference)>bound_slack or not lower-bound_slack<=difference<=upper+bound_slack:
        raise RuntimeError("rod resistance changes do not reconcile with terminal resistance")
    return {
        "direct_delta_ohm": difference,
        "sum_positive_ohm": fsum(float(v) for v in contribution if v>0.),
        "sum_negative_ohm": fsum(float(v) for v in contribution if v<0.),
        "signed_sum_ohm": net,
        "bounds_ohm": [lower, upper],
        "contributions_ohm": contribution.tolist(),
    }


def run_example(strain=.005, *, compare_affine=False):
    import fibernet as fn
    from fibernet.sim.deformed_transport import prepare_deformed_transport_3d

    if not np.isfinite(strain) or not -.01 <= strain <= .01:
        raise ValueError("the illustrative linear axial strain must be in [-0.01, 0.01]")
    graph, nids, eids, x, ends, electrodes, sigma, radius = build_sample()
    a0 = np.pi * radius**2
    l0 = _length(x, ends)
    reference = sigma * a0 / l0
    baseline = [_dc_state(graph, eids, reference, el) for el in electrodes]
    lo, hi = x[:, 0] == 0., x[:, 0] == .006
    grips = {side: [nid for nid, selected in zip(nids, mask) if selected]
             for side, mask in (("left", lo), ("right", hi))}
    s = fn.simulate(graph, backend="fem", nonlinear=False, material_mode="graph",
                    length_unit="m", stretch_ratio=1.+strain, grip_node_ids=grips)
    positions = dict(zip(s.metadata["node_ids"], s.deformed_positions))
    if set(positions) != set(nids) or len(s.deformed_positions) != len(nids):
        raise RuntimeError("Displacement rows do not match the source node IDs")
    y = np.asarray([positions[nid] for nid in nids])
    shift = np.array([.006 * strain, 0., 0.])
    np.testing.assert_allclose(y[lo], x[lo], rtol=0., atol=3e-14)
    np.testing.assert_allclose(y[hi], x[hi] + shift, rtol=0., atol=3e-14)
    translations_m_by_id = {nid: y[row] - x[row] for row, nid in enumerate(nids)}
    derived, fixed_area_by_id, _ = prepare_deformed_transport_3d(
        graph, translations_m_by_id=translations_m_by_id,
        reference_conductance_S=dict(zip(eids, reference)), length_unit="m",
    )
    deformed_points = np.asarray([derived.nodes[nid].position for nid in nids])
    ratio = l0 / _length(deformed_points, ends)
    conductance_laws = {
        "fixed_area": np.asarray([fixed_area_by_id[eid] for eid in eids]),
        "fixed_member_volume": reference * ratio**2,
    }
    directions = {}
    if compare_affine:
        # The same grip displacement, with no non-affine relaxation in the interior.
        affine = x.copy()
        affine[:, 0] += strain * (x[:, 0] - x[:, 0].min())
        affine_graph = graph.copy()
        affine_graph.set_node_positions(dict(zip(nids, affine)))
        affine_g = reference * (l0 / _length(affine, ends))
        diagnostic = {}
    for j, label in enumerate("xyz"):
        cases = {}
        frozen_R = _resistance(derived, eids, reference, electrodes[j])
        baseline_R = baseline[j][0]
        np.testing.assert_allclose(frozen_R, baseline_R, rtol=1e-12)
        for law, conductance in conductance_laws.items():
            dc_state = _dc_state(derived, eids, conductance, electrodes[j])
            dc_R = dc_state[0]
            cases[law] = {"ohm": dc_R, "change_percent": 100.*(dc_R/baseline_R-1.)}
            if compare_affine and law == "fixed_area":
                affine_dc = _dc_state(affine_graph, eids, affine_g, electrodes[j])
                diagnostic[label] = {
                    "affine_resistance_ohm": affine_dc[0],
                    "affine_change_percent": 100.*(affine_dc[0]/baseline_R-1.),
                    "mechanical_vs_baseline": _attribution(baseline[j], dc_state, eids),
                    "mechanical_vs_affine": _attribution(affine_dc, dc_state, eids),
                }
        directions[label] = {"baseline_ohm": baseline_R, **cases}
    result = {
        "model": "linear welded beam mechanics; DC geometric conductance update; fixed topology",
        "node_count": len(nids), "member_count": len(eids), "axial_strain": strain,
        "mechanical_energy_J": float(s.energy), "directions": directions,
    }
    if compare_affine:
        result["fixed_area_attribution"] = {"edge_ids": list(eids), "directions": diagnostic}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strain", type=float, default=.005)
    parser.add_argument("--compare-affine", action="store_true",
                        help="include signed rod contributions and an affine control at fixed area")
    args = parser.parse_args()
    # Keep stdout as one JSON document even when an optional dependency emits
    # an import banner. Do not hide diagnostics or change library-wide logging.
    with redirect_stdout(sys.stderr):
        result = run_example(args.strain, compare_affine=args.compare_affine)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
