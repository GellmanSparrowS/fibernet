"""Replay heat transfer on a generated three-dimensional sphere-impact trajectory.

Run from a source checkout: python -m examples.impact_thermal_replay
The impact is mechanical; thermal replay does not change the trajectory.
Conductance uses a centerline penalty-overlap proxy, not a physical patch area.
The redistributed case is a comparison at matched total conductance, not a
cohesive law. Temperatures are sampled at the thermal step boundaries.
"""

import json

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.fiber_adhesion import simulate_fiber_sphere_adhesion
from fibernet.sim.transient_thermal import solve_transient_thermal


_DT = 2e-6
_RADIUS = .00092
_FIBER_RADIUS = 7.5e-5


def _web():
    """Build connected rings and spokes with stable node IDs."""
    rings = [[2**53 + 33 + k*8 + j for j in range(8)] for k in range(3)]
    nodes = [
        {"id": rings[k][j], "position": [r*np.cos(a), r*np.sin(a), (3-k)*4e-5*np.sin(2*a+.21*k)]}
        for k, r in enumerate((.00055, .00115, .00220))
        for j, a in enumerate(np.arange(8)*np.pi/4)
    ]
    pairs = [(ring[j], ring[(j + 1) % 8]) for ring in rings for j in range(8)]
    for inner, outer in zip(rings, rings[1:]):
        for j in range(8):
            pairs.append((inner[j], outer[j]))
            if j % 2 == 0:
                pairs.append((inner[j], outer[(j + 1) % 8]))
    edges = [{"id": i, "node_i": a, "node_j": b, "radius": _FIBER_RADIUS}
             for i, (a, b) in enumerate(pairs)]
    return StructureGraph.from_dict({"dimension": 3, "nodes": nodes, "edges": edges}), rings[-1]


def _weights(start, end, center, radius):
    """Integral of the two linear shape functions on a finite supported chord."""
    segment = end - start
    length = np.linalg.norm(segment, axis=-1)
    direction = segment / length[..., None]
    delta = center - start
    projection = np.sum(delta * direction, axis=-1)
    distance = np.linalg.norm(delta - projection[..., None] * direction, axis=-1)
    half = np.sqrt(np.maximum(0., (radius - distance) * (radius + distance)))
    lo = np.clip((projection - half) / length, 0., 1.)
    hi = np.clip((projection + half) / length, 0., 1.)
    width = length * (hi - lo)
    mid = (hi + lo) / 2.
    return width * (1. - mid), width * mid


def run_example():
    graph, fixed = _web()
    motion = simulate_fiber_sphere_adhesion(
        graph, nodal_masses_kg=dict.fromkeys(graph.nodes, 8e-7),
        fixed_node_ids=fixed, axial_EA_N=.025,
        sphere_center_m=(.00023, .00017, .00137),
        sphere_velocity_m_per_s=(.03, -.019, -.57),
        sphere_mass_kg=2e-6, sphere_radius_m=_RADIUS,
        contact_kappa_N_per_m2=2.1e6, work_per_length_J_per_m=0.,
        interaction_range_m=.00013,
        fiber_axial_eta_A_N_s=3e-6, time_step_s=_DT, steps=1500, save_every=1,
        contact_integration="checked_gauss",
    )
    ids = list(motion.node_ids)
    row = {i: j for j, i in enumerate(ids)}
    edges = [graph.edges[e] for e in motion.edge_ids]
    pairs = [(row[e.node_i], row[e.node_j]) for e in edges]
    start_rows, end_rows = np.asarray(pairs).T
    saved = np.asarray(motion.saved_steps)
    times = saved * _DT
    start = motion.fiber_positions_m[:, start_rows]
    end = motion.fiber_positions_m[:, end_rows]
    centers = np.asarray(motion.sphere_centers_m)[saved, None, :]

    def conductance(radius):
        left, right = _weights(start, end, centers, radius)
        out = np.zeros((len(saved), len(ids)))
        for j, (a, b) in enumerate(pairs):
            out[:, a] += .875 * left[:, j]
            out[:, b] += .875 * right[:, j]
        return out

    core = conductance(_RADIUS + _FIBER_RADIUS)
    wide = conductance(_RADIUS + _FIBER_RADIUS + .00013)
    # Deliberately redistribute the same total conductance, not more of it.
    total = wide.sum(axis=1, keepdims=True)
    wide = np.divide(wide, total, out=np.zeros_like(wide), where=total > 0)
    wide *= core.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(wide.sum(axis=1), core.sum(axis=1), rtol=1e-13, atol=1e-17)

    initial_positions = start[0]
    lengths = np.linalg.norm(end[0] - initial_positions, axis=1)
    capacities = np.zeros(len(ids) + 1)
    np.add.at(capacities, start_rows, .0175 * lengths)
    np.add.at(capacities, end_rows, .0175 * lengths)
    capacities[-1] = .004
    sphere_id = max(ids) + 1
    thermal_nodes = ids + [sphere_id]
    thermal_edges = list(motion.edge_ids) + [max(motion.edge_ids) + j + 1 for j in range(len(ids))]
    thermal_graph = StructureGraph.from_dict({
        "dimension": 3,
        "nodes": [{"id": i, "position": list(graph.nodes[i].position)} for i in ids]
        + [{"id": sphere_id, "position": [.0, .0, .006]}],
        "edges": [{"id": eid, "node_i": ids[a], "node_j": ids[b]}
                  for eid, (a, b) in zip(motion.edge_ids, pairs)]
        + [{"id": eid, "node_i": i, "node_j": sphere_id}
           for eid, i in zip(thermal_edges[len(edges):], ids)],
    })
    capacity = dict(zip(thermal_nodes, capacities))
    initial = np.r_[310. + 1.7 * np.sin(np.arange(len(ids)) * 1.03), 350.]
    axial = 4e-9 / lengths
    stride = 12
    sample_starts = range(0, len(times) - 1, stride)
    interface_edges = thermal_edges[len(edges):]

    def replay(series):
        temperature = initial.copy()
        states = [temperature.copy()]
        heat = 0.
        for a in sample_starts:
            b = min(a + stride, len(times) - 1)
            contact = np.mean(.5 * (series[a:b] + series[a + 1:b + 1]), axis=0)
            ret = solve_transient_thermal(
                thermal_graph, capacity, dict(zip(thermal_edges, np.r_[axial, contact])),
                dict(zip(thermal_nodes, temperature)), [0., times[b] - times[a]],
                length_unit="m",
            )
            index = {i: j for j, i in enumerate(ret.node_ids)}
            temperature = ret.temperature_K[-1, [index[i] for i in thermal_nodes]]
            states.append(temperature)
            col = {i: j for j, i in enumerate(ret.edge_ids)}
            # Edge orientation is web to sphere; report heat into the web.
            heat -= (times[b] - times[a]) * sum(ret.edge_heat_rate_W[-1, col[i]] for i in interface_edges)
        return np.asarray(states), heat

    baseline, baseline_heat = replay(np.zeros_like(core))
    np.testing.assert_equal(baseline_heat, 0.)

    def summary(series):
        trajectory, heat = replay(series)
        rise = (trajectory - baseline)[:, :-1]
        t_index, node = np.unravel_index(np.argmax(rise), rise.shape)
        return {
            "heat_into_web_J": float(heat),
            "web_energy_change_J": float(capacities[:-1] @ (trajectory[-1, :-1] - initial[:-1])),
            "total_energy_change_J": float(capacities @ (trajectory[-1] - initial)),
            "peak_added_temperature_K": float(rise[t_index, node]),
            "peak_node_id": str(ids[node]),
            "peak_time_s": float(times[min(stride * t_index, len(times) - 1)]),
        }

    return {"nodes": len(ids), "fiber_edges": len(edges), "core": summary(core),
            "redistributed": summary(wide)}


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
