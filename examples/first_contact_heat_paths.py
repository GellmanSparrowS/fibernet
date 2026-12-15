"""Compare fiber-first and collector-first heat paths under prescribed descent.

Run from a source checkout: python -m examples.first_contact_heat_paths

Two parallel horizontal fibers and a planar collector define first touch.
The selected interface is held closed for a prescribed dwell, then opened.
Temperatures and conductances are illustrative, not a PCL adhesion law.
"""
import json
from math import sqrt

import numpy as np
from fibernet import StructureGraph
from fibernet.sim.transient_thermal import solve_transient_thermal


def _fiber_height(receiver_radius, incoming_radius, offset):
    reach = receiver_radius + incoming_radius
    if offset > reach:
        return None
    return receiver_radius + sqrt((reach - offset) * (reach + offset))


def _fixture():
    positions = [[0, 0, 2], [0, 0, 3], [0, 0, 1], [0, 0, 0], [1, 0, 1], [2, 0, 1]]
    links = ((0, 1), (2, 3), (4, 5), (0, 2), (0, 4), (2, 4))
    nodes = [2**54 + 9 + 17*i for i in range(len(positions))]
    edges = [2**54 + 119 + 19*i for i in range(len(links))]
    graph = StructureGraph.from_dict({
        "dimension": 3,
        "nodes": [dict(id=n, position=p) for n, p in zip(nodes, positions)],
        "edges": [dict(id=e, node_i=nodes[i], node_j=nodes[j])
                  for e, (i, j) in zip(edges, links)],
    })
    return graph, nodes, edges


def _heat_path(first):
    graph, nodes, edges = _fixture()
    # Two finite control volumes per body: incoming, deposited, collector.
    # The support path connects deposited fiber and collector throughout.
    c = np.array([2., 2., 2., 2., 12., 12.]) * 1e-11
    current = np.array([351., 351., 304., 304., 304., 304.])
    stages = []
    for phase in ("dwell", "separated"):
        g = np.array([2., 2., 9., 0., 0., 1.2]) * 1e-6
        if phase == "dwell":
            g[3 if first == "fiber" else 4] = 0.6e-6
        result = solve_transient_thermal(
            graph, dict(zip(nodes, c)), dict(zip(edges, g)), dict(zip(nodes, current)),
            np.linspace(0, 40e-6, 161), length_unit="um",
        )
        edge_col = {edge: i for i, edge in enumerate(result.edge_ids)}
        node_row = {node: i for i, node in enumerate(result.node_ids)}
        columns = [edge_col[e] for e in edges[3:]]
        rows = [node_row[n] for n in nodes]
        contact_heat = np.diff(result.times_s) @ result.edge_heat_rate_W[1:, columns]
        updated = result.temperature_K[-1, rows]
        stages.append(dict(
            phase=phase,
            incoming_to_fiber_J=float(contact_heat[0]),
            incoming_to_collector_J=float(contact_heat[1]),
            fiber_to_collector_J=float(contact_heat[2]),
            collector_energy_change_J=float(c[4:] @ (updated[4:] - current[4:])),
            total_energy_change_J=float(c @ (updated - current)),
        ))
        current = updated
    return stages


def run_example():
    """Return first touch and separate heat paths for two robust cases."""
    cases = []
    for receiver, incoming, offset in ((10., 5., 14.5), (5., 10., 14.6)):
        fiber_z = _fiber_height(receiver, incoming, offset)
        first = "fiber" if fiber_z is not None and fiber_z > incoming else "collector"
        # Positive gap at the collector-height endpoint does not rule out an
        # earlier fiber encounter along the descending path.
        gap = np.hypot(offset, incoming - receiver) - (receiver + incoming)
        first_z = fiber_z if first == "fiber" else incoming
        cases.append(dict(first_contact=first, first_height_um=first_z,
                          fiber_gap_at_collector_height_um=float(gap), stages=_heat_path(first)))
    return cases


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))

