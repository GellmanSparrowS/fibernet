"""Integrate two brief contact windows inside one thermal observation step.

Run from a source checkout: python -m examples.thermal_contact_windows
The two crossing fibers use six lumped thermal volumes. Contact windows are
prescribed; no contact detection, motion, or interface calibration is inferred.
Positive interface heat flows from the upper fiber into the receiver.
"""

import json

import numpy as np

from fibernet import StructureGraph
from fibernet.sim.transient_thermal import solve_transient_thermal


def run_example(substeps=32):
    """Compare resolved, endpoint-sampled and dwell-averaged conductance histories."""
    ids = [2**53 + 13 + 7*i for i in range(6)]
    links = [2**53 + 101 + 7*i for i in range(6)]
    positions = [(-1, 0, 1), (0, 0, 1), (1, 0, 1),
                 (0, -1, 0), (0, 0, 0), (0, 1, 0)]
    pairs = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (2, 5)]
    graph = StructureGraph.from_dict({
        "dimension": 3,
        "nodes": [{"id": i, "position": p} for i, p in zip(ids, positions)],
        "edges": [{"id": link, "node_i": ids[i], "node_j": ids[j]}
                  for link, (i, j) in zip(links, pairs)],
    })
    capacity = 8e-12
    initial = np.array([336., 339., 341., 313., 315., 319.])
    interface_g = 2e-7
    # Durations in microseconds. Boundary intervals have zero conductance.
    schedules = {
        "resolved": ((9, 0, 0), (6, 1, 0), (10, 0, 0), (6, 0, 1), (69, 0, 0)),
        "endpoints_only": ((100, 0, 0),),
        "dwell_averaged": ((100, .06, .06),),
    }

    def replay(schedule):
        temperature = initial.copy()
        heat = np.zeros(2)
        for duration_us, first, second in schedule:
            g = [1e-7]*4 + [first*interface_g, second*interface_g]
            result = solve_transient_thermal(
                graph, dict.fromkeys(ids, capacity), dict(zip(links, g)),
                dict(zip(ids, temperature)),
                np.linspace(0., duration_us*1e-6, substeps + 1), length_unit="um",
            )
            row = {node: i for i, node in enumerate(result.node_ids)}
            col = {edge: i for i, edge in enumerate(result.edge_ids)}
            temperature = result.temperature_K[-1, [row[node] for node in ids]]
            heat += np.diff(result.times_s) @ result.edge_heat_rate_W[1:, [col[e] for e in links[-2:]]]
        return {
            "interface_heat_J": heat.tolist(),
            "receiver_energy_change_J": float(capacity*np.sum(temperature[3:] - initial[3:])),
            "total_energy_change_J": float(capacity*np.sum(temperature - initial)),
        }

    return {label: replay(schedule) for label, schedule in schedules.items()}


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
