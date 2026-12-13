"""Reference: imposed electrical contact order changes residual static loads.

Run from the source checkout with `python -m examples.charge_contact_order`.
The conductive intervals are prescribed circuit connections, not mechanically
detected contacts. The final force snapshot uses fixed line charges at one
separated geometry. Capacitance and conductance are illustrative.
"""

import json

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim._charge_relaxation import advance_passive_charge
from fibernet.sim._electrostatic_loads import electrostatic_loads


def compare_contact_order():
    graph = StructureGraph(dimension=3, tolerance=1e-12)
    pair_nodes, owners = [], {}
    for i, z in enumerate((8e-6, 20e-6, 32e-6)):
        direction = 45e-6 * np.array([np.cos(i), np.sin(i), 0.])
        mid = np.array([0., 0., z])
        ends = [graph.add_node(mid + sign*direction, merge=False) for sign in (-1, 1)]
        pair_nodes.extend(ends)
        owners[graph.add_edge(*ends, radius=3e-6)] = i

    inverse_C = np.eye(3) * 1e15
    conductance = 5e-10
    dwell = np.log(2.) / (2*conductance*inverse_C[0, 0])
    orders = {"AB_then_BC": ((0, 1), (1, 2)), "BC_then_AB": ((1, 2), (0, 1))}
    result = {}
    for name, schedule in orders.items():
        q, heat = np.array([300e-15, 0., 0.]), 0.
        for i, j in schedule:
            branches = np.zeros((3, 3))
            branches[i, j] = branches[j, i] = conductance
            q, delta = advance_passive_charge(q, inverse_C, branches, np.zeros(3), dwell)
            heat += delta
        field = electrostatic_loads(
            graph, {edge: q[i] for edge, i in owners.items()}, owners, length_unit="m",
            grounded_slab=(0., 1.))
        index = {node: row for row, node in enumerate(field.node_ids)}
        forces = [field.forces_N[[index[a], index[b]]].sum(axis=0).tolist()
                  for a, b in zip(pair_nodes[::2], pair_nodes[1::2])]
        result[name] = {
            "charge_C": q.tolist(), "joule_heat_J": heat,
            "fiber_force_N": forces,
        }
    return result


if __name__ == "__main__":
    print(json.dumps(compare_contact_order(), indent=2))
