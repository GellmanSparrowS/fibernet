"""Fixed-charge loads on a connected 3D graph (repository example).

From the repository root:
    python -m examples.fixed_charge_beam_snapshot

The rectangular collector has prescribed surface charge, not prescribed
voltage. This example evaluates one undeformed geometry and applies the
result as nodal forces in a linear beam solve. It does not predict
contact, charge redistribution, or deposition.
"""
import json

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim._electrostatic_loads import electrostatic_loads


def run_example():
    graph = StructureGraph(dimension=3, tolerance=1e-12)
    fibers, charges, owners = [], {}, {}
    t = np.linspace(0.0, 1.0, 9)
    for owner, lateral in enumerate((-45e-6, 0.0, 45e-6)):
        coords = np.column_stack(
            [350e-6 * t, lateral + 3e-6 * np.sin(np.pi * t),
             45e-6 - 3e-6 * t + 2e-6 * np.sin(2 * np.pi * t)]
        )
        nodes = [graph.add_node(point, merge=False) for point in coords]
        fibers.append(nodes)
        for j, (a, b) in enumerate(zip(nodes, nodes[1:])):
            edge = graph.add_edge(a, b, radius=6e-6)
            # Input to the load calculator is charge per edge in C.
            charges[edge] = 5e-11 * np.linalg.norm(coords[j + 1] - coords[j])
            owners[edge] = owner
    # Uncharged links participate in mechanics, not in Coulomb summation.
    for a, b in zip(fibers, fibers[1:]):
        graph.add_edge(a[2], b[4], radius=0.5e-6)

    sheet = (0.0006, 0.00012, -2e-7)  # SI: two half-widths, then C/m²
    same = electrostatic_loads(graph, charges, owners, length_unit="m")
    alternate = {e: -q if owners[e] == 1 else q for e, q in charges.items()}
    opposite = electrostatic_loads(graph, alternate, owners, length_unit="m")
    loaded = electrostatic_loads(graph, charges, owners, length_unit="m", sheet=sheet)
    neutral = electrostatic_loads(
        graph, dict.fromkeys(charges, 0.0), owners, length_unit="m", sheet=sheet
    )

    # Keep stable graph IDs separate from the integer row indices of the beam solver.
    row = {node: j for j, node in enumerate(loaded.node_ids)}
    edges = list(graph.edges.values())
    elem = np.asarray([[row[e.node_i], row[e.node_j]] for e in edges])
    xyz = np.asarray([graph.nodes[n].position for n in loaded.node_ids])
    radii = np.asarray([e.radius for e in edges])
    clamps = [row[fiber[0]] for fiber in fibers]
    out = BeamFrameFEM(25e6, 0.29).solve_3d(
        elem.T, xyz, radii, forces=loaded.forces_N, fixed_nodes=clamps, damping=0
    )
    disp = out["u"][:, :3]
    family = [row[n] for n in fibers[0]]
    return {
        "nodes": len(xyz),
        "edges": len(edges),
        "mechanical_components": len(graph.connected_components()),
        "same_sign_outer_y_N": float(same.forces_N[family, 1].sum()),
        "opposite_middle_outer_y_N": float(opposite.forces_N[family, 1].sum()),
        "collector_force_on_network_z_N": float(-loaded.collector_reaction_N[2]),
        "pair_sheet_force_balance_N": float(np.linalg.norm(
            loaded.forces_N.sum(axis=0) + loaded.collector_reaction_N
        )),
        "neutral_force_norm_N": float(np.linalg.norm(neutral.forces_N)),
        "loaded_potential_J": loaded.potential_J,
        "max_linear_displacement_m": float(np.linalg.norm(disp, axis=1).max()),
        "min_linear_height_m": float((xyz + disp)[:, 2].min()),
    }


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
