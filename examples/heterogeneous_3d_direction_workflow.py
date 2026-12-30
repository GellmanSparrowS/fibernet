# Historical braced-cubic motif retained for numerical replay; not standard BCC/Octet.
"""Compare equal amounts of stiff material in two orientations of one 3-D lattice.

Run with FiberNet installed. Geometry and force use SI units. This synthetic
welded-beam example illustrates small-deformation linear response.
"""

import argparse
import json

import numpy as np

import fibernet as fn


def run_example(*, compare_resistance=False):
    """Return the grip reactions and full linear strain energies."""
    graph = fn.pattern_3d(unit="bcc", legacy_geometry=True, box=(0.004,) * 3, grid=(3,) * 3, radius=0.0001)
    graph = graph.with_edge_materials(youngs_modulus=1e9, poissons_ratio=0.3)

    groups = {"parallel": [], "transverse": []}
    volumes = {name: 0.0 for name in groups}
    for edge_id, edge in graph.edges.items():
        direction = graph.nodes[edge.node_j].position - graph.nodes[edge.node_i].position
        axes = np.flatnonzero(np.abs(direction) > 1e-12)
        if len(axes) == 1 and axes[0] in (0, 1):
            group = "parallel" if axes[0] == 0 else "transverse"
            groups[group].append(edge_id)
            volumes[group] += float(np.pi * edge.radius**2 * np.linalg.norm(direction))
    np.testing.assert_allclose(volumes["parallel"], volumes["transverse"], rtol=1e-12, atol=0)

    x = {node_id: float(node.position[0]) for node_id, node in graph.nodes.items()}
    lower, upper = min(x.values()), max(x.values())
    left = {node_id for node_id, value in x.items() if np.isclose(value, lower, rtol=0, atol=1e-14)}
    right = {node_id for node_id, value in x.items() if np.isclose(value, upper, rtol=0, atol=1e-14)}
    if len(left) != len(right) or not right:
        raise ValueError("the lattice must have equally sized end faces")
    # The stretch facade selects a vertex count, not a plane. For this fixture
    # choose the count of vertices on each entire end face.
    pct = (len(right) + 0.25) / graph.num_nodes
    strain = 0.001
    span = upper - lower
    cases = {"uniform": graph}
    cases.update({
        name: graph.with_edge_materials(edge_ids=edge_ids, youngs_modulus=4e9)
        for name, edge_ids in groups.items()
    })
    def solve(current, strain):
        extension = strain * span
        result = fn.simulate(
            current, backend="fem", nonlinear=False, material_mode="graph",
            length_unit="m", stretch_ratio=1 + strain, pct=pct,
        )
        node_rows = {node_id: row for row, node_id in enumerate(result.metadata["node_ids"])}
        left_rows = [node_rows[node_id] for node_id in sorted(left)]
        right_rows = [node_rows[node_id] for node_id in sorted(right)]
        np.testing.assert_allclose(result.displacements[left_rows, 0], 0, atol=1e-15)
        np.testing.assert_allclose(result.displacements[right_rows, 0], extension, rtol=1e-9)
        reaction = float(np.asarray(result.metadata["reactions"])[right_rows, 0].sum())
        energy_record = result.metadata["beam_energy"]
        if energy_record["status"] != "available" or energy_record["unit_system"] != "SI":
            raise ValueError("expected an available SI beam strain energy")
        energy = energy_record["strain_energy"]
        np.testing.assert_allclose(0.5 * reaction * extension, energy, rtol=1e-5, atol=0)
        return result, reaction, energy

    solved = {name: solve(current, strain) for name, current in cases.items()}
    responses = {name: {"grip_reaction_N": reaction, "strain_energy_J": energy}
                 for name, (_, reaction, energy) in solved.items()}
    report = {
        "nodes": graph.num_nodes, "members": graph.num_edges,
        "grip_nodes_per_face": len(right), "engineering_strain": strain,
        "stiff_members": {name: len(edges) for name, edges in groups.items()},
        "nominal_stiff_member_volume_m3": volumes, "responses": responses,
    }
    if compare_resistance:
        report["graph_dc"] = _compare_resistance(graph, cases, solved, solve, left, right, strain)
    return report


def _compare_resistance(reference, cases, solved, solve, left, right, strain):
    from fibernet.sim.deformed_transport import prepare_deformed_transport_3d
    from fibernet.sim.linear_transport import solve_linear_transport

    voltage = {**dict.fromkeys(left, 0.), **dict.fromkeys(right, 1.)}
    conductivity_S_per_m = 1e4
    initial = {}
    for edge_id, edge in reference.edges.items():
        chord = reference.nodes[edge.node_j].position - reference.nodes[edge.node_i].position
        initial[edge_id] = float(conductivity_S_per_m * np.pi * edge.radius**2 / np.linalg.norm(chord))

    def resistance(graph, conductance):
        dc = solve_linear_transport(graph, conductance, voltage, length_unit="m")
        np.testing.assert_allclose(dc.boundary_power_W, dc.dissipated_power_W, rtol=1e-9)
        return 1. / dc.dissipated_power_W  # 1 V end-to-end: R = V² / P.

    r0 = resistance(reference, initial)

    def changed(current, result, e, reaction):
        translated, conductance, _ = prepare_deformed_transport_3d(
            current, translations_m_by_id={int(i): list(u[:3]) for i, u in
                                            zip(result.metadata["node_ids"], result.displacements)},
            reference_conductance_S=initial, length_unit="m",
        )
        return {"engineering_strain": e, "grip_reaction_N": reaction,
                "relative_resistance_change": resistance(translated, conductance) / r0 - 1.}

    target_reaction_N = .65
    rows = {}
    for name in ("parallel", "transverse"):
        graph = cases[name]
        result, reaction, _ = solved[name]
        # Calibrate the strain from the linear reaction and solve again.
        force_matched_strain = strain * target_reaction_N / reaction
        matched, achieved, _ = solve(graph, force_matched_strain)
        np.testing.assert_allclose(achieved, target_reaction_N, rtol=1e-8)
        rows[name] = {"equal_strain": changed(graph, result, strain, reaction),
                      "equal_grip_reaction": changed(graph, matched, force_matched_strain, achieved)}
    return {"reference_resistance_ohm": r0, "conductivity_S_per_m": conductivity_S_per_m,
            "voltage_difference_V": 1., "target_grip_reaction_N": target_reaction_N,
            "model": "one-way fixed-area and fixed-conductivity graph DC", "layouts": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-resistance", action="store_true",
                        help="also compare geometry-only DC at equal strain and equal grip reaction")
    print(json.dumps(run_example(compare_resistance=parser.parse_args().compare_resistance),
                     indent=2, allow_nan=False))
