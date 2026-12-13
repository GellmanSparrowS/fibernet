"""Controlled pull-off diagnostic for two crossing charged beams (source example).

Run with `python -m examples.charged_pulloff_reference` from a checkout.
The local opening is prescribed; the pulling point is offset from the junction.
The nonzero separation is a numerical reference, not a modeled contact event.
The cohesive law is illustrative, with no material fit or deposition prediction.
"""
import json

import numpy as np
from scipy.integrate import trapezoid

from fibernet.core.structure_graph import StructureGraph
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim._electrostatic_loads import electrostatic_loads


def _fixture(n):
    radius = 5e-6
    length = 100e-6
    x = np.linspace(-length / 2, length / 2, n + 1)
    xyz = np.vstack([
        np.column_stack([x * np.cos(angle), x * np.sin(angle), np.full_like(x, h)])
        for angle, h in [(0., 5.65e-6), (np.pi / 3, 15.70e-6)]
    ])
    graph = StructureGraph(dimension=3, tolerance=1e-12)
    nodes = [graph.add_node(point, merge=False) for point in xyz]
    elem, radii, owners = [], [], {}
    for i in range(2):
        for j in range(n):
            a = i * (n + 1) + j
            edge = graph.add_edge(nodes[a], nodes[a + 1], radius=radius)
            elem.append((a, a + 1))
            radii.append(radius)
            owners[edge] = i
    graph.add_edge(nodes[1], nodes[2*n], radius=0.6e-6)
    elem.append((1, 2*n))
    radii.append(0.6e-6)
    rows = np.zeros((3, len(xyz), 3))
    low, high = n // 2, n + 1 + n // 2
    rows[0, low, 2] = 1.  # Hold the lower midpoint.
    rows[1, [low, high], 2] = [-1., 1.]  # Local opening coordinate.
    j, t = divmod(0.625*n, 1.)
    a = n + 1 + int(j)
    rows[2, [a, a + 1], 2] = [1. - t, t]  # Actuator 12.5 µm away.
    beam = BeamFrameFEM(8e6, 0.29)
    connectivity, sizes = np.asarray(elem).T, np.asarray(radii)
    fixed = [0, n, n + 1, 2*n + 1]

    def solve(force):
        return beam.solve_3d(connectivity, xyz, sizes, forces=force,
                             fixed_nodes=fixed, damping=0)["u"][:, :3]

    return graph, nodes, owners, xyz, rows, solve, radius


def _evaluate(n, charge_C, separation_work_J):
    graph, nodes, owners, xyz, rows, solve, radius = _fixture(n)
    charge = {edge: (1 - 2 * owner) * charge_C / n for edge, owner in owners.items()}
    compliance = np.stack([solve(rows[i]) for i in (0, 2)])
    response = np.einsum("ijk,ljk->il", rows[:2], compliance)
    opening = np.r_[np.linspace(0., 0.24e-6, 9, endpoint=False),
                    np.linspace(0.24e-6, 1.2e-6, 17, endpoint=False),
                    np.linspace(1.2e-6, 1.5e-6, 9)]
    cohesive_peak = 2 * separation_work_J / 1.2e-6
    traction = np.interp(opening, [0., 0.24e-6, 1.2e-6],
                         [0., cohesive_peak, 0.], right=0.)
    displacement = np.zeros_like(xyz)
    record = []
    for gap, resistance in zip(opening, traction):
        aim = np.array([0., gap])
        for _ in range(40):
            points = xyz + displacement
            if (points[:, 2].min() <= radius or
                    points[n + 1:, 2].min() - points[:n + 1, 2].max() <= 2 * radius):
                raise RuntimeError("Controlled reference left the non-overlapping geometry.")
            for node, loc in zip(nodes, points):
                graph.nodes[node].position = loc.copy()
            field = electrostatic_loads(graph, charge, owners, length_unit="m",
                                        grounded_slab=(150e-6, 4.6))
            if field.node_ids != tuple(nodes):
                raise RuntimeError("Unexpected graph-to-beam node order.")
            force = field.forces_N - resistance * rows[1]
            unrestrained = solve(force)
            control = np.linalg.solve(response, aim - np.einsum("ijk,jk->i", rows[:2], unrestrained))
            net_force = force + np.einsum("i,ijk->jk", control, rows[[0, 2]])
            update = unrestrained + np.einsum("i,ijk->jk", control, compliance)
            if np.max(np.abs(update - displacement)) <= 3e-13:
                record.append([np.sum(rows[2] * update), control[1], field.potential_J,
                               0.5 * np.sum(net_force * update)])
                displacement = update
                break
            displacement += 0.75 * (update - displacement)
        else:
            raise RuntimeError("Pull-off equilibrium did not converge.")
    stroke, force, electric, elastic = np.asarray(record).T
    change_electric = electric[-1] - electric[0]
    change_elastic = elastic[-1] - elastic[0]
    local_work = trapezoid(traction, opening)
    actuator_work = trapezoid(force, stroke)
    return {
        "local_opening_m": opening.tolist(), "actuator_position_m": stroke.tolist(),
        "actuator_force_N": force.tolist(),
        "actuator_work_J": float(actuator_work),
        "electrostatic_energy_change_J": float(change_electric),
        "elastic_energy_change_J": float(change_elastic),
        "cohesive_work_J": float(local_work),
        "work_residual_J": float(actuator_work - change_electric - change_elastic - local_work),
    }


def run():
    return {
        "model": "controlled 3D beam pull-off, prescribed cohesive law and fixed charge",
        "cases": {f"{electrical}/{interface}": _evaluate(6, q, w)
                  for electrical, q in [("uncharged", 0.), ("net_neutral", 2e-13)]
                  for interface, w in [("no_cohesion", 0.), ("cohesive", 2.8e-14)]},
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
