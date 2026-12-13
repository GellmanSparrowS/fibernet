"""Pull a connected beam network with two fibre bonds and one collector bond.

Run: python -m examples.coupled_bond_pull_off
The bonds already exist. This synthetic quasi-static example does not model
deposition, collision, heating, rebonding, or measured material parameters.
"""

import json

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import root

from fibernet.core.structure_graph import StructureGraph
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim._cohesive_junction import BilinearPointJunction


def _fixture(segments):
    length = np.linspace(-60e-6, 60e-6, segments + 1)
    stride = segments + 1
    radius = 4e-6
    points = np.vstack([
        np.column_stack((length, np.zeros(stride), np.full(stride, 4.25e-6))),
        *(np.column_stack((np.full(stride, x), length, np.full(stride, 12.75e-6)))
          for x in (-20e-6, 20e-6)),
    ])
    graph = StructureGraph(dimension=3, tolerance=1e-12)
    ids = tuple(graph.add_node(x, merge=False) for x in points)
    beam_edges = [(i * stride + j, i * stride + j + 1)
                  for i in range(3) for j in range(segments)]
    ties = [(1, stride + 1), (segments - 1, 2 * stride + segments - 1)]
    for a, b in beam_edges:
        graph.add_edge(ids[a], ids[b], radius=radius)
    for a, b in ties:
        graph.add_edge(ids[a], ids[b], radius=0.8e-6)
    row = {node: i for i, node in enumerate(ids)}
    connectivity = np.array([(row[e.node_i], row[e.node_j]) for e in graph.edges.values()]).T
    radii = np.array([e.radius for e in graph.edges.values()])
    fixed = [i * stride + j for i in range(3) for j in (0, segments)]
    beam = BeamFrameFEM(8e6, 0.29)

    def solve(force):
        return beam.solve_3d(connectivity, points, radii, forces=force,
                             fixed_nodes=fixed, damping=0)["u"][:, :3]

    # Unit virtual load for the actuator, then one for each local opening.
    ports = np.zeros((4, len(points), 3))
    upper = (stride + segments // 2, 2 * stride + segments // 2)
    lower = (segments // 3, 2 * segments // 3)
    ports[0, list(upper), 2] = 0.5
    for k, (a, b) in enumerate(zip(lower, upper), start=1):
        ports[k, a, 2] = -1
        ports[k, b, 2] = 1
    ports[3, segments // 2, 2] = 1
    return points, solve, ports, radius, stride


def _pull(laws, fractions, model, steps=480):
    points, solve, ports, radius, stride = model
    unit_displacements = np.stack([solve(load) for load in ports])
    compliance = np.einsum("ijk,ljk->il", ports, unit_displacements)
    np.testing.assert_allclose(compliance, compliance.T, rtol=1e-10, atol=5e-10)
    actuator_gain = compliance[1:, 0] / compliance[0, 0]
    local = compliance[1:, 1:] - np.outer(compliance[1:, 0], compliance[0, 1:]) / compliance[0, 0]
    local = 0.5 * (local + local.T)
    if np.linalg.eigvalsh(local)[0] <= 0:
        raise RuntimeError("The local elastic compliance must be positive definite")
    softening = [law.peak_N / (law.failure_m - law.onset_m) for law in laws]
    lowest_tangent = np.linalg.eigvalsh(np.linalg.inv(local) - np.diag(fractions * softening))[0]
    if lowest_tangent <= 0:
        raise RuntimeError("This example requires a positive tangent throughout softening")

    def trial(opening, maximum):
        result = np.array([law.trial([max(0.0, gap)], [old])
                           for law, gap, old in zip(laws, opening, maximum)])[:, :, 0]
        peak_opening, stiffness, storage, spent = result.T
        return (peak_opening, fractions * stiffness * np.maximum(opening, 0),
                fractions * storage, fractions * spent)

    maximum = np.zeros(3)
    opening = np.zeros(3)
    previous_spent = np.zeros(3)
    failure = [None] * 3
    trajectory = np.r_[np.linspace(0, 860e-9, steps + 1),
                       np.linspace(860e-9, 0, steps + 1)[1:]]
    records = []
    for i, target in enumerate(trajectory):
        def residual(gap_nm):
            gap = gap_nm * 1e-9
            _, traction, _, _ = trial(gap, maximum)
            return (gap + local @ traction - actuator_gain * target) * 1e9

        candidate = root(residual, opening * 1e9, method="hybr", options={"xtol": 1e-10})
        if not np.isfinite(candidate.x).all() or max(abs(residual(candidate.x))) > 1e-7:
            raise RuntimeError("No equilibrium on the prescribed displacement step")
        opening = candidate.x * 1e-9
        new_maximum, traction, storage, spent = trial(opening, maximum)
        force = (target + compliance[0, 1:] @ traction) / compliance[0, 0]
        coefficients = np.r_[force, -traction]
        nodal_load = np.einsum("i,ijk->jk", coefficients, ports)
        displacement = np.einsum("i,ijk->jk", coefficients, unit_displacements)
        if i % max(1, steps // 10) == 0:
            np.testing.assert_allclose(displacement, solve(nodal_load), rtol=1e-7, atol=1e-14)
        moved = points + displacement
        if (moved[:stride, 2].min() <= radius or
                moved[stride:, 2].min() - moved[:stride, 2].max() <= 2 * radius):
            raise RuntimeError("Beam envelopes outside the nonpenetrating fixture")
        for k, law in enumerate(laws):
            if fractions[k] and failure[k] is None and new_maximum[k] >= law.failure_m:
                failure[k] = [float(trajectory[i - 1]), float(target)]
        if np.any(spent < previous_spent):
            raise RuntimeError("Dissipation decreased on an accepted step")
        maximum, previous_spent = new_maximum, spent
        elastic = 0.5 * np.sum(nodal_load * displacement) + storage.sum()
        records.append((force, elastic, spent.sum()))
    values = np.asarray(records)
    for k in (steps, 2 * steps):
        work = trapezoid(values[:k + 1, 0], trajectory[:k + 1])
        np.testing.assert_allclose(work, values[k, 1:].sum(), rtol=4e-4, atol=1e-18)
    names = ("fiber_fiber_left", "fiber_fiber_right", "fiber_collector")
    return {
        "failure_actuator_bracket_m": dict(zip(names, failure)),
        "maximum_opening_m_by_interface": dict(zip(names, maximum.tolist())),
        "peak_actuator_force_N": float(values[:, 0].max()),
        "actuator_cycle_work_J": float(trapezoid(values[:, 0], trajectory)),
        "fracture_dissipation_J_by_interface": dict(zip(names, previous_spent.tolist())),
        "minimum_tangent_bound_N_per_m": float(lowest_tangent),
    }


def main():
    weak = BilinearPointJunction(0.12, 12e-9, 1.5e-15)
    strong = BilinearPointJunction(0.11, 22e-9, 12.1e-15)
    collector = BilinearPointJunction(0.18, 18e-9, 5.4e-15)
    model = _fixture(12)
    fractions = np.array([1.0, 0.85, 0.65])
    result = {
        "weak_fiber_bond": _pull((weak, strong, collector), fractions, model),
        "weak_collector_bond": _pull((collector, strong, weak), fractions, model),
        "no_bonds": _pull((weak, strong, collector), np.zeros(3), model),
    }
    left = [result[k]["failure_actuator_bracket_m"]["fiber_fiber_left"]
            for k in ("weak_fiber_bond", "weak_collector_bond")]
    collector_failure = result["weak_collector_bond"]["failure_actuator_bracket_m"]["fiber_collector"]
    if left[0] is None or left[1] is None or left[1][0] <= left[0][1] or collector_failure is not None:
        raise RuntimeError("The weakened collector control lost the expected load-path contrast")
    if any(result["no_bonds"]["fracture_dissipation_J_by_interface"].values()):
        raise RuntimeError("An unbonded control cannot accumulate fracture work")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
