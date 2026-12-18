# SPDX-License-Identifier: MIT
"""Replay per-edge loads when simultaneous contacts cancel in the net force.

Run from a source checkout: python -m examples.contact_force_cancellation
This synthetic dry example reports saved states, not continuous contact
intervals. Integrals of force magnitudes are not resultant vector impulses.
"""

import json

import numpy as np

from fibernet import StructureGraph
from fibernet.sim.affine_sphere_contact import evaluate_affine_segment
from fibernet.sim.fiber_adhesion import simulate_fiber_sphere_adhesion

_RADIUS = 2. ** -16
_DURATION_S = .001
_KAPPA = 210.


def _fixture(offset):
    span = 3. * _RADIUS
    travel = .7 * _RADIUS
    y = .31713 * travel
    z = _RADIUS * (1. - 2. ** -18)
    ids = [2**53 + i for i in (33, 42, 57, 77)]
    points = [(-span, y, z), (span, y, z), (-span, -y, -z - offset),
              (span, -y, -z - offset)]
    edges = [
        {"id": 2**53 + i, "node_i": ids[a], "node_j": ids[b], "radius": _RADIUS / 4.}
        for i, a, b in ((151, 0, 1), (158, 2, 3), (169, 0, 2), (180, 1, 3))
    ]
    graph = StructureGraph.from_dict({
        "dimension": 3,
        "nodes": [{"id": i, "position": p} for i, p in zip(ids, points)],
        "edges": edges,
    })
    speed = travel / _DURATION_S
    velocities = {i: (0., v, 0.) for i, v in zip(ids, (-speed, -speed, speed, speed))}
    return graph, velocities


def _case(steps, offset):
    graph, velocities = _fixture(offset)
    dt = _DURATION_S / steps
    motion = simulate_fiber_sphere_adhesion(
        graph, fixed_node_ids=[], nodal_masses_kg=dict.fromkeys(graph.nodes, 1e-5),
        nodal_velocities_m_per_s=velocities, axial_EA_N=1e-9,
        sphere_center_m=(0., 0., 0.), sphere_velocity_m_per_s=(0., 0., 0.),
        sphere_mass_kg=1e-8, sphere_radius_m=.75 * _RADIUS,
        contact_kappa_N_per_m2=_KAPPA, work_per_length_J_per_m=0.,
        interaction_range_m=_RADIUS / 16., time_step_s=dt, steps=steps, save_every=1,
    )
    rows = {i: r for r, i in enumerate(motion.node_ids)}
    forces = np.empty((steps + 1, len(motion.edge_ids), 3))
    for i, eid in enumerate(motion.edge_ids):
        edge = graph.edges[eid]
        a, b = edge.node_i, edge.node_j
        length = float(np.linalg.norm(graph.nodes[a].position - graph.nodes[b].position))
        for k, (xyz, center) in enumerate(zip(motion.fiber_positions_m, motion.sphere_centers_m)):
            forces[k, i] = evaluate_affine_segment(
                xyz[rows[a]], xyz[rows[b]], center,
                sphere_radius=.75 * _RADIUS, fiber_radius=edge.radius,
                kappa=_KAPPA, reference_length=length,
            ).sphere_force
    error = np.linalg.norm(forces.sum(axis=1) - motion.sphere_contact_force_N, axis=1)
    magnitude = np.linalg.norm(forces, axis=2)
    impulse = .5 * dt * (magnitude[:-1] + magnitude[1:]).sum(axis=0)
    return {
        "steps": steps,
        "minimum_saved_gap_m": float(np.min(motion.minimum_surface_gap_m)),
        "peak_resultant_N": float(np.max(np.linalg.norm(motion.sphere_contact_force_N, axis=1))),
        "peak_replay_residual_N": float(np.max(error)),
        "edges": [
            {"edge_id": str(eid), "active_samples": int(np.count_nonzero(magnitude[:, i])),
             "peak_force_norm_N": float(np.max(magnitude[:, i])),
             "force_norm_integral_N_s": float(impulse[i])}
            for i, eid in enumerate(motion.edge_ids)
        ],
    }


def run_example():
    """Compare saved-time resolution and a one-contact negative control."""
    return {
        "symmetric_coarse": _case(8, 0.),
        "symmetric_fine": _case(1024, 0.),
        "one_contact_fine": _case(1024, 3. * _RADIUS * 2. ** -18),
    }


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
