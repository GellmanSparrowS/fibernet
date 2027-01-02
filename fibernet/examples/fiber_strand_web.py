# SPDX-License-Identifier: MIT
"""Simulate sphere impact with separable crossings and declared strand seams."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fibernet.examples.fiber_junction_web import build_separable_web
from fibernet.sim.fiber_adhesion import BilinearPointJunction, simulate_fiber_sphere_adhesion
from fibernet.sim.fiber_strand import split_straight_spans

DURATION_S = .009
WORK = {"dry": 0., "uniform-low": 2e-7, "uniform-high": 1e-6}
IMPACT_XY = (.0002, .0007)
MATCHED = ("spiral-matched", "radial-matched")


def build_strand_web():
    """Split the 48 straight spans nearest the declared impact point."""
    return _build_strand_web()[:5]


def _build_strand_web():
    base, anchors, _, pairs, original_spiral = build_separable_web()
    target = np.array([*IMPACT_XY, 0.])

    def distance(item):
        edge_id, edge = item
        a, b = (base.nodes[i].position for i in (edge.node_i, edge.node_j))
        return float(np.linalg.norm((a + b)*.5 - target)), edge_id

    ids = sorted(base.edges.items(), key=distance)[:48]
    graph, seams = split_straight_spans(base, {i: .5 for i, _ in ids})
    mass = dict.fromkeys(graph.nodes, 0.)
    for edge in graph.edges.values():
        a, b = edge.node_i, edge.node_j
        length = float(np.linalg.norm(graph.nodes[b].position - graph.nodes[a].position))
        half = .5*1200*math.pi*edge.radius**2*length
        mass[a] += half
        mass[b] += half
    spiral_parents = set(original_spiral)
    spiral = spiral_parents.intersection(graph.edges)
    for seam in seams:
        if seam.parent_edge_id in spiral_parents:
            spiral.update(seam.physical_edges)
    return graph, anchors, mass, pairs, seams, spiral


def _matched_coating(graph, spiral, choice):
    ids = set(graph.edges)
    selected = spiral if choice == "spiral-matched" else ids - spiral
    lengths = {i: float(np.linalg.norm(graph.nodes[e.node_j].position
                                      - graph.nodes[e.node_i].position))
               for i, e in graph.edges.items()}
    nominal = WORK["uniform-low"] * math.fsum(lengths.values())
    local_work = nominal / math.fsum(lengths[i] for i in sorted(selected))
    return dict.fromkeys(sorted(selected), local_work), nominal, local_work


def run(output, *, time_step_s=1.5e-6, coating="dry",
        contact_integration="reference", duration_s=DURATION_S,
        record_cohesive_force=False):
    """Write per-step energies and break events plus sampled fiber frames."""
    if time_step_s not in (1.5e-6, .75e-6) or coating not in (*WORK, *MATCHED):
        raise ValueError("use a supported benchmark time step and coating")
    if duration_s not in (DURATION_S, .018):
        raise ValueError("benchmark duration must be 0.009 or 0.018 s")
    if duration_s == .018 and time_step_s == .75e-6:
        raise ValueError("the 0.018 s benchmark requires a 1.5e-6 s step")
    if contact_integration not in ("reference", "checked_gauss"):
        raise ValueError("choose reference or checked_gauss contact integration")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    graph, anchors, mass, pairs, seams, spiral = _build_strand_web()
    global_work = WORK.get(coating, 0.)
    overrides = None
    if coating in MATCHED:
        overrides, nominal, local_work = _matched_coating(graph, spiral, coating)
    result = simulate_fiber_sphere_adhesion(
        graph, nodal_masses_kg=mass, fixed_node_ids=anchors, axial_EA_N=.001,
        sphere_center_m=(*IMPACT_XY, .0016), sphere_velocity_m_per_s=(0., 0., -.22),
        sphere_mass_kg=1e-6, sphere_radius_m=.001, contact_kappa_N_per_m2=137.,
        work_per_length_J_per_m=global_work, interaction_range_m=.0004,
        edge_work_overrides_J_per_m=overrides,
        time_step_s=time_step_s, steps=round(duration_s/time_step_s), save_every=80,
        contact_integration=contact_integration,
        record_cohesive_force=record_cohesive_force,
        junction_pairs=pairs, junction_material=BilinearPointJunction(.5, 1e-6, 5e-12),
        body_seam_stencils=tuple(site.stencil for site in seams),
        body_seam_material=BilinearPointJunction(1.5, 3e-6, 2e-11),
        body_seam_compression_ratio=0.,
    )
    ledger = (result.energy_J[:, -1] + result.junction_energy_J.sum(axis=1)
              + result.body_seam_energy_J.sum(axis=1))
    summary = dict(
        coating=coating, work_per_length_J_per_m=global_work, duration_s=duration_s,
        contact_integration=contact_integration,
        contact_evaluation_counts=dict(result.contact_evaluation_counts),
        time_step_s=time_step_s, nodes=graph.num_nodes, edges=graph.num_edges,
        junctions=len(pairs), numerical_junction_failure_count=int(np.count_nonzero(result.junction_failure_steps >= 0)),
        junction_fracture_status=result.junction_fracture_status,
        strand_seams=len(seams), numerical_strand_seam_failure_count=int(np.count_nonzero(result.body_seam_failure_steps >= 0)),
        final_gap_m=float(result.minimum_surface_gap_m[-1]),
        peak_absolute_energy_residual_J=float(np.max(np.abs(ledger - ledger[0]))),
    )
    optional_arrays = {}
    if result.sphere_cohesive_force_N is not None:
        optional_arrays["sphere_cohesive_force_N"] = result.sphere_cohesive_force_N
    if overrides is not None:
        summary.update(
            nominal_coating_work_J=nominal, coated_edges=len(overrides),
            coated_edge_work_per_length_J_per_m=local_work,
            final_coated_gap_m=float(result.minimum_coated_surface_gap_m[-1]),
        )
        optional_arrays.update(
            edge_work_per_length_J_per_m=np.array([overrides.get(i, 0.) for i in result.edge_ids]),
            minimum_coated_surface_gap_m=result.minimum_coated_surface_gap_m,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fiber-strand-", dir=output.parent) as temporary:
        stage = Path(temporary)
        np.savez_compressed(
            stage/"trajectory.npz", node_ids=result.node_ids, edge_ids=result.edge_ids,
            edges=np.array([(graph.edges[i].node_i, graph.edges[i].node_j) for i in result.edge_ids]),
            saved_steps=result.saved_steps, fiber_positions_m=result.fiber_positions_m,
            sphere_centers_m=result.sphere_centers_m,
            sphere_velocities_m_per_s=result.sphere_velocities_m_per_s,
            minimum_surface_gap_m=result.minimum_surface_gap_m, energy_J=result.energy_J,
            junction_pairs=result.junction_pairs, junction_energy_J=result.junction_energy_J,
            junction_failure_steps=result.junction_failure_steps,
            junction_fracture_status=result.junction_fracture_status,
            body_seam_stencils=result.body_seam_stencils,
            body_seam_parent_edge_ids=[site.parent_edge_id for site in seams],
            body_seam_half_edge_ids=[site.physical_edges for site in seams],
            body_seam_energy_J=result.body_seam_energy_J,
            body_seam_failure_steps=result.body_seam_failure_steps,
            **optional_arrays,
        )
        (stage/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        output.mkdir()
        for name in ("trajectory.npz", "summary.json"):
            (stage/name).replace(output/name)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--time-step", type=float, choices=(1.5e-6, .75e-6), default=1.5e-6)
    parser.add_argument("--coating", choices=(*WORK, *MATCHED), default="dry")
    parser.add_argument("--contact-integration", choices=("reference", "checked_gauss"), default="reference")
    parser.add_argument("--duration", type=float, choices=(.009, .018), default=DURATION_S)
    parser.add_argument("--record-cohesive-force", action="store_true",
                        help="save the signed force on the sphere due to adhesion")
    args = parser.parse_args()
    if args.duration == .018 and args.time_step == .75e-6:
        parser.error("--duration 0.018 requires --time-step 0.0000015")
    summary = run(args.output, time_step_s=args.time_step, coating=args.coating,
                  contact_integration=args.contact_integration, duration_s=args.duration,
                  record_cohesive_force=args.record_cohesive_force)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
