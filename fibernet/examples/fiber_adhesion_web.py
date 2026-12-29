# SPDX-License-Identifier: MIT
"""Compare sphere contact and adhesion patterns on a generated orb web."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.fiber_adhesion import simulate_fiber_sphere_adhesion


def build_web():
    """Generate the synthetic radial/spiral benchmark, in SI units."""
    graph = StructureGraph(dimension=3, tolerance=1e-12)
    graph.metadata["length_unit"] = "m"
    spokes, turns = 16, 6
    inner, outer, rim, step = .002, .018, .020, .0008
    dtheta = 2 * math.pi / spokes
    intervals = spokes * turns
    radius_step = (outer - inner) / intervals

    def point(radius, theta):
        return (radius * math.cos(theta), radius * math.sin(theta), 0.)

    center = graph.add_node((0., 0., 0.))
    crossings = [graph.add_node(point(inner + radius_step * k, dtheta * k))
                 for k in range(intervals + 1)]
    anchors = [graph.add_node(point(rim, dtheta * k)) for k in range(spokes)]
    for arm, anchor in enumerate(anchors):
        hits = list(range(arm, intervals + 1, spokes))
        sequence = [center, *(crossings[k] for k in hits), anchor]
        radii = [0., *(inner + radius_step * k for k in hits), rim]
        for a, b, r0, r1 in zip(sequence[:-1], sequence[1:], radii[:-1], radii[1:]):
            pieces = math.ceil((r1 - r0) / step)
            for j in range(1, pieces):
                middle = graph.add_node(point(r0 + (r1 - r0) * (j / pieces), arm * dtheta))
                graph.add_edge(a, middle, radius=.000075)
                a = middle
            graph.add_edge(a, b, radius=.000075)
    spiral_ids = []
    for k, (a, b) in enumerate(zip(crossings[:-1], crossings[1:])):
        pieces = math.ceil((inner + (k + 1) * radius_step) * dtheta / step)
        for j in range(1, pieces):
            t = k + j / pieces
            middle = graph.add_node(point(inner + radius_step * t, dtheta * t))
            spiral_ids.append(graph.add_edge(a, middle, radius=.00005))
            a = middle
        spiral_ids.append(graph.add_edge(a, b, radius=.00005))
    graph.metadata["spiral_edge_ids"] = tuple(spiral_ids)
    masses = dict.fromkeys(graph.nodes, 0.)
    for e in graph.edges.values():
        ell = float(np.linalg.norm(graph.nodes[e.node_j].position - graph.nodes[e.node_i].position))
        half = .5 * 1200 * math.pi * e.radius**2 * ell
        masses[e.node_i] += half
        masses[e.node_j] += half
    return graph, tuple(anchors), masses


def summarize(result, time_step):
    gap = result.minimum_surface_gap_m
    steps = np.flatnonzero(gap < 0.)
    onset = int(steps[0]) if len(steps) else None
    intervals = []
    if onset is not None:
        transitions = np.flatnonzero(np.diff(np.r_[False, gap > 1e-7, False]))
        for i, (a, b) in enumerate(zip(transitions[::2], transitions[1::2])):
            if a > onset and b - a >= 3:
                next_start = transitions[2 * (i + 1)] if 2 * (i + 1) < len(transitions) else len(gap)
                # Falling below the reporting threshold is not compression.
                recontact = bool(np.any(gap[b:next_start] < 0.))
                intervals.append(dict(start_s=float(a * time_step),
                                      end_s=float(min(b, len(gap) - 1) * time_step),
                                      recontact=recontact,
                                      peak_gap_m=float(np.max(gap[a:b]))))
    total = result.energy_ledger_J
    peak = float(np.max(abs(total - total[0])))
    return dict(first_compression_s=None if onset is None else onset * time_step,
                above_gap_intervals=intervals,
                peak_absolute_energy_residual_J=peak,
                final_gap_m=float(gap[-1]),
                final_sphere_velocity_m_per_s=result.sphere_velocities_m_per_s[-1].tolist())


def _coating_cases(graph, compare_coatings):
    if not compare_coatings:
        return (("without_adhesion", 0., None), ("with_adhesion", 1e-7, None)), None
    spiral_ids = graph.metadata["spiral_edge_ids"]
    length = {i: float(np.linalg.norm(graph.nodes[e.node_j].position - graph.nodes[e.node_i].position))
              for i, e in graph.edges.items()}
    total_length = math.fsum(length.values())
    spiral_length = math.fsum(length[i] for i in spiral_ids)
    scale = total_length / spiral_length
    uniform = 1e-7
    per_spiral = uniform * scale
    cases = (("uniform", uniform, None),
             ("spiral_only", 0., dict.fromkeys(spiral_ids, per_spiral)))
    return cases, dict(total_fiber_length_m=total_length, spiral_fiber_length_m=spiral_length,
                       uniform_work_per_length_J_per_m=uniform,
                       spiral_work_per_length_J_per_m=per_spiral,
                       nominal_work_J=uniform * total_length)


def _extend_anchors(graph, rim, masses):
    """Add identical dry, inclined tails to both support conditions."""
    distal, tails = [], []
    radius = .000075
    for node_id in rim:
        start = graph.nodes[node_id].position
        x, y, z = start
        end = (1.30 * x, 1.30 * y, z - .008)
        other_id = graph.add_node(end)
        distal.append(other_id)
        tails.append(graph.add_edge(node_id, other_id, radius=radius))
        length = float(np.linalg.norm(np.asarray(end) - start))
        half_mass = .5 * 1200 * math.pi * radius**2 * length
        masses[node_id] += half_mass
        masses[other_id] = half_mass
    return tuple(distal), tuple(tails)


def run(output, *, time_step=6e-6, until=.024, compare_coatings=False,
        compare_anchors=False):
    if compare_coatings and compare_anchors:
        raise ValueError("choose only one web comparison")
    graph, anchors, masses = build_web()
    out = Path(output)
    if time_step not in (6e-6, 3e-6) or until not in (.006, .024):
        raise ValueError("unsupported web benchmark timestep or duration")
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = dict(nodal_masses_kg=masses, fixed_node_ids=anchors, axial_EA_N=.001,
                    sphere_center_m=(.0002, .0007, .0016), sphere_velocity_m_per_s=(0., 0., -.1),
                    sphere_mass_kg=1e-6, sphere_radius_m=.001, contact_kappa_N_per_m2=137.,
                    interaction_range_m=.0004, time_step_s=time_step,
                    steps=round(until / time_step), save_every=40)
    if compare_anchors:
        distal, tails = _extend_anchors(graph, anchors, masses)
        overrides = dict.fromkeys(tails, 0.)
        cases = [(f"{boundary}_{coating_name}", work, overrides, fixed)
                 for boundary, fixed in (("fixed_rim", distal + anchors),
                                         ("compliant_rim", distal))
                 for coating_name, work in (("dry", 0.), ("coated", 4e-7))]
        settings.update(sphere_velocity_m_per_s=(0., 0., -.25),
                        contact_integration="checked_gauss", record_cohesive_force=True,
                        save_every=20)
    else:
        coating_cases, coating = _coating_cases(graph, compare_coatings)
        cases = [(key, work, overrides, anchors) for key, work, overrides in coating_cases]
    report = dict(model="synthetic conservative axial web with a free sphere",
                  nodes=graph.num_nodes, edges=graph.num_edges, time_step_s=time_step,
                  duration_s=settings["steps"] * time_step)
    if compare_anchors:
        report["anchor_support"] = dict(rim_node_ids=anchors, distal_node_ids=distal,
                                        nonadhesive_tail_edge_ids=tails,
                                        impact_speed_m_per_s=.25,
                                        coated_work_per_length_J_per_m=4e-7)
    elif coating is not None:
        report["coating"] = coating
    with TemporaryDirectory(prefix=".fiber-adhesion-", dir=out.parent) as tmp:
        stage = Path(tmp)
        for key, w, overrides, fixed in cases:
            r = simulate_fiber_sphere_adhesion(
                graph, **dict(settings, fixed_node_ids=fixed), work_per_length_J_per_m=w,
                edge_work_overrides_J_per_m=overrides)
            report[key] = summarize(r, time_step)
            extra = {}
            if compare_anchors:
                rim_rows = [r.node_ids.index(node_id) for node_id in anchors]
                z = r.fiber_positions_m[:, rim_rows, 2]
                report[key].update(
                    maximum_sampled_depth_below_initial_plane_m=max(
                        0., -float(r.sphere_centers_m[:, 2].min())),
                    maximum_sampled_rim_vertical_motion_m=float(np.max(np.abs(z - z[:1]))))
                extra = dict(fixed_node_ids=np.array(fixed),
                             sphere_cohesive_force_N=r.sphere_cohesive_force_N)
            np.savez_compressed(stage / f"{key}.npz", node_ids=np.array(r.node_ids),
                edges=np.array([(e.node_i,e.node_j) for e in graph.edges.values()]),
                saved_steps=r.saved_steps, fiber_positions_m=r.fiber_positions_m,
                sphere_centers_m=r.sphere_centers_m, sphere_velocities_m_per_s=r.sphere_velocities_m_per_s,
                sphere_contact_force_N=r.sphere_contact_force_N, minimum_surface_gap_m=r.minimum_surface_gap_m,
                energy_J=r.energy_J, **extra)
        (stage / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        out.mkdir()
        for name in (*(f"{key}.npz" for key, *_ in cases), "summary.json"):
            (stage / name).replace(out / name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--time-step", choices=(6e-6, 3e-6), default=6e-6, type=float)
    parser.add_argument("--until", choices=(.006, .024), default=.024, type=float)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare-coatings", action="store_true",
                       help="Compare uniform and spiral-only coatings at equal nominal work.")
    modes.add_argument("--compare-anchors", action="store_true",
                       help="Compare fixed and compliant web rims, dry and coated.")
    a = parser.parse_args()
    report = run(a.output, time_step=a.time_step, until=a.until,
                 compare_coatings=a.compare_coatings, compare_anchors=a.compare_anchors)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
