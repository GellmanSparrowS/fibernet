"""Compare fixed and compliant rims on a synthetic breakable fiber web.

Run from the source checkout with FiberNet 4.90.3 or later.
"""

import argparse
import json

import numpy as np

from fibernet.examples.fiber_adhesion_web import _extend_anchors
from fibernet.examples.fiber_strand_web import IMPACT_XY, WORK, build_strand_web
from fibernet.sim.fiber_adhesion import (
    BilinearPointJunction,
    simulate_fiber_sphere_adhesion,
)


def compare_supports(time_step_s):
    duration_s = 0.018
    radius_m = 0.001
    incident_speed_m_s = 0.22
    mass_kg = 1e-6
    graph, rim, masses, pairs, seams = build_strand_web()
    distal, tails = _extend_anchors(graph, rim, masses)
    settings = dict(
        nodal_masses_kg=masses,
        axial_EA_N=0.001,
        sphere_center_m=(*IMPACT_XY, 0.0016),
        sphere_velocity_m_per_s=(0, 0, -incident_speed_m_s),
        sphere_mass_kg=mass_kg,
        sphere_radius_m=radius_m,
        contact_kappa_N_per_m2=137.0,
        work_per_length_J_per_m=WORK["uniform-high"],
        edge_work_overrides_J_per_m=dict.fromkeys(tails, 0.0),
        interaction_range_m=0.0004,
        time_step_s=time_step_s,
        steps=round(duration_s / time_step_s),
        save_every=round(6e-5 / time_step_s),
        contact_integration="checked_gauss",
        junction_pairs=pairs,
        junction_material=BilinearPointJunction(0.5, 1e-6, 5e-12),
        body_seam_stencils=tuple(site.stencil for site in seams),
        body_seam_material=BilinearPointJunction(1.5, 3e-6, 2e-11),
        body_seam_compression_ratio=0.0,
    )
    cases = {}
    for name, fixed in (("fixed_rim", distal + rim), ("compliant_rim", distal)):
        result = simulate_fiber_sphere_adhesion(
            graph, fixed_node_ids=fixed, **settings
        )
        rows = [result.node_ids.index(node) for node in fixed]
        if np.any(
            result.fiber_positions_m[:, rows] != result.fiber_positions_m[0, rows]
        ):
            raise ValueError("Fixed nodes moved")
        ledger_J = (
            result.energy_J[:, -1]
            + result.junction_energy_J.sum(axis=1)
            + result.body_seam_energy_J.sum(axis=1)
        )
        energy_residual = float(np.max(np.abs(ledger_J - ledger_J[0])))
        energy_residual /= 0.5 * mass_kg * incident_speed_m_s**2
        if not energy_residual < 1e-5:
            raise ValueError("Energy ledger did not close")
        junctions = result.junction_failure_steps
        strands = result.body_seam_failure_steps
        gap_m = result.minimum_surface_gap_m
        near = np.flatnonzero(gap_m < 0.0)
        if not near.size:
            raise ValueError("Expected at least one compressive contact")
        opened = np.any(gap_m[near[0] + 1 :] > 1e-7)
        cases[name] = dict(
            numerical_junction_failure_count=int(np.count_nonzero(junctions >= 0)),
            junction_fracture_status=result.junction_fracture_status,
            numerical_strand_failure_count=int(np.count_nonzero(strands >= 0)),
            numerical_first_junction_failure_s=_earliest_failure(junctions, time_step_s),
            numerical_first_strand_failure_s=_earliest_failure(strands, time_step_s),
            junction_rupture_work_J=float(result.junction_energy_J[-1, 1]),
            strand_rupture_work_J=float(result.body_seam_energy_J[-1, 1]),
            final_sphere_vertical_velocity_m_s=float(
                result.sphere_velocities_m_per_s[-1, 2]
            ),
            final_minimum_gap_m=float(gap_m[-1]),
            opened_after_first_compression=bool(opened),
            relative_energy_residual=energy_residual,
        )
    return dict(
        duration_s=duration_s, time_step_s=time_step_s, nodes=graph.num_nodes,
        edges=graph.num_edges, cases=cases
    )


def _earliest_failure(steps, time_step_s):
    failed = steps[steps >= 0]
    return float(failed.min() * time_step_s) if failed.size else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-step", type=float, choices=(2e-6, 1.5e-6), default=2e-6)
    print(json.dumps(compare_supports(parser.parse_args().time_step), allow_nan=False))
