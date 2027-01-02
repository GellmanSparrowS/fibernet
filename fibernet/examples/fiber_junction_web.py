# SPDX-License-Identifier: MIT
"""Run a synthetic sphere impact on an orb web with separable crossings."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.examples.fiber_adhesion_web import build_web
from fibernet.sim.fiber_adhesion import BilinearPointJunction, simulate_fiber_sphere_adhesion


def build_separable_web():
    """Keep the strand geometry, splitting only radial/spiral crossings."""
    original, anchors, _ = build_web()
    spiral = set(original.metadata["spiral_edge_ids"])
    all_spiral = {node for i in spiral for node in
                  (original.edges[i].node_i, original.edges[i].node_j)}
    all_radial = {node for i,e in original.edges.items() if i not in spiral
                  for node in (e.node_i,e.node_j)}
    graph = StructureGraph(dimension=3, tolerance=original.tolerance)
    graph.metadata["length_unit"] = "m"
    nodes = {i: graph.add_node(n.position, merge=False) for i,n in original.nodes.items()}
    split = {i: graph.add_node(original.nodes[i].position, merge=False)
             for i in sorted(all_spiral & all_radial)}
    pairs = tuple((nodes[i], j) for i,j in split.items())
    mass = dict.fromkeys(graph.nodes, 0.)
    coated = []
    for i,e in original.edges.items():
        a,b=e.node_i,e.node_j
        first,second=(split.get(a,nodes[a]),split.get(b,nodes[b])) if i in spiral else (nodes[a],nodes[b])
        edge_id=graph.add_edge(first,second,radius=e.radius)
        if i in spiral:
            coated.append(edge_id)
        length=float(np.linalg.norm(graph.nodes[second].position-graph.nodes[first].position))
        half=.5*1200*math.pi*e.radius**2*length
        mass[first]+=half
        mass[second]+=half
    return graph, tuple(nodes[i] for i in anchors), mass, pairs, tuple(coated)


def run(output, *, time_step_s=2e-6, coating="dry"):
    """Write the trajectory and event summaries only after solving."""
    if time_step_s not in (1e-6,2e-6) or coating not in ("dry","spiral"):
        raise ValueError("use a supported benchmark time step or coating")
    output=Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    graph,anchors,mass,pairs,spiral=build_separable_web()
    material=BilinearPointJunction(stiffness_N_per_m=.5,peak_N=1e-6,fracture_work_J=5e-12)
    r=simulate_fiber_sphere_adhesion(
        graph,nodal_masses_kg=mass,fixed_node_ids=anchors,axial_EA_N=.001,
        sphere_center_m=(.0002,.0007,.0016),sphere_velocity_m_per_s=(0.,0.,-.22),
        sphere_mass_kg=1e-6,sphere_radius_m=.001,contact_kappa_N_per_m2=137.,
        work_per_length_J_per_m=0.,interaction_range_m=.0004,
        time_step_s=time_step_s,steps=round(.009/time_step_s),save_every=40,
        junction_pairs=pairs,junction_material=material,
        edge_work_overrides_J_per_m=dict.fromkeys(spiral,2e-7) if coating=="spiral" else None,
    )
    total=r.energy_J[:,-1]+r.junction_energy_J.sum(axis=1)
    summary=dict(coating=coating,nodes=graph.num_nodes,edges=graph.num_edges,
                 junctions=len(pairs),numerical_junction_failure_count=int(np.count_nonzero(r.junction_failure_steps>=0)),
                 junction_fracture_status=r.junction_fracture_status,
                 time_step_s=time_step_s,duration_s=.009,final_gap_m=float(r.minimum_surface_gap_m[-1]),
                 peak_absolute_energy_residual_J=float(np.max(np.abs(total-total[0]))))
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".fiber-junction-",dir=output.parent) as stage:
        stage=Path(stage)
        np.savez_compressed(stage/"trajectory.npz",node_ids=r.node_ids,edge_ids=r.edge_ids,
                            edges=np.array([(e.node_i,e.node_j) for e in graph.edges.values()]),
                            saved_steps=r.saved_steps,fiber_positions_m=r.fiber_positions_m,
                            sphere_centers_m=r.sphere_centers_m,sphere_velocities_m_per_s=r.sphere_velocities_m_per_s,
                            minimum_surface_gap_m=r.minimum_surface_gap_m,energy_J=r.energy_J,
                            junction_pairs=r.junction_pairs,junction_energy_J=r.junction_energy_J,
                            junction_failure_steps=r.junction_failure_steps,
                            junction_fracture_status=r.junction_fracture_status)
        (stage/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        output.mkdir()
        for name in ("trajectory.npz","summary.json"):
            (stage/name).replace(output/name)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--time-step",type=float,choices=(1e-6,2e-6),default=2e-6)
    parser.add_argument("--coating",choices=("dry","spiral"),default="dry")
    args=parser.parse_args()
    print(json.dumps(run(args.output,time_step_s=args.time_step,coating=args.coating),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
