# SPDX-License-Identifier: MIT
"""Run a one-way electrostatic-to-beam snapshot with an installed FiberNet."""

import json

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.electrostatics import (
    GroundedPlanarCollector,
    PrescribedChargeSheet,
    evaluate_electrostatic_loads,
)
from fibernet.sim.fem import BeamFrameFEM
from fibernet.sim.nodal_controls import prepare_nodal_controls


def _fixture(reverse=False):
    points = np.array([
        [-10., -5., 12.], [10., -5., 12.], [29., -5., 12.],
        [0., -14., 20.], [0., 5., 20.], [0., 22., 20.],
        [-12., 12., 11.], [10., 12., 15.], [24., 12., 17.],
    ]) * 1e-6
    connections = [(0,1),(1,2),(3,4),(4,5),(6,7),(7,8),(1,4),(4,7),(2,8)]
    base = 2**53 + 31
    ids = [base + 3*i for i in range(len(points))]
    nodes = [{"id":nid,"position":point.tolist()} for nid,point in zip(ids,points)]
    edges = [{"id":base+120+5*i, "node_i":ids[v],"node_j":ids[w],"radius":1.4e-6}
             for i,(v,w) in enumerate(connections)]
    graph = StructureGraph.from_dict({"dimension":3,"tolerance":1e-12,
        "nodes":nodes[::-1] if reverse else nodes,"edges":edges[::-1] if reverse else edges})
    charged = {edges[i]["id"]:q for i,q in zip((1,3,5),(7e-15,-5e-15,4e-15))}
    parents = {eid:base+300+2*i for i,eid in enumerate(charged)}
    return graph, ids, charged, parents


def _solve(graph, loads, clamp_ids, young=680e6):
    controls = prepare_nodal_controls(graph, fixed_node_ids=clamp_ids,
                                     forces_by_id=dict(zip(loads.node_ids,loads.forces_N)))
    raw = BeamFrameFEM.graph_to_fem_input(graph, dim=3)
    inputs = controls.fem_kwargs(graph)
    frame = BeamFrameFEM(young,.32).solve_3d(raw["edge_index"],raw["node_pos"],raw["radii"],
                                           damping=0., **inputs)
    force = inputs["forces"]
    reaction = frame["reactions"]
    position = raw["node_pos"]
    force_error = np.linalg.norm((force + reaction[:,:3]).sum(axis=0))
    moment_error = np.linalg.norm((np.cross(position,force+reaction[:,:3])+reaction[:,3:]).sum(axis=0))
    displacement = dict(zip(controls.node_ids,frame["u"][:,:3]))
    return displacement, force_error, moment_error


def run_example():
    """Compare prescribed charge and grounded boundaries on one unchanged mesh."""
    g, ids, q, owner = _fixture()
    out = {}
    for name,boundary in [
        ("neutral", None),
        ("charged_sheet", PrescribedChargeSheet(70e-6,60e-6,3e-6)),
        ("grounded_metal", GroundedPlanarCollector()),
        ("grounded_under_dielectric", GroundedPlanarCollector(5e-6,4.)),
    ]:
        charges={k:0. for k in q} if name=="neutral" else q
        loads=evaluate_electrostatic_loads(g,charges,owner,length_unit="m",collector=boundary)
        u,R,M=_solve(g,loads,(ids[0],ids[3],ids[6]))
        out[name]={
            "tip_displacement_nm":[(u[i]*1e9).tolist() for i in (ids[2],ids[5],ids[8])],
            "force_balance_error_N":float(R),
            "moment_balance_error_N_m":float(M),
        }
    return out


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2))
