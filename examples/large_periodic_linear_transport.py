"""Analytic conductivity benchmark on a large heterogeneous periodic graph."""

import argparse
import json
import time

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.linear_transport import solve_periodic_linear_transport


def run(side=20):
    """Solve an analytic periodic graph with heterogeneous edge conductance."""
    if type(side) is not int or not 3 <= side <= 64:
        raise ValueError("side must be an integer from 3 through 64")
    n = side
    node_count = n**3
    rng = np.random.default_rng(17)
    coordinates = np.indices((n, n, n)).reshape(3, -1).T
    basis = np.array([[1., .12, .07], [0., 1., .15], [0., 0., 1.]])
    points = coordinates @ basis.T + rng.uniform(-.08, .08, coordinates.shape)
    directions = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    coefficients = np.array([.21, .47, .93, .31])
    node_base, edge_base = 2**54, 2**55
    endpoints, image_shifts = [], []
    for direction in directions:
        shifted = coordinates + direction
        neighbors = np.ravel_multi_index((shifted % n).T, (n,)*3)
        endpoints.append(np.column_stack((np.arange(node_count), neighbors)))
        image_shifts.append(shifted // n)
    endpoints = np.concatenate(endpoints)
    image_shifts = np.concatenate(image_shifts)
    edge_count = len(endpoints)
    # Conductance is constant along each directed fiber family, but varies
    # across it. The affine voltage solves KCL exactly for every node.
    i, j, k = coordinates.T
    phases = np.array([j + 2*k, i + 2*k, i + 2*j, i-j + 2*(j-k)])
    weights = coefficients[:, None]*(1 + .45*np.cos(2*np.pi*phases/n))
    start = time.perf_counter()
    graph = StructureGraph.from_dict(dict(
        dimension=3,
        nodes=(dict(id=node_base+i, position=p) for i,p in enumerate(points)),
        edges=(dict(id=edge_base+e, node_i=node_base+int(a),
                    node_j=node_base+int(b))
               for e,(a,b) in enumerate(endpoints)),
    ))
    shifts = {edge_base+e: tuple(map(int, image)) for e,image in
              enumerate(image_shifts) if np.any(image)}
    conductance = {edge_base+e: float(value) for e,value in enumerate(weights.flat)}
    build_seconds = time.perf_counter()-start
    cell = n*basis
    start = time.perf_counter()
    result = solve_periodic_linear_transport(
        graph, cell, shifts, conductance, length_unit="m")
    solve_seconds = time.perf_counter()-start
    expected = (directions.T*weights.sum(1)/n**2) @ directions
    expected_tensor = cell @ expected @ cell.T/np.linalg.det(cell)
    expected_current = weights[:, :, None]*directions[:, None, :]/n
    current_error = max(float(np.max(abs(
        result.edge_current_A_per_lattice_V[d*node_count:(d+1)*node_count]
        - expected_current[d]))) for d in range(len(directions)))
    return dict(
        n=n, nodes=node_count, fibers=edge_count,
        build_s=build_seconds, solve_s=solve_seconds,
        winding_rank=result.winding_rank,
        tensor_error=float(np.linalg.norm(result.lattice_conductance_S-expected)
                           /np.linalg.norm(expected)),
        conductivity_error=float(np.linalg.norm(result.conductivity_S_per_m
                                  -expected_tensor)/np.linalg.norm(expected_tensor)),
        current_abs_error=current_error,
        current_rel_max=current_error/float(np.max(abs(expected_current))),
        stable_ids=(result.edge_ids[0]==edge_base and
                    result.edge_ids[-1]==edge_base+edge_count-1),
        tensor=result.conductivity_S_per_m.tolist(),
        analytic=expected_tensor.tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(run(args.side), indent=2))
