"""Small-strain homogenization of a large heterogeneous skew welded cell."""

import argparse
import json
import time

import numpy as np

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import homogenize_periodic_frame


def run(side=9, diagonal_fraction=.35):
    """Return the effective tensor and checked numerical diagnostics."""
    if type(side) is not int or not 3 <= side <= 49:
        raise ValueError("side must be an integer from 3 through 49")
    if (isinstance(diagonal_fraction, (bool, np.bool_)) or
            not isinstance(diagonal_fraction, (int,float)) or not 0<=diagonal_fraction<=1):
        raise ValueError("diagonal_fraction must be between zero and one")
    n = side
    rng = np.random.default_rng(319)
    xyz = np.indices((n, n, n)).reshape(3, -1).T
    count = len(xyz)
    cell_basis = np.array([[1., .12, .06], [0., 1., .09], [0., 0., 1.]])
    points = (xyz+rng.uniform(-.15, .15, xyz.shape)) @ cell_basis.T
    cell = cell_basis*n
    directions = np.array([(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,-1,0),
                           (1,0,1),(1,0,-1),(0,1,1),(0,1,-1)])
    idx = np.arange(count).reshape(n,n,n)
    endpoints, images = [], []
    for k, direction in enumerate(directions):
        selected = np.arange(count) if k<3 else np.flatnonzero(
            rng.random(count)<diagonal_fraction)
        target = xyz[selected]+direction
        neighbor = idx[tuple((target%n).T)]
        endpoints.append(np.column_stack((selected,neighbor)))
        images.append(target//n)
    endpoints, images = np.concatenate(endpoints), np.concatenate(images)
    if len(endpoints)>1_000_000:
        raise ValueError("selected side and diagonal_fraction exceed the fiber budget")
    lengths = np.linalg.norm(points[endpoints[:,1]]-points[endpoints[:,0]]
                             +images@cell.T, axis=1)
    radii = lengths*.04*np.exp(rng.uniform(-.2,.2,len(lengths)))
    radii *= np.sqrt(.03*np.linalg.det(cell)/(np.pi*(radii*radii)@lengths))
    node_base, edge_base = 2**54, 2**55
    graph = StructureGraph.from_numpy(
        points,endpoints,radii,dimension=3,
        node_ids=np.arange(count,dtype=np.uint64)+np.uint64(node_base),
        edge_ids=np.arange(len(endpoints),dtype=np.uint64)+np.uint64(edge_base),
    )
    modulus = 1e6*np.exp(rng.uniform(-.35,.35,len(lengths)))
    poisson = rng.uniform(.25,.35,len(lengths))
    materials = {edge_base+i: Material(youngs_modulus=float(e),
                  poissons_ratio=float(nu)) for i,(e,nu) in
                  enumerate(zip(modulus,poisson))}
    shifts = {edge_base+i: tuple(map(int,image)) for i,image in
              enumerate(images) if np.any(image)}
    start = time.perf_counter()
    result = homogenize_periodic_frame(
        graph, cell, shifts, length_unit="m", material_override=materials,
        beam_model="timoshenko", solver="amg-cg")
    return dict(
        nodes=len(graph.nodes), fibers=len(graph.edges), solve_s=time.perf_counter()-start,
        stiffness_Pa=result.stiffness.tolist(), voigt_order=result.voigt_order,
        iterations=result.iterations, force_relative=result.equilibrium_force_relative,
        moment_relative=result.equilibrium_moment_relative,
        energy_relative=result.energy_stress_relative,
        dual_energy_gap_relative=result.dual_energy_gap_relative,
        dual_energy_identity_relative=result.dual_energy_identity_relative,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side",type=int,default=9)
    parser.add_argument("--diagonal-fraction",type=float,default=.35)
    args=parser.parse_args()
    print(json.dumps(run(args.side,args.diagonal_fraction), indent=2))
