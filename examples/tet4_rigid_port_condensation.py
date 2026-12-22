"""Reduce elastic Tet4 response to two rigid ports using public static solves.

Run from the checkout root:
    python -m examples.tet4_rigid_port_condensation

Each end has q=(t, ell*theta) in metres. Small theta is a global right-hand
rotation in radians about the cap centre. The conjugate outputs are (F, M/ell)
so q dot output is work in joules. Only rigid cap kinematics are represented.
"""
import json
from itertools import permutations, product

import numpy as np

from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4 import solve_static_tet4, solve_static_tet4_load_cases


def make_example():
    """Make a synthetic 1.5 × 1 × 1 mm solid with exact stable IDs."""
    points_mm = np.array(list(product(range(4), range(3), range(3))), dtype=float) / 2
    index = np.arange(len(points_mm)).reshape(4, 3, 3)
    cells = []
    for start in product(range(3), range(2), range(2)):
        for directions in permutations(range(3)):
            corner = np.array(start)
            tet = [index[tuple(corner)]]
            for axis in directions:
                corner[axis] += 1
                tet.append(index[tuple(corner)])
            cells.append(tet)
    cells = np.asarray(cells)
    node_ids = np.arange(len(points_mm), dtype=np.uint64) + np.uint64(2**55 + 29)
    cell_ids = np.arange(len(cells), dtype=np.uint64) + np.uint64(2**55 + 950)
    bundle = Tet4Bundle(
        points_mm, cells, node_ids, cell_ids, np.ones(len(cells), dtype=np.uint64),
        {1: {"young_modulus_pa": 2.1e9, "poisson_ratio": .28}}, "mm",
    )
    rows = [np.flatnonzero(points_mm[:, 0] == x) for x in (0., 1.5)]
    origins_m = np.array([[0., .5, .5], [1.5, .5, .5]]) * 1e-3
    return bundle, rows, origins_m


def _prescribed(bundle, rows, offsets, ell_m, q_m):
    if bundle.length_unit != "mm":
        raise ValueError("This example expects its synthetic geometry in mm")
    prescribed = {}
    for cap, dx, q in zip(rows, offsets, q_m):
        u_m = q[:3] + np.cross(q[3:] / ell_m, dx)
        for key, u in zip(bundle.node_ids[cap], u_m):
            if int(key) in prescribed:
                raise ValueError("Port caps overlap")
            prescribed[int(key)] = dict(zip("xyz", map(float, u)))
    return prescribed


def _wrench(bundle, rows, offsets, ell_m, result):
    lookup = {int(key): j for j, key in enumerate(result.node_ids)}
    wrenches = []
    for cap, dx in zip(rows, offsets):
        force = result.reaction_N[[lookup[int(key)] for key in bundle.node_ids[cap]]]
        moment = np.cross(dx, force).sum(axis=0)
        wrenches.append(np.r_[force.sum(axis=0), moment / ell_m])
    return np.ravel(wrenches)


def _offsets(bundle, rows, origins_m):
    return [bundle.points[cap] * 1e-3 - origin for cap, origin in zip(rows, origins_m)]


def port_probe(bundle, rows, origins_m, ell_m, q_m):
    """Evaluate an independent rigid-section motion with a public static solve."""
    offsets = _offsets(bundle, rows, origins_m)
    result = solve_static_tet4(
        bundle, forces_by_id={}, fixed_dofs_by_id={},
        prescribed_displacements_m_by_id=_prescribed(bundle, rows, offsets, ell_m, q_m),
    )
    return _wrench(bundle, rows, offsets, ell_m, result), result.strain_energy_J


def condense(bundle, rows, origins_m, ell_m):
    """Probe the 12 rigid-port columns with one shared Tet4 setup."""
    amplitude_m = 1e-7
    offsets = _offsets(bundle, rows, origins_m)
    # Keep all cap axes in every map, even when their prescribed value is zero.
    motions = [
        _prescribed(bundle, rows, offsets, ell_m, direction.reshape(2, 6) * amplitude_m)
        for direction in np.eye(12)
    ]
    results = solve_static_tet4_load_cases(
        bundle, force_cases=[{} for _ in motions], fixed_dofs_by_id={},
        prescribed_displacement_cases_m_by_id=motions,
    )
    return np.column_stack([
        _wrench(bundle, rows, offsets, ell_m, result) / amplitude_m for result in results
    ])


def main():
    bundle, rows, origins_m = make_example()
    ell_m = 1e-3
    stiffness = condense(bundle, rows, origins_m, ell_m)
    # Not a basis probe: move and rotate both caps simultaneously.
    q_m = 1e-7 * np.array([[.3, -.5, .2, .4, .1, -.7], [-.2, .6, .9, -.3, .8, .5]])
    reaction, energy_J = port_probe(bundle, rows, origins_m, ell_m, q_m)
    predicted = stiffness @ q_m.ravel()
    symmetry_error = float(np.linalg.norm(stiffness - stiffness.T) / np.linalg.norm(stiffness))
    reaction_error = float(np.linalg.norm(reaction - predicted) / np.linalg.norm(reaction))
    energy_error = abs(float(q_m.ravel() @ predicted / (2 * energy_J)) - 1.)
    if not max(symmetry_error, reaction_error, energy_error) < 1e-8:
        raise RuntimeError("Rigid-port probe failed reciprocity or held-out work check")
    print(json.dumps({
        "nodes": len(bundle.points), "tetrahedra": len(bundle.tetrahedra),
        "port_dofs": len(stiffness), "rotation_scale_m": ell_m,
        "energy_J": energy_J, "symmetry_relative": symmetry_error,
        "held_out_wrench_relative": reaction_error, "held_out_energy_relative": energy_error,
    }, allow_nan=False))


if __name__ == "__main__":
    main()
