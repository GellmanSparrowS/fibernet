"""Compare terminal layouts on a synthetic three-dimensional solid scaffold.

Run from a source checkout with fibernet[solid-iterative] installed:
    python -m benchmarks.tet4_mechanoelectric_readout
    python -m benchmarks.tet4_mechanoelectric_readout --refined

Each mesh has its own precomputed second load for the same three terminal
readings. The script independently re-solves the two tractions and all DC
problems. The extra rail channel distinguishes these loads; it does not
prove uniqueness for arbitrary loads. The modulus layout is fixed and the
conductivity is constant. Only deformation affects the electrical solve.
"""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import combinations
import json
from math import fsum, log

import numpy as np

from fibernet.examples.tet4_mechanoelectric_looped_network import _bundle, _lattice
from fibernet.sim.tet4 import solve_static_tet4_load_cases
from fibernet.sim.tet4_dc import solve_dc_tet4
from fibernet.sim.tet4_loads import nodal_forces_from_traction


_REFERENCE_FORCE_N = (-0.05, -0.02, -0.04)
_ALTERNATIVE_FORCE_N = {
    2: (-0.04778361431760258, -0.0365799680707747, -0.05729541223463508),
    3: (-0.04802476072480176, -0.04172109619451505, -0.06300757795480356),
}
_CAP_AREA_M2 = 0.75e-6  # three square, 0.5 mm x 0.5 mm ends


def _end_faces(mesh, mask):
    count = Counter(
        tuple(sorted(face))
        for cell in mesh.tetrahedra[np.any(mask[mesh.tetrahedra], axis=1)]
        for face in combinations(map(int, cell), 3)
        if all(mask[row] for row in face)
    )
    if not count or set(count.values()) != {1}:
        raise RuntimeError("Expected distinct exterior cap triangles")
    return [tuple(int(mesh.node_ids[row]) for row in face) for face in sorted(count)]


def _readout_channels(mesh, displacements, dc_masks):
    conductivity = dict.fromkeys(mesh.materials, 1.0)
    initial_points = mesh.points
    cells = mesh.tetrahedra
    initial_edges = initial_points[cells[:, 1:]] - initial_points[cells[:, :1]]
    initial_det = np.linalg.det(initial_edges)
    states = [mesh]
    for u in displacements:
        points = initial_points + 1000.0 * u
        determinant = np.linalg.det(points[cells[:, 1:]] - points[cells[:, :1]])
        if not np.all(np.isfinite(determinant) & (determinant * initial_det > 0.0)):
            raise RuntimeError("Load inverted or collapsed a tetrahedron")
        states.append(replace(mesh, points=points))
    channels = {}
    for name, low, high in dc_masks:
        electrodes = {
            **dict.fromkeys(map(int, mesh.node_ids[low]), 0.0),
            **dict.fromkeys(map(int, mesh.node_ids[high]), 1.0),
        }
        readout = []
        for state in states:
            dc = solve_dc_tet4(
                state, conductivity_S_per_m_by_material=conductivity,
                electrode_voltage_V_by_id=electrodes, solver="cg",
            )
            if not np.array_equal(dc.node_ids, mesh.node_ids):
                raise RuntimeError("DC current rows do not match the scaffold")
            current = fsum(dc.electrode_current_into_solid_A[high])
            return_current = fsum(dc.electrode_current_into_solid_A[low])
            # The voltage span is 1 V, so P in watts equals I in amperes.
            if not (current > 0.0
                    and np.isclose(current, -return_current, rtol=3e-8, atol=0.0)
                    and np.isclose(current, dc.total_joule_power_W, rtol=3e-8, atol=0.0)):
                raise RuntimeError("Terminal currents or Joule power did not balance")
            readout.append(1.0 / current)
        before, a, b = readout
        channels[name] = {
            "reference_resistance_ohm": before,
            "loaded_resistance_ohm": [a, b],
            "abs_log_resistance_gap_ppm": 1e6 * abs(log(a / b)),
        }
    return channels


def run_example(*, refined=False):
    refinement = 3 if refined else 2
    mesh = _bundle(*_lattice(refinement=refinement), "stiff_half")
    x, y, z = mesh.points.T
    endcaps = [(coord == coord.min(), coord == coord.max()) for coord in (x, y, z)]
    left, right = endcaps[0]
    fixed = dict.fromkeys(map(int, mesh.node_ids[left]), ("x", "y", "z"))
    faces = _end_faces(mesh, right)
    loads = [_REFERENCE_FORCE_N, _ALTERNATIVE_FORCE_N[refinement]]
    cases = [
        nodal_forces_from_traction(mesh, faces, traction_Pa=np.asarray(force) / _CAP_AREA_M2)
        for force in loads
    ]
    results = solve_static_tet4_load_cases(
        mesh, force_cases=cases, fixed_dofs_by_id=fixed, solver="amg-cg",
    )
    for load, result in zip(loads, results):
        if not np.array_equal(result.node_ids, mesh.node_ids):
            raise RuntimeError("Mechanical displacement rows do not match the scaffold")
        np.testing.assert_allclose(result.reaction_N.sum(axis=0), -np.asarray(load),
                                   rtol=0.0, atol=1e-8)
    upper_rail = y > 0.5 * (y.min() + y.max())
    masks = [(axis, *pair) for axis, pair in zip("xyz", endcaps)]
    masks.append(("upper_rail", left & upper_rail, right & upper_rail))
    channels = _readout_channels(mesh, [result.displacement_m for result in results], masks)
    if max(channels[axis]["abs_log_resistance_gap_ppm"] for axis in "xyz") > 0.001:
        raise RuntimeError("Full-face channels no longer reproduce this counterexample")
    if channels["upper_rail"]["abs_log_resistance_gap_ppm"] < 10.0:
        raise RuntimeError("The localized channel no longer resolves these two loads")
    return {
        "tetrahedra": len(mesh.tetrahedra),
        "loads_N": loads,
        "force_gap_N": float(np.linalg.norm(np.subtract(*loads))),
        "channels": channels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", action="store_true", help="Use the 28,512-cell mesh")
    args = parser.parse_args()
    print(json.dumps(run_example(refined=args.refined), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
