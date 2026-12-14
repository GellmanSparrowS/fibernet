"""Solid mechanics followed by DC conduction in a four-junction network.

From a source checkout with the solid-iterative extra installed, run:
    python -m examples.tet4_four_junction_mechanoelectric

Four fibers are already fused. The synthetic voxel-derived solid uses
small-strain elasticity and fixed conductivity. It is a geometry-only
response, not a contact, fracture, or intrinsic piezoresistivity model.
"""
import json
from dataclasses import replace
from itertools import permutations

import numpy as np
from scipy.ndimage import label

from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4 import solve_static_tet4
from fibernet.sim.tet4_dc import solve_dc_tet4


_STEP_UM = 0.7
_END_UM = 14.0
_STROKE_M = 0.28e-6
_MATERIAL_ID = 18


def _network():
    h = _STEP_UM
    n = int(np.ceil(16 / h))
    nz = int(np.ceil(8 / h))
    x = h * (np.arange(-n, n + 1) + 0.5)
    z = h * np.arange(-nz, nz + 1)
    X, Y, Z = np.meshgrid(x, x, z, indexing="ij", sparse=True)

    # Cell centers select the union; all neighboring cubes share vertices.
    radius, layer = 3.4, 2.45
    lower = (np.abs(X) <= _END_UM) & (
        (np.abs(Y) - 5.0) ** 2 + (Z + layer) ** 2 < radius ** 2
    )
    upper = (np.abs(Y) <= _END_UM) & (
        (np.abs(X) - 5.0) ** 2 + (Z - layer) ** 2 < radius ** 2
    )
    solid = lower | upper
    weld_count = int(label(lower & upper)[1])
    if label(solid)[1] != 1 or weld_count != 4:
        raise ValueError("Expected one connected solid and four distinct welded regions.")

    occupied = np.column_stack(np.nonzero(solid))
    shape = tuple(d + 1 for d in solid.shape)
    encoded = []
    for order in permutations(range(3)):
        step = np.cumsum(np.eye(3, dtype=int)[list(order)], axis=0)
        offsets = np.vstack([np.zeros(3, dtype=int), step])
        corners = occupied[:, None] + offsets
        encoded.append(np.ravel_multi_index(tuple(corners.transpose(2, 0, 1)), shape))
    vertices, inverse = np.unique(np.vstack(encoded), return_inverse=True)
    cells = inverse.reshape(-1, 4)
    points = (np.array(np.unravel_index(vertices, shape)).T - 0.5) * h
    points += [x[0], x[0], z[0]]
    determinants = np.linalg.det(np.diff(points[cells], axis=1))
    negative = determinants < 0
    cells[negative, 2:4] = cells[negative, 2:4][:, ::-1]
    x, y, z = points.T
    lower_pads = np.isclose(np.abs(x), _END_UM, rtol=0, atol=1e-10) & (z < 0)
    upper_pads = np.isclose(np.abs(y), _END_UM, rtol=0, atol=1e-10) & (z > 0)
    return points, cells, lower_pads, upper_pads, weld_count


def run_example():
    points, cells, lower, upper, weld_count = _network()
    node_ids = np.arange(len(points), dtype=np.uint64) + 2**54
    cell_ids = np.arange(len(cells), dtype=np.uint64) + 2**54 + 500000
    bundle = Tet4Bundle(
        points, cells, node_ids, cell_ids, np.full(len(cells), _MATERIAL_ID),
        {_MATERIAL_ID: {"young_modulus_pa": 1e6, "poisson_ratio": 0.35}}, "um",
    )
    left = lower & (points[:, 0] < 0)
    right = lower & ~left
    electrical = {
        "conductivity_S_per_m_by_material": {_MATERIAL_ID: 1.0},
        "electrode_voltage_V_by_id": {
            int(node): float(source) for node, source in zip(node_ids[lower | upper], lower[lower | upper])
        },
        "solver": "cg",
    }
    unloaded = solve_dc_tet4(bundle, **electrical)
    motion = solve_static_tet4(
        bundle,
        forces_by_id={},
        fixed_dofs_by_id={int(node): ("x", "y", "z") for node in node_ids[left]},
        prescribed_displacements_m_by_id={int(node): {"x": _STROKE_M} for node in node_ids[right]},
        solver="amg-cg",
    )
    np.testing.assert_array_equal(motion.node_ids, node_ids)
    grip_force = motion.reaction_N[right, 0].sum()
    np.testing.assert_allclose(motion.strain_energy_J, 0.5 * _STROKE_M * grip_force, rtol=3e-8)
    moved = points + motion.displacement_m * 1e6
    volume_ratio = np.linalg.det(np.diff(moved[cells], axis=1))
    volume_ratio /= np.linalg.det(np.diff(points[cells], axis=1))
    if np.min(volume_ratio) <= 0:
        raise ValueError("The deformed solid contains an inverted tetrahedron.")
    loaded = solve_dc_tet4(replace(bundle, points=moved), **electrical)
    conductances = []
    for result in (unloaded, loaded):
        currents = result.electrode_current_into_solid_A
        current = currents[lower].sum()
        np.testing.assert_allclose(currents.sum(), 0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(result.total_joule_power_W, current, rtol=2e-8, atol=1e-12)
        conductances.append(float(current))  # 1 V is applied across the layers.
    return {
        "weld_count": weld_count,
        "nodes": len(points),
        "tetrahedra": len(cells),
        "axial_strain": _STROKE_M / (2 * _END_UM * 1e-6),
        "conductance_before_S": conductances[0],
        "conductance_after_S": conductances[1],
        "relative_conductance_change": conductances[1] / conductances[0] - 1,
    }


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
