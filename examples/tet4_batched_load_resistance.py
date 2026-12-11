"""Compare DC resistance after eight force cases on one synthetic Tet4 solid."""

import argparse
from dataclasses import replace
import json

import numpy as np

from fibernet.examples.tet4_mechanoelectric_looped_network import _bundle, _lattice
from fibernet.sim.tet4 import solve_static_tet4_load_cases
from fibernet.sim.tet4_dc import solve_dc_tet4


def run(refinement):
    points, cells = _lattice(refinement=refinement)
    solid = _bundle(points, cells, "stiff_half")
    if solid.length_unit != "mm":
        raise ValueError("Expected coordinates in millimetres")
    x = points[:, 0]
    held, loaded = x == x.min(), x == x.max()
    ids = solid.node_ids
    fixed = dict.fromkeys(map(int, ids[held]), ("x", "y", "z"))
    loaded_ids = tuple(map(int, ids[loaded]))
    total_force_N = 1e-3 * np.array(
        [
            (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
            (0.6, -0.3, 0.1), (-0.4, 0.2, 0.7), (-1, 0, 0), (-0.2, 0.5, -0.4),
        ]
    )
    force_cases = [
        dict.fromkeys(loaded_ids, tuple(total / len(loaded_ids)))
        for total in total_force_N
    ]
    motion = solve_static_tet4_load_cases(
        solid, force_cases=force_cases, fixed_dofs_by_id=fixed, solver="amg-cg"
    )
    electrical = {
        "conductivity_S_per_m_by_material": {7: 1000.0, 19: 850.0},
        "electrode_voltage_V_by_id": {
            **dict.fromkeys(fixed, 0.0), **dict.fromkeys(loaded_ids, 1e-3)
        },
    }
    original = points[cells]
    det0 = np.linalg.det(original[:, 1:] - original[:, :1])
    resistance = []
    for force, state in zip(total_force_N, motion):
        np.testing.assert_array_equal(state.node_ids, ids)
        np.testing.assert_allclose(state.reaction_N.sum(axis=0), -force, atol=5e-9)
        updated = points + 1e3 * state.displacement_m
        vertices = updated[cells]
        if np.any(det0 * np.linalg.det(vertices[:, 1:] - vertices[:, :1]) <= 0):
            raise ValueError("An element inverted")
        dc = solve_dc_tet4(replace(solid, points=updated), solver="cg", **electrical)
        np.testing.assert_array_equal(dc.node_ids, ids)
        current = dc.electrode_current_into_solid_A
        high_A = float(current[loaded].sum())
        if not high_A > 0:
            raise ValueError("Expected current into the high-voltage terminal")
        np.testing.assert_allclose(current[held].sum(), -high_A, rtol=3e-8, atol=0)
        np.testing.assert_allclose(
            dc.total_joule_power_W, 1e-3 * high_A, rtol=3e-8, atol=0
        )
        resistance.append(1e-3 / high_A)
    return dict(
        tetrahedra=len(cells),
        total_force_N=total_force_N.tolist(),
        resistance_ohm=resistance,
        relative_change_ppm=[1e6 * (r / resistance[0] - 1) for r in resistance],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", choices=(2, 3), type=int, default=2)
    print(json.dumps(run(parser.parse_args().refinement), allow_nan=False))
