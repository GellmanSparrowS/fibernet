"""Test how a symmetric terminal pair can miss an elastic vibration mode.

Run from a FiberNet source checkout:
    python -m benchmarks.tet4_modal_terminal_readout

The calculation compares static DC on perturbed mode shapes. The chosen
maximum nodal displacement is a normalization, not a driven vibration
amplitude. Conductivity is constant: only geometry changes.
"""

import json
from collections import Counter
from dataclasses import replace
from itertools import combinations
from math import fsum, log

import numpy as np

from fibernet.examples.tet4_mechanoelectric_looped_network import _bundle, _lattice
from fibernet.sim.tet4_dc import solve_dc_tet4
from fibernet.sim.tet4_modal import solve_modal_tet4
from fibernet.sim.tet4_resistance_attribution import tet4_geometric_resistance_sensitivity


def _mirror_scaffold():
    points, original = _lattice()
    x = points[:, 0]
    mid = (x.min() + x.max()) * 0.5
    half = original[np.all(x[original] <= mid, axis=1)]
    reflected = points.copy()
    reflected[:, 0] = 2 * mid - x
    rows = {tuple(values): i for i, values in enumerate(points)}
    mirror = np.array([rows[tuple(values)] for values in reflected])
    cells = np.concatenate((half, mirror[half][:, [0, 2, 1, 3]]))
    # This scaffold's three rails cross the center plane without ending there.
    mid_faces = Counter(
        tuple(sorted(face))
        for tet in cells
        for face in combinations(map(int, tet), 3)
        if all(x[row] == mid for row in face)
    )
    if (len(cells) != len(original) or not mid_faces or set(mid_faces.values()) != {2}
            or not np.array_equal(mirror[mirror], np.arange(len(points)))):
        raise RuntimeError("Expected a reflection-symmetric conforming scaffold")
    return _bundle(points, cells, "uniform"), mirror


def _response(mesh, motion_m, electrodes, high):
    settings = {
        "conductivity_S_per_m_by_material": dict.fromkeys(mesh.materials, 1.0),
        "electrode_voltage_V_by_id": electrodes,
        "solver": "cg",
    }
    tangent = tet4_geometric_resistance_sensitivity(
        mesh, motion_m, node_ids=mesh.node_ids, **settings,
    )
    c = mesh.tetrahedra
    p = mesh.points
    base_det = np.linalg.det(p[c[:, 1:]] - p[c[:, :1]])
    resistance = []
    for direction in (-1.0, 1.0):
        # This scaffold stores millimetres; the mode displacement is in metres.
        moved = p + (1000.0 * direction) * motion_m
        det = np.linalg.det(moved[c[:, 1:]] - moved[c[:, :1]])
        if not np.all(np.isfinite(det) & (det * base_det > 0)):
            raise RuntimeError("The displacement inverted a cell")
        dc = solve_dc_tet4(replace(mesh, points=moved), **settings)
        if not np.array_equal(dc.node_ids, mesh.node_ids):
            raise RuntimeError("Electrical current rows do not match the scaffold")
        current = fsum(dc.electrode_current_into_solid_A[high])
        low = fsum(dc.electrode_current_into_solid_A[dc.electrode_mask & ~high])
        if not (current > 0 and np.isclose(current, -low, rtol=3e-8, atol=0)
                and np.isclose(dc.total_joule_power_W, current, rtol=3e-8, atol=0)):
            raise RuntimeError("Electrode current and power disagree at a 1 V potential span")
        resistance.append(1.0 / current)
    finite = 0.5 * log(resistance[1] / resistance[0])
    if abs(finite - tangent.log_derivative) > 1e-9:
        raise RuntimeError("Independent DC solves disagree with the linear response")
    return tangent.log_derivative


def run_example():
    mesh, mirror = _mirror_scaffold()
    x, y, _ = mesh.points.T
    left, right = x == x.min(), x == x.max()
    held = left | right
    fix = dict.fromkeys(map(int, mesh.node_ids[held]), ("x", "y", "z"))
    modes = solve_modal_tet4(
        mesh, fixed_dofs_by_id=fix,
        density_kg_per_m3_by_material=dict.fromkeys(mesh.materials, 1250.0),
    )
    if modes.node_ids != tuple(map(int, mesh.node_ids)):
        raise RuntimeError("Mode rows do not match the scaffold")
    upper = y > (y.min() + y.max()) * 0.5
    channels = {"full_faces": (left, right), "right_patch": (left, right & upper),
                "left_patch": (left & upper, right)}
    result = []
    max_motion_m = 2e-7
    for i, vector in enumerate(modes.modes):
        reflected = vector[mirror] * np.array([-1.0, 1.0, 1.0])
        odd_residual = np.linalg.norm(vector + reflected) / np.linalg.norm(vector)
        if odd_residual >= 1e-8:
            continue
        motion = max_motion_m * vector / np.linalg.norm(vector, axis=1).max()
        values = {}
        for role, (a, z) in channels.items():
            electrodes = {**dict.fromkeys(map(int, mesh.node_ids[a]), 0.0),
                          **dict.fromkeys(map(int, mesh.node_ids[z]), 1.0)}
            values[role] = _response(mesh, motion, electrodes, z)
        left_slope, right_slope = values["left_patch"], values["right_patch"]
        if (abs(values["full_faces"]) > 1e-9 or abs(left_slope + right_slope) > 1e-9
                or abs(right_slope) < 1e-6):
            raise RuntimeError("The fixture no longer demonstrates electrode symmetry cancellation")
        result.append({
            "mode": i + 1,
            "frequency_hz": float(modes.frequencies_hz[i]),
            # Eigenvector signs are arbitrary. Compare magnitude or the
            # opposite signs of the two patch readings for the same mode.
            "log_resistance_slope_ppm": {k: 1e6 * v for k, v in values.items()},
        })
    if len(result) != 2:
        raise RuntimeError("Expected two reflection-odd modes in the first six")
    return {"tetrahedra": len(mesh.tetrahedra), "max_motion_m": max_motion_m, "modes": result}


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
