# SPDX-License-Identifier: MIT
"""Check which elastic modes a material contrast exposes at full-face terminals.

Run from a source checkout: python -m benchmarks.tet4_modal_material_readout
The solid and electrodes are synthetic. The maximum displacement normalizes a
mode shape; this is a static DC geometry sensitivity, not a driven response.
"""
import json
from dataclasses import replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from fibernet.sim.tet4_modal import solve_modal_tet4
from .tet4_modal_terminal_readout import _mirror_scaffold, _response


def _layouts(mesh, x_reflection):
    points, cells = mesh.points, mesh.tetrahedra
    centers = points[cells].mean(axis=1)
    mid = (points[:, 0].min() + points[:, 0].max()) / 2
    x_side = np.sign(centers[:, 0] - mid).astype(np.int8)
    transverse_side = np.sign(np.round(centers[:, 1] - centers[:, 2], 14)).astype(np.int8)
    rows = {tuple(p): i for i, p in enumerate(points)}
    swap = np.array([rows[tuple(p)] for p in points[:, [0, 2, 1]]])
    cell_rows = {tuple(sorted(tet)): i for i, tet in enumerate(cells)}

    def permute_cells(node_rows):
        return np.array([cell_rows[tuple(sorted(tet))] for tet in node_rows[cells]])

    reflected, swapped = map(permute_cells, (x_reflection, swap))
    compound = x_side * transverse_side
    if not (set(x_side) == {-1, 1} and set(compound) == {-1, 1}
            and np.array_equal(x_side[reflected], -x_side)
            and np.array_equal(x_side[swapped], x_side)
            and np.array_equal(compound[reflected], -compound)
            and np.array_equal(compound[swapped], -compound)):
        raise RuntimeError("Material layouts do not have the intended symmetries")
    return swap, {"axial": x_side, "axial_transverse": compound}


def _normalized_vectors(vectors, volume_weights):
    # Lumped volume weights are only for matching shapes; the eigensolver
    # still uses its consistent mass matrix.
    flat = (vectors * np.sqrt(volume_weights)[None, :, None]).reshape(len(vectors), -1)
    return flat / np.linalg.norm(flat, axis=1)[:, None]


def run_example():
    mesh, reflection = _mirror_scaffold()
    points, cells = mesh.points, mesh.tetrahedra
    swap, layouts = _layouts(mesh, reflection)
    x = points[:, 0]
    left, right = x == x.min(), x == x.max()
    fix = dict.fromkeys(map(int, mesh.node_ids[left | right]), ("x", "y", "z"))
    electrodes = {**dict.fromkeys(map(int, mesh.node_ids[left]), 0.0),
                  **dict.fromkeys(map(int, mesh.node_ids[right]), 1.0)}
    node_ids = tuple(map(int, mesh.node_ids))

    def modal(solid):
        result = solve_modal_tet4(solid, fixed_dofs_by_id=fix,
                                 density_kg_per_m3_by_material=dict.fromkeys(solid.materials, 1250.0))
        if result.node_ids != node_ids:
            raise RuntimeError("Mode rows differ from scaffold node rows")
        return result

    base = modal(mesh)
    vectors = np.asarray(base.modes)
    odd = {}
    for i, v in enumerate(vectors):
        if np.linalg.norm(v + v[reflection] * [-1, 1, 1]) < 1e-8 * np.linalg.norm(v):
            exchanged = v[swap][:, [0, 2, 1]]
            parity = 1 if np.vdot(v, exchanged) > 0 else -1
            if np.linalg.norm(exchanged - parity * v) > 1e-8 * np.linalg.norm(v):
                raise RuntimeError("An expected mode lost its transverse parity")
            odd[i] = parity
    if sorted(odd.values()) != [-1, 1]:
        raise RuntimeError("Expected two x-odd modes with opposite transverse parities")

    volumes = abs(np.linalg.det(points[cells[:, 1:]] - points[cells[:, :1]])) / 6
    weights = np.bincount(cells.ravel(), np.repeat(volumes / 4, 4), minlength=len(points))
    anchor = _normalized_vectors(vectors, weights)
    material_id = int(np.unique(mesh.material_ids).item())
    original = mesh.materials[material_id]
    amplitude_m = 2e-7
    contrast = 0.02

    def read(solid, vector):
        motion = amplitude_m * vector / np.linalg.norm(vector, axis=1).max()
        return _response(solid, motion, electrodes, right)

    baseline = {i: read(mesh, vectors[i]) for i in odd}
    if any(abs(q) > 1e-9 for q in baseline.values()):
        raise RuntimeError("Uniform material is not a zero-signal control")

    results = {}
    for layout, sides in layouts.items():
        tags = np.where(sides < 0, material_id, material_id + 1).astype(mesh.material_ids.dtype)
        cases = []
        for orientation in (-1, 1):
            materials = {material_id + j: {**original, "young_modulus_pa":
                         original["young_modulus_pa"] * (1 + orientation * contrast * (2*j - 1))}
                         for j in range(2)}
            solid = replace(mesh, material_ids=tags, materials=materials)
            eigen = modal(solid)
            similarity = anchor @ _normalized_vectors(np.asarray(eigen.modes), weights).T
            indices = dict(zip(*linear_sum_assignment(-abs(similarity))))
            values = {}
            for i in odd:
                j = indices[i]
                score = similarity[i, j]
                if score * score < 0.95:
                    raise RuntimeError("Cannot correlate the perturbed mode unambiguously")
                slope = read(solid, np.asarray(eigen.modes)[j] * np.sign(score))
                values[i] = (slope, float(eigen.frequencies_hz[j]), float(score * score))
            cases.append(values)
        report = []
        protected = -1 if layout == "axial" else 1
        for i, parity in odd.items():
            minus, plus = (case[i] for case in cases)
            if not (np.isclose(minus[1], plus[1], rtol=1e-8)
                    and abs(minus[0] + plus[0]) < 1e-9):
                raise RuntimeError("Mirrored materials disagree on the expected signed response")
            magnitude = max(abs(minus[0]), abs(plus[0]))
            if (parity == protected and magnitude > 1e-9
                    or parity != protected and magnitude < 1e-8):
                raise RuntimeError("Expected different residual symmetries to suppress different modes")
            report.append({"mode": i + 1, "transverse_parity": parity,
                           "phase_aligned_slope_ppm": [1e6 * minus[0], 1e6 * plus[0]],
                           "matched_mode_overlap_squared": min(minus[2], plus[2])})
        results[layout] = report
    return {"tetrahedra": len(cells), "young_modulus_contrast": contrast,
            "max_motion_m": amplitude_m, "uniform_full_face_slope_ppm":
                {i + 1: 1e6 * v for i, v in baseline.items()},
            "material_layouts": results}


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
