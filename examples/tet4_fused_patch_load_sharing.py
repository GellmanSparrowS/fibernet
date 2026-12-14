"""Resolve load sharing across three equal fused patches in a solid coupon.

Run: python -m examples.tet4_fused_patch_load_sharing
The case is synthetic: small-strain elasticity and already-fused patches.
It isolates fixture eccentricity, not adhesion, weld formation, or fracture.
"""

import argparse
import json
from itertools import permutations, product

import numpy as np

from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4 import solve_static_tet4_load_cases


_CELL_UM = 0.8
_PATCH_CENTERS = (-6, 0, 6)
_CUT_Z_UM = _CELL_UM
_LOAD_N = 100e-9


def _make_coupon(subdivisions=1):
    """Share nodes between each patch and both bars; retain material tags."""
    voxels = dict.fromkeys(product(range(-14, 10), range(-2, 2), range(-4, 0)), 11)
    voxels.update(dict.fromkeys(product(range(-10, 14), range(-2, 2), range(2, 6)), 12))
    for patch, center in enumerate(_PATCH_CENTERS, start=21):
        voxels.update(dict.fromkeys(product(range(center - 1, center + 1),
                                            range(-1, 1), range(2)), patch))
    node_rows = {}
    cells, tags, faces = [], [], []
    axes = np.eye(3, dtype=int)
    offsets = list(product(range(subdivisions), repeat=3))
    corner_steps = list(permutations(axes))
    for coarse, material in voxels.items():
        for offset in offsets:
            corner = subdivisions * np.asarray(coarse) + offset
            for first, second, _ in corner_steps:
                points = np.array([corner, corner + first, corner + first + second, corner + 1])
                rows = [node_rows.setdefault(tuple(point), len(node_rows)) for point in points]
                cells.append(rows)
                tags.append(material)
                if material == 12 and corner[0] == 14 * subdivisions - 1:
                    face = [row for row, point in zip(rows, points) if point[0] == 14 * subdivisions]
                    if len(face) == 3:
                        faces.append(face)
    return (np.asarray(list(node_rows)) * (_CELL_UM / subdivisions),
            np.asarray(cells), np.asarray(tags), np.asarray(faces))


def _fixture_load(points_um, faces, target_lever_um):
    """Consistent nodal loads for a linear x-traction on the right end face."""
    vertices = points_um[faces]
    area = 0.5 * np.linalg.norm(np.cross(vertices[:, 1] - vertices[:, 0],
                                        vertices[:, 2] - vertices[:, 0]), axis=1)
    z = vertices[:, :, 2] - _CUT_Z_UM
    centroid = np.dot(area, z.mean(axis=1)) / area.sum()
    delta = z - centroid
    # The area average of the square of a linear field on a triangle.
    variance = np.dot(area, ((delta ** 2).sum(axis=1) + delta.sum(axis=1) ** 2) / 12) / area.sum()
    traction = 1 + (target_lever_um - centroid) * delta / variance
    forces = np.zeros_like(points_um)
    for j in range(3):
        # Integrate N_j * traction exactly using the triangular mass matrix.
        weights = area * (traction.sum(axis=1) + traction[:, j]) / 12
        np.add.at(forces[:, 0], faces[:, j], _LOAD_N * weights / area.sum())
    return forces


def _cut_load(points_um, cells, fields, relative_points_m):
    """Accumulate upper-subdomain internal nodal forces on the shared cut."""
    points_m = points_um * 1e-6
    above = points_um[cells, 2].min(axis=1) >= _CUT_Z_UM - 1e-12
    top = cells[above]
    affine = np.concatenate((np.ones((len(top), 4, 1)), points_m[top]), axis=2)
    gradients = np.linalg.inv(affine)[:, 1:, :]
    element_force = np.einsum("eij,ejk,e->eki", fields.stress_Pa[above], gradients,
                              fields.volume_m3[above])
    internal = np.zeros_like(points_um)
    for j in range(4):
        np.add.at(internal, top[:, j], element_force[:, j])

    plane = np.isclose(points_um[:, 2], _CUT_Z_UM, rtol=0, atol=1e-12)
    patch_forces, patch_moments = [], []
    for center in _PATCH_CENTERS:
        mask = plane & (np.abs(points_um[:, 0] - center * _CELL_UM) <= _CELL_UM + 1e-12)
        # The upper free-body reaction has the opposite sign to its load on the lower side.
        transmitted = -internal[mask]
        patch_forces.append(transmitted.sum(axis=0))
        patch_moments.append(np.cross(relative_points_m[mask], transmitted).sum(axis=0))
    np.testing.assert_allclose(np.sum(patch_forces, axis=0), -internal[plane].sum(axis=0),
                               rtol=0, atol=2e-13)
    return np.array(patch_forces), np.array(patch_moments)


def _report_load(points_um, cells, cell_ids, points_m, forces, target_lever_um,
                 result, center_modulus_ratio):
    force = forces.sum(axis=0)
    moment = np.cross(points_m, forces).sum(axis=0)
    np.testing.assert_allclose(force, [_LOAD_N, 0, 0], rtol=0, atol=1e-21)
    np.testing.assert_allclose(moment, [0, _LOAD_N * target_lever_um * 1e-6, 0],
                               rtol=0, atol=1e-26)
    np.testing.assert_array_equal(result.cell_fields.cell_ids, cell_ids)
    np.testing.assert_allclose(result.strain_energy_J, 0.5 * np.sum(forces * result.displacement_m),
                               rtol=1e-8, atol=0)
    np.testing.assert_allclose(result.reaction_N.sum(axis=0), -force, rtol=0, atol=2e-13)
    np.testing.assert_allclose(np.cross(points_m, result.reaction_N).sum(axis=0),
                               -moment, rtol=0, atol=3e-19)
    patch_forces, patch_moments = _cut_load(points_um, cells, result.cell_fields, points_m)
    np.testing.assert_allclose(patch_forces.sum(axis=0), force, rtol=0, atol=2e-13)
    np.testing.assert_allclose(patch_moments.sum(axis=0), moment, rtol=0, atol=3e-19)
    report = {
        "applied_force_N": force.tolist(),
        "applied_moment_about_cut_origin_Nm": moment.tolist(),
        "patch_forces_N": patch_forces.tolist(),
        "patch_moments_about_cut_origin_Nm": patch_moments.tolist(),
    }
    if center_modulus_ratio is not None:
        report["applied_work_J"] = float(result.strain_energy_J)
    return report


def _solve_cases(mesh, target_levers_um, solver="banded", *, center_modulus_ratio=None):
    """Batch loads only when geometry, materials and restraints are unchanged."""
    points_um, cells, tags, faces = mesh
    node_ids = np.arange(len(points_um), dtype=np.uint64) + np.uint64(2**53 + 701)
    cell_ids = np.arange(len(cells), dtype=np.uint64) + np.uint64(2**53 + 130000)
    materials = {int(tag): {"young_modulus_pa": 8e6, "poisson_ratio": 0.29}
                 for tag in np.unique(tags)}
    if center_modulus_ratio is not None:
        materials[22]["young_modulus_pa"] *= center_modulus_ratio
    model = Tet4Bundle(points_um, cells, node_ids, cell_ids, tags, materials, "um")
    left = np.isclose(points_um[:, 0], -14 * _CELL_UM, rtol=0, atol=1e-12)
    relative_points_m = (points_um - [0, 0, _CUT_Z_UM]) * 1e-6
    forces = [_fixture_load(points_um, faces, lever) for lever in target_levers_um]
    cases = [
        {int(node_ids[i]): load[i].tolist() for i in np.flatnonzero(load[:, 0])}
        for load in forces
    ]
    results = solve_static_tet4_load_cases(
        model, force_cases=cases,
        fixed_dofs_by_id={int(n): ("x", "y", "z") for n in node_ids[left]},
        return_cell_fields=True, solver=solver,
    )
    return [_report_load(points_um, cells, cell_ids, relative_points_m, load, lever,
                         result, center_modulus_ratio)
            for load, lever, result in zip(forces, target_levers_um, results)]


def _solve(mesh, target_lever_um, solver="banded", *, center_modulus_ratio=None):
    return _solve_cases(mesh, (target_lever_um,), solver=solver,
                        center_modulus_ratio=center_modulus_ratio)[0]


def _compare_center_material(mesh):
    """Change only the stiffness of the already-fused center region."""
    cases = {}
    for ratio in (0.5, 1.0, 2.0):
        result = _solve(mesh, 0., center_modulus_ratio=ratio)
        fraction = np.asarray(result["patch_forces_N"])[:, 0] / _LOAD_N
        cases[str(ratio)] = {
            "axial_force_fraction": fraction.tolist(),
            "patch_forces_N": result["patch_forces_N"],
            "applied_work_J": result["applied_work_J"],
        }
    return {"patch_order": ["left", "center", "right"], "cases": cases}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center-material", action="store_true",
                        help="keep the load fixed and vary only the center modulus")
    args = parser.parse_args(argv)
    mesh = _make_coupon()
    if args.center_material:
        print(json.dumps(_compare_center_material(mesh), indent=2, allow_nan=False))
        return
    responses = dict(zip(("uniform_traction", "zero_moment", "reversed_moment"),
                         _solve_cases(mesh, (2.4, 0.0, -2.4))))
    shares = np.array([np.asarray(case["patch_forces_N"])[:, 0] / _LOAD_N
                       for case in responses.values()])
    np.testing.assert_allclose(shares[0], shares[2, ::-1], rtol=0, atol=5e-4)
    np.testing.assert_allclose(shares[1], (shares[0] + shares[2]) / 2, rtol=0, atol=5e-4)
    if not (shares[0, 0] > 0.5 and shares[2, 2] > 0.5):
        raise RuntimeError("The dominant outer load path did not switch")
    zero_patch_z = np.asarray(responses["zero_moment"]["patch_forces_N"])[:, 2]
    if not (zero_patch_z[0] > 0 and zero_patch_z[1] < 0 and zero_patch_z[2] > 0):
        raise RuntimeError("The zero-moment case lost its local normal load transfer")
    print(json.dumps({"patch_order": ["left", "center", "right"],
                      "cut_origin_um": [0, 0, _CUT_Z_UM], "cases": responses},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
