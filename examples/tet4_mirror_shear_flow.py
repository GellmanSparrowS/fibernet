# SPDX-License-Identifier: MIT
"""Move one crosslink to change how a 3-D scaffold responds to signed shear.

Run from a source checkout with NGSolve available:
    python examples/tet4_mirror_shear_flow.py [--refined]

Pressure always drives along x. The right grip moves along y before the
steady Stokes solve. Mechanics does not receive a fluid load.
"""
import argparse
from dataclasses import replace
from itertools import product
import json

import numpy as np

from fibernet.examples.tet4_periodic_pore import _voxel_bundle
from fibernet.sim.tet4_open_stokes import solve_matched_open_pressure_stokes_cases
from fibernet.sim.tet4_pore_interface import prepare_conforming_pore_wall

_VOXEL_MM = 0.2
_WIDTH = 8
_STROKES_UM = (-16, -8, 8, 16)


def _reflect_voxel(voxel):
    x, y, z = voxel
    return x, _WIDTH - 1 - y, z


def _mesh(voxels, modulus_pa, scale):
    """Use matching half-meshes so reflection preserves even the tetrahedra."""
    halves = ({v for v in voxels if v[1] < _WIDTH // 2},
              {_reflect_voxel(v) for v in voxels if v[1] >= _WIDTH // 2})
    offsets = tuple(product(range(scale), repeat=3))

    def half_mesh(cells):
        refined = {tuple(scale * i + j for i, j in zip(voxel, off))
                   for voxel in cells for off in offsets}
        bundle = _voxel_bundle(refined, elastic_modulus=modulus_pa)
        nodes = np.rint(bundle.points / _VOXEL_MM).astype(np.int64)
        np.testing.assert_allclose(nodes * _VOXEL_MM, bundle.points, rtol=0, atol=1e-14)
        return bundle, nodes

    left, points_left = half_mesh(halves[0])
    right, points_right = half_mesh(halves[1])
    points_right[:, 1] = _WIDTH * scale - points_right[:, 1]
    xyz, rows = np.unique(np.vstack((points_left, points_right)), axis=0, return_inverse=True)
    rows = np.asarray(rows).ravel()
    cells = np.vstack((rows[left.tetrahedra],
                       rows[len(points_left) + right.tetrahedra][:, [0, 2, 1, 3]]))
    points = xyz * (_VOXEL_MM / scale)
    signs = np.linalg.det(points[cells[:, 1:]] - points[cells[:, :1]])
    if np.any(signs == 0):
        raise RuntimeError("The fixture has a degenerate tetrahedron")
    cells[signs < 0] = cells[signs < 0][:, [0, 2, 1, 3]]
    return replace(left, points=points, tetrahedra=cells,
                   node_ids=(101 + 7 * np.arange(len(points))).astype(np.uint64),
                   cell_ids=(201 + 11 * np.arange(len(cells))).astype(np.uint64),
                   material_ids=np.full(len(cells), left.material_ids[0], dtype=np.uint64))


def _mirror_rows(source, mirror, scale):
    positions = source.points.copy()
    positions[:, 1] = _WIDTH * _VOXEL_MM - positions[:, 1]

    def keys(points):
        return map(tuple, np.rint(points * (scale / _VOXEL_MM)).astype(int))

    lookup = {key: i for i, key in enumerate(keys(mirror.points))}
    rows = np.array([lookup[key] for key in keys(positions)])
    np.testing.assert_allclose(positions, mirror.points[rows], rtol=0, atol=1e-14)
    source_cells = {tuple(sorted(cell)) for cell in rows[source.tetrahedra]}
    mirror_cells = {tuple(sorted(cell)) for cell in mirror.tetrahedra}
    if source_cells != mirror_cells:
        raise RuntimeError("The pair must have exactly reflected connectivity")
    return rows


def _compare_shear(solid, pore, scale):
    wall = prepare_conforming_pore_wall(solid, pore, solver="cg" if scale == 2 else "direct")
    x = solid.points[:, 0]
    left, right = x == x.min(), x == x.max()
    fixed = {**dict.fromkeys(map(int, solid.node_ids[left]), ("x", "y", "z")),
             **dict.fromkeys(map(int, solid.node_ids[right]), ("x", "z"))}
    moves, shapes, reactions = [], [], []
    for stroke in _STROKES_UM:
        imposed = {int(node): {"y": stroke * 1e-6} for node in solid.node_ids[right]}
        motion, deformed = wall.solve_static_and_deform(
            solid, forces_by_id={}, fixed_dofs_by_id=fixed,
            prescribed_displacements_m_by_id=imposed,
        )
        np.testing.assert_array_equal(motion.node_ids, solid.node_ids)
        fl = motion.reaction_N[left].sum(axis=0)
        fr = motion.reaction_N[right].sum(axis=0)
        if fr[1] * stroke <= 0 or np.linalg.norm(fl + fr) > 1e-8 * np.linalg.norm(fr):
            raise RuntimeError("The grip reactions must balance")
        moves.append(motion.displacement_m)
        shapes.append(deformed)
        reactions.append(float(fr[1]))
    ref, deformed_results = solve_matched_open_pressure_stokes_cases(
        pore, shapes, pressure_drop_Pa=3.5e-3, viscosity_Pa_s=1e-3,
    )
    flow = {stroke: result.axial_flow_m3_s / ref.axial_flow_m3_s - 1.
            for stroke, result in zip(_STROKES_UM, deformed_results)}
    return dict(reference_flow_m3_s=ref.axial_flow_m3_s,
                reaction_N_by_stroke_um=dict(zip(_STROKES_UM, reactions)),
                relative_flow_change_by_stroke_um=flow,
                even_relative_change={u: (flow[u] + flow[-u]) / 2 for u in (8, 16)},
                odd_relative_change={u: (flow[u] - flow[-u]) / 2 for u in (8, 16)},
                max_mass_relative_error=max(r.cap_mass_relative_error for r in deformed_results),
                max_work_relative_error=max(r.dissipation_relative_error for r in deformed_results)), moves


def run_example(*, refined=False):
    scale = 2 if refined else 1
    duct = set(product(range(8), range(_WIDTH), range(7)))
    symmetric = set(product(range(2, 6), (2, 5), (2, 4)))
    symmetric.update(product((3,), range(2, 6), (2,)))
    symmetric.update(product((4,), (2, 5), range(2, 5)))
    shifted = (symmetric - {(4, 2, 3)}) | {(3, 2, 3)}
    mirrored = {_reflect_voxel(v) for v in shifted}
    if not len(symmetric) == len(shifted) == len(mirrored):
        raise RuntimeError("The layouts must have the same solid volume")
    solids = [_mesh(v, 1e9, scale) for v in (symmetric, shifted, mirrored)]
    pores = [_mesh(duct - v, 1., scale) for v in (symmetric, shifted, mirrored)]
    symmetric_rows = _mirror_rows(solids[0], solids[0], scale)
    shifted_rows = _mirror_rows(solids[1], solids[2], scale)
    _mirror_rows(pores[0], pores[0], scale)
    _mirror_rows(pores[1], pores[2], scale)

    results = [_compare_shear(so, po, scale) for so, po in zip(solids, pores)]
    (baseline, a), (moved, b), (mirror, c) = results
    for first, second, rows in ((a, a, symmetric_rows), (b, c, shifted_rows)):
        for u, v in zip(first, second[::-1]):
            np.testing.assert_allclose(u * [1, -1, 1], v[rows], rtol=1e-6, atol=1e-13)
    np.testing.assert_allclose(list(baseline["odd_relative_change"].values()), 0., atol=1e-8)
    np.testing.assert_allclose(moved["reference_flow_m3_s"], mirror["reference_flow_m3_s"], rtol=1e-8, atol=0.)
    for u in (8, 16):
        odd = moved["odd_relative_change"][u]
        if abs(odd) < 1e-6:
            raise RuntimeError("The shifted link must break the reflection cancellation")
        np.testing.assert_allclose(odd, -mirror["odd_relative_change"][u], atol=1e-9, rtol=1e-4)
    return dict(solid_tetrahedra=len(solids[0].cell_ids), pore_tetrahedra=len(pores[0].cell_ids),
                symmetric=baseline, shifted=moved, mirror=mirror)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", action="store_true", help="use 20,544 pore tetrahedra")
    args = parser.parse_args()
    print(json.dumps(run_example(refined=args.refined), indent=2, allow_nan=False))
