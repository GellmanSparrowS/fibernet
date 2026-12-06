# SPDX-License-Identifier: MIT
"""Small one-way solid-to-pore calculation on a bonded three-path scaffold.

Run after installing FiberNet with the pore-flow extra on Python 3.10+:
    python -m fibernet.examples.tet4_solid_to_pore_flow
"""
import argparse
import json
import os
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from fibernet.sim.tet4 import solve_static_tet4
from fibernet.sim.tet4_pore import solve_matched_pore_geometry, solve_matched_pore_geometry_cases
from fibernet.sim.tet4_pore_interface import _faces as _boundary_faces, prepare_conforming_pore_wall
from .tet4_periodic_pore import _scaffold_voxels, _voxel_bundle, bundle


def _extend_interface(solid, fluid, displacements_mm):
    # Compatibility helper for this fixed mm example.
    wall = prepare_conforming_pore_wall(solid, fluid)
    return wall._offsets(displacements_mm, solid.node_ids, 1.)


def _grip_case(solid, stroke_m):
    p = solid.points[:, 0]
    left, right = p == p.min(), p == p.max()
    fixed = {int(k): ("x", "y", "z") for k in solid.node_ids[left]}
    fixed.update({int(k): ("y", "z") for k in solid.node_ids[right]})
    imposed = {int(k): {"x": stroke_m} for k in solid.node_ids[right]}
    return left, right, fixed, imposed


def _grip_reaction(solid, motion, left, right, stroke_m):
    if not np.array_equal(motion.node_ids, solid.node_ids):
        raise ValueError("solid result node IDs must match the source bundle")
    force_l = float(motion.reaction_N[left, 0].sum())
    force_r = float(motion.reaction_N[right, 0].sum())
    if not force_r * stroke_m > 0 or abs(force_l + force_r) > 1e-8 * abs(force_r):
        raise ValueError("solid grip reaction is unbalanced")
    return force_r


def _mechanics(solid, stroke_m):
    left, right, fixed, imposed = _grip_case(solid, stroke_m)
    motion = solve_static_tet4(solid, forces_by_id={}, fixed_dofs_by_id=fixed,
                               prescribed_displacements_m_by_id=imposed)
    return motion, _grip_reaction(solid, motion, left, right, stroke_m)


def _reshaped_pore(solid, fluid, motion, *, wall=None):
    if wall is None:
        wall = prepare_conforming_pore_wall(solid, fluid)
    return wall.deform(motion.displacement_m, node_ids=motion.node_ids)


def _flow(solid, fluid, motion):
    return solve_matched_pore_geometry(fluid, _reshaped_pore(solid, fluid, motion),
                                       viscosity_Pa_s=.001, pressure_gradient_Pa_per_m=500.)


def demo():
    solid = _voxel_bundle(_scaffold_voxels(), elastic_modulus=2e9)
    fluid = bundle()
    stroke_m = 2e-6
    motion, force_r = _mechanics(solid, stroke_m)
    out = _flow(solid, fluid, motion)
    return dict(solid_tetrahedra=len(solid.cell_ids), pore_tetrahedra=len(fluid.cell_ids),
                grip_stroke_m=stroke_m, grip_reaction_N=force_r,
                scope="small-strain solid to fixed-geometry stationary Stokes",
                baseline_flow_m3_s=out.baseline.axial_flow_m3_s,
                loaded_flow_m3_s=out.deformed.axial_flow_m3_s,
                relative_bulk_flow_change=out.relative_bulk_flow_change,
                relative_end_flow_change=list(out.relative_cap_flow_change),
                minimum_cell_volume_ratio=out.min_cell_volume_ratio,
                maximum_cell_volume_ratio=out.max_cell_volume_ratio)


def compare_materials():
    """Compare the same scaffold and fluid at equal signed grip reaction."""
    soft = _voxel_bundle(_scaffold_voxels(), elastic_modulus=1e9)
    stiff = replace(soft, materials={1: dict(young_modulus_pa=2e9, poisson_ratio=.3)})
    fluid = bundle()
    calibration_m = 2e-6
    force_N = .15
    preparations = []
    wall = prepare_conforming_pore_wall(soft, fluid)
    for solid in (soft, stiff):
        _, calibration_N = _mechanics(solid, calibration_m)
        for sign in (-1, 1):
            target_N = sign * force_N
            stroke_m = calibration_m * target_N / calibration_N
            motion, reaction_N = _mechanics(solid, stroke_m)
            if not np.isclose(reaction_N, target_N, rtol=2e-10, atol=0.):
                raise ValueError("actual grip reaction does not match the target")
            preparations.append((stroke_m, reaction_N, _reshaped_pore(solid, fluid, motion, wall=wall)))
    flow = solve_matched_pore_geometry_cases(
        fluid, [item[2] for item in preparations],
        viscosity_Pa_s=.001, pressure_gradient_Pa_per_m=500.,
    )
    loaded = [
        dict(stroke_m=stroke_m, reaction_N=reaction_N, bulk_flow_m3_s=q.deformed.axial_flow_m3_s,
             relative_bulk_change=q.relative_bulk_flow_change,
             relative_end_change=list(q.relative_cap_flow_change))
        for (stroke_m, reaction_N, _), q in zip(preparations, flow)
    ]
    results = []
    for index, solid in enumerate((soft, stiff)):
        cases = loaded[2*index:2*index+2]
        minus, plus = cases
        slope = (plus["relative_bulk_change"] - minus["relative_bulk_change"]) / (2 * force_N)
        results.append(dict(young_modulus_Pa=solid.materials[1]["young_modulus_pa"],
                            cases=cases, relative_bulk_slope_per_N=slope))
    return dict(target_force_magnitude_N=force_N,
                scope="same scaffold, equal signed grip reaction, one-way stationary Stokes",
                materials=results)


def compare_open_pressure(*, refined=False, velocity_vtu_dir=None):
    """Compare stationary open-pressure flow after loading the same scaffold.

    Optionally write the full P2 velocity to a new output directory.
    """
    from fibernet.sim.tet4_open_stokes import (
        solve_matched_open_pressure_stokes_cases, write_open_stokes_velocity_vtu,
    )

    destination = Path(velocity_vtu_dir) if velocity_vtu_dir is not None else None
    if destination is not None:
        if os.path.lexists(destination):
            raise FileExistsError(f"Velocity output directory already exists: {destination}")
        if not destination.parent.is_dir():
            raise NotADirectoryError(destination.parent)

    scale = 2 if refined else 1
    voxels = set(product(range(8), range(7), range(7)))
    solid_voxels = _scaffold_voxels()
    offsets = tuple(product(range(scale), repeat=3))

    def mesh(coarse, modulus=1.):
        cells = {tuple(scale * i + j for i, j in zip(voxel, offset))
                 for voxel in coarse for offset in offsets}
        result = _voxel_bundle(cells, elastic_modulus=modulus)
        return replace(result, points=result.points / scale)

    fluid = mesh(voxels - solid_voxels)
    soft = mesh(solid_voxels, 1e9)
    stiff = replace(soft, materials={1: dict(young_modulus_pa=2e9, poisson_ratio=.3)})
    wall = prepare_conforming_pore_wall(soft, fluid, solver="cg" if refined else "direct")
    drop_Pa, viscosity_Pa_s, target_N = .0035, .001, .6

    def describe_flow(result):
        return dict(flow_m3_s=result.axial_flow_m3_s,
                    cap_outward_flow_m3_s=list(result.outward_cap_flow_m3_s),
                    cap_mass_relative_error=result.cap_mass_relative_error,
                    pressure_work_relative_error=result.dissipation_relative_error)

    preparations = []
    for name, solid in (("loaded_1gpa", soft), ("loaded_2gpa", stiff)):
        _, calibration_N = _mechanics(solid, 2e-6)
        stroke_m = 2e-6 * target_N / calibration_N
        left, right, fixed, imposed = _grip_case(solid, stroke_m)
        motion, loaded = wall.solve_static_and_deform(
            solid, forces_by_id={}, fixed_dofs_by_id=fixed,
            prescribed_displacements_m_by_id=imposed,
        )
        reaction_N = _grip_reaction(solid, motion, left, right, stroke_m)
        if not np.isclose(reaction_N, target_N, rtol=2e-10, atol=0.):
            raise ValueError("actual grip reaction does not match the target")
        preparations.append((name, solid, stroke_m, reaction_N, loaded))
    reference, loaded_results = solve_matched_open_pressure_stokes_cases(
        fluid, [item[4] for item in preparations],
        viscosity_Pa_s=viscosity_Pa_s, pressure_drop_Pa=drop_Pa,
        include_quadratic_velocity=destination is not None,
    )
    baseline = describe_flow(reference)
    cases = []
    for (_, solid, stroke_m, reaction_N, _), result in zip(preparations, loaded_results):
        flow = describe_flow(result)
        ratio = flow["flow_m3_s"] / baseline["flow_m3_s"] - 1.
        cases.append(dict(young_modulus_Pa=solid.materials[1]["young_modulus_pa"],
                          grip_stroke_m=stroke_m, grip_reaction_N=reaction_N,
                          relative_flow_change=ratio, **flow))
    summary = dict(scope="one-way stationary flow at fixed open-end pressure after solid loading",
                tier="refined" if refined else "standard", solid_tetrahedra=len(soft.cell_ids),
                pore_tetrahedra=len(fluid.cell_ids), pressure_drop_Pa=drop_Pa,
                viscosity_Pa_s=viscosity_Pa_s, target_grip_reaction_N=target_N,
                baseline=baseline, cases=cases)
    if destination is not None:
        fields = {"baseline": reference.quadratic_velocity}
        fields.update((item[0], result.quadratic_velocity)
                      for item, result in zip(preparations, loaded_results))
        destination.mkdir()
        files = {case: f"{case}.vtu" for case in fields}
        written = []
        try:
            for case, field in fields.items():
                path = destination / files[case]
                write_open_stokes_velocity_vtu(path, field)
                written.append(path)
        except Exception:
            for path in reversed(written):
                try:
                    path.unlink()
                except OSError:
                    pass  # Preserve the original error, even if cleanup fails.
            try:
                destination.rmdir()  # Never remove a directory with unknown files.
            except OSError:
                pass
            raise
        summary["velocity_vtu_files"] = files
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--matched-force", action="store_true",
                       help="compare two elastic moduli at equal signed grip forces (periodic)")
    modes.add_argument("--open-pressure", action="store_true",
                       help="compare two elastic moduli at equal grip force (NGSolve)")
    parser.add_argument("--refined", action="store_true",
                        help="use 18,144 pore tetrahedra with --open-pressure")
    parser.add_argument("--velocity-vtu-dir", type=Path, metavar="DIR",
                        help="write three quadratic velocity fields to a new directory with --open-pressure")
    args = parser.parse_args(argv)
    if args.refined and not args.open_pressure:
        parser.error("--refined requires --open-pressure")
    if args.velocity_vtu_dir is not None and not args.open_pressure:
        parser.error("--velocity-vtu-dir requires --open-pressure")
    if args.open_pressure:
        result = compare_open_pressure(refined=args.refined, velocity_vtu_dir=args.velocity_vtu_dir)
    elif args.matched_force:
        result = compare_materials()
    else:
        result = demo()
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
