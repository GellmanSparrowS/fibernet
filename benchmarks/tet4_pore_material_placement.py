# SPDX-License-Identifier: MIT
"""Compare material placement at equal stroke and equal axial reaction."""

import argparse
import json
from dataclasses import replace
from itertools import product

import numpy as np

from examples.tet4_stable_material_retag import mesh_identity, reassign_cells
from fibernet.examples.tet4_periodic_pore import _scaffold_voxels, _voxel_bundle
from fibernet.examples.tet4_solid_to_pore_flow import _mechanics
from fibernet.sim.tet4_pore_interface import prepare_conforming_pore_wall

_VISCOSITY_PA_S = .001
_PRESSURE_DROP_PA = .0035
_STROKE_M = 2e-6
_REACTION_N = .6


def _prepare(scale):
    domain = set(product(range(8), range(7), range(7)))
    scaffold = _scaffold_voxels()
    offsets = tuple(product(range(scale), repeat=3))

    def bundle(voxels, modulus):
        cells = {tuple(scale * i + d for i, d in zip(v, off))
                 for v in voxels for off in offsets}
        mesh = _voxel_bundle(cells, elastic_modulus=modulus)
        return replace(mesh, points=mesh.points / scale)

    fluid = bundle(domain - scaffold, 1.)
    solid = bundle(scaffold, 1e9)
    voxels = np.floor(solid.points[solid.tetrahedra].mean(axis=1) / .2).astype(int)
    layouts = {"axial": {(3, 2, 2), (4, 2, 2)}, "bridge": {(3, 3, 2), (4, 2, 3)}}
    wall = prepare_conforming_pore_wall(solid, fluid, solver="direct" if scale == 1 else "cg")
    signature = mesh_identity(solid)
    xyz = solid.points[solid.tetrahedra]
    volume = abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1])) / 6
    cases = []
    for label, region in layouts.items():
        mask = np.array([tuple(index) in region for index in voxels])
        fraction = float(volume[mask].sum() / volume.sum())
        if not np.isclose(fraction, 1 / 7, rtol=1e-12, atol=0.):
            raise ValueError("The two stiff regions must have the same prescribed volume")
        layout = reassign_cells(
            solid, expected_mesh_identity=signature, cell_ids=solid.cell_ids[mask],
            material_id=2, material={"young_modulus_pa": 4e9, "poisson_ratio": .3},
        )
        stroke_motion, reaction = _mechanics(layout, _STROKE_M)
        matched_stroke = _STROKE_M * _REACTION_N / reaction
        force_motion, matched_reaction = _mechanics(layout, matched_stroke)
        if not np.isclose(matched_reaction, _REACTION_N, rtol=2e-10, atol=0.):
            raise ValueError("The calculated grip reaction does not match the target")
        for control, stroke, force, motion in (
            ("stroke", _STROKE_M, reaction, stroke_motion),
            ("reaction", matched_stroke, matched_reaction, force_motion),
        ):
            if not np.isclose(2 * motion.strain_energy_J, stroke * force, rtol=1e-8, atol=0.):
                raise ValueError("Grip work does not match stored elastic energy")
            pore = wall.deform(motion.displacement_m, node_ids=motion.node_ids)
            cases.append((dict(layout=label, control=control, stroke_m=stroke, reaction_N=force,
                               stiff_volume_fraction=fraction), pore))
    return len(solid.cell_ids), fluid, cases


def _run(scale, periodic):
    solid_cells, fluid, cases = _prepare(scale)
    loaded = [pore for _, pore in cases]
    if periodic:
        from fibernet.sim.tet4_pore import solve_matched_pore_geometry_cases

        gradient = _PRESSURE_DROP_PA / (np.ptp(fluid.points[:, 0]) * 1e-3)
        pairs = solve_matched_pore_geometry_cases(
            fluid, loaded, viscosity_Pa_s=_VISCOSITY_PA_S, pressure_gradient_Pa_per_m=gradient,
        )
        reference = pairs[0].baseline

        def describe(result):
            return dict(flow_m3_s=result.axial_flow_m3_s, power_error=result.power_relative_error,
                        cap_pair_error=result.cap_pair_relative_error,
                        cap_bulk_gap=result.cap_volume_relative_error)

        outputs = [describe(pair.deformed) for pair in pairs]
        drive = dict(boundary="periodic", pressure_gradient_Pa_per_m=gradient)
    else:
        from fibernet.sim.tet4_open_stokes import solve_matched_open_pressure_stokes_cases

        reference, results = solve_matched_open_pressure_stokes_cases(
            fluid, loaded, viscosity_Pa_s=_VISCOSITY_PA_S, pressure_drop_Pa=_PRESSURE_DROP_PA,
        )

        def describe(result):
            return dict(flow_m3_s=result.axial_flow_m3_s, power_error=result.dissipation_relative_error,
                        cap_pair_error=result.cap_mass_relative_error)

        outputs = [describe(result) for result in results]
        drive = dict(boundary="open-pressure", pressure_drop_Pa=_PRESSURE_DROP_PA)

    before = describe(reference)
    for output, (case, _) in zip(outputs, cases):
        output.update(case, relative_flow_change=output["flow_m3_s"] / before["flow_m3_s"] - 1.)
    return dict(solid_tetrahedra=solid_cells, pore_tetrahedra=len(fluid.cell_ids),
                viscosity_Pa_s=_VISCOSITY_PA_S, drive=drive, reference=before, cases=outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--refined", action="store_true", help="use 18,144 pore cells (open pressure)")
    options.add_argument("--periodic", action="store_true", help="use periodic drive on the standard mesh")
    args = parser.parse_args()
    print(json.dumps(_run(2 if args.refined else 1, args.periodic), allow_nan=False))


if __name__ == "__main__":
    main()
