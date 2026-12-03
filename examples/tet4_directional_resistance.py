# SPDX-License-Identifier: MIT
"""Predict how force direction changes DC resistance on one 3-D fiber solid.

Run from a checkout: python -m examples.tet4_directional_resistance

A small-strain, geometry-only sensitivity for a synthetic connected scaffold.
The clamp, electrodes and conductivity are fixed. The default divides the
force evenly among cap nodes; use --traction to apply uniform Cartesian
traction on the cap. Compare mesh refinements with that option enabled.
No intrinsic piezoresistivity or nonlinear mechanical response is assumed.
"""
from dataclasses import replace
from itertools import combinations
from math import fsum
import argparse
import json

import numpy as np
from fibernet.examples import tet4_mechanoelectric_looped_network as demo
from fibernet.sim.tet4 import solve_static_tet4, solve_static_tet4_load_cases
from fibernet.sim.tet4_dc import solve_dc_tet4
from fibernet.sim.tet4_loads import nodal_forces_from_traction


def _right_cap(points_mm, cells, right):
    faces = np.concatenate([cells[:, abc] for abc in combinations(range(4), 3)])
    cap = faces[right[faces].all(axis=1)]
    xyz = points_mm[cap] * 1e-3
    area = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1) / 2.
    area_m2 = fsum(area)
    np.testing.assert_allclose(area_m2, .75e-6, rtol=1e-13)
    center_m = np.sum(area[:, None] * xyz.mean(axis=1), axis=0) / area_m2
    return cap, area_m2, center_m


def run(*, traction: bool = False, refinement: int = 1):
    """Return basis sensitivities and independently solved oblique checks."""
    if type(traction) is not bool:
        raise TypeError("traction must be a bool")
    if type(refinement) is not int or not 1 <= refinement <= 3:
        raise ValueError("refinement must be 1, 2 or 3")
    if refinement > 1 and not traction:
        raise ValueError("refinement above 1 requires constant surface traction")
    mechanics_options = {"solver": "amg-cg"} if refinement > 1 else {}
    dc_options = {"solver": "cg"} if refinement > 1 else {}
    P, C = demo._lattice(refinement=refinement)
    B = demo._bundle(P, C, "stiff_half")
    Pc = P[C]
    left = P[:, 0] == P[:, 0].min()
    right = P[:, 0] == P[:, 0].max()
    li, ri = [list(map(int, B.node_ids[m])) for m in (left, right)]
    fixed = dict.fromkeys(li, ("x", "y", "z"))
    if traction:
        cap, area_m2, center_m = _right_cap(P, C, right)
        cap_ids = B.node_ids[cap]
    voltage = {**dict.fromkeys(li,0.), **dict.fromkeys(ri,1.)}
    sigma = dict.fromkeys(B.materials, 1.)
    J0 = solve_dc_tet4(B, conductivity_S_per_m_by_material=sigma,
                      electrode_voltage_V_by_id=voltage, **dc_options)
    power = J0.joule_power_W_by_cell
    W0 = fsum(power)
    R0 = 1. / fsum(J0.electrode_current_into_solid_A[right])
    J = J0.current_density_A_per_m2
    J_sq = np.einsum("ci,ci->c", J, J)
    n = np.divide(J, np.sqrt(J_sq)[:,None], out=np.zeros_like(J), where=J_sq[:,None]>0)
    volumes = np.abs(np.linalg.det((Pc[:,1:] - Pc[:,:1])*1e-3))/6.
    dirs = np.array([2., -1., 2.])/3.
    x_center = float((P[:,0].min()+P[:,0].max())/2)
    tags = {"near": np.all(Pc[:,:,0] <= x_center, axis=1),
            "far": np.all(Pc[:,:,0] >= x_center, axis=1)}
    if np.any(tags["near"] & tags["far"]) or not np.all(tags["near"] | tags["far"]):
        raise RuntimeError("Expected a conforming midplane material partition")
    vol_by_layout = {name: fsum(volumes[mask]) for name, mask in tags.items()}
    np.testing.assert_allclose(list(vol_by_layout.values()), vol_by_layout["near"], rtol=2e-15)

    def force_mapping(F):
        if traction:
            return nodal_forces_from_traction(B, cap_ids, traction_Pa=F / area_m2)
        return dict.fromkeys(ri, np.asarray(F) / len(ri))

    def check_mech(out, F, load):
        np.testing.assert_array_equal(out.cell_fields.cell_ids, J0.cell_ids)
        np.testing.assert_allclose(out.reaction_N[left].sum(axis=0), -F, rtol=1e-9, atol=1e-10)
        if traction:
            f = np.asarray([load[k] for k in ri])
            np.testing.assert_allclose(f.sum(axis=0), F, rtol=1e-12, atol=1e-15)
            moment = np.cross(center_m, F)
            np.testing.assert_allclose(np.cross(P[right] * 1e-3, f).sum(axis=0), moment,
                                       rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(np.cross(P * 1e-3, out.reaction_N).sum(axis=0), -moment,
                                       rtol=1e-8, atol=1e-12)
            work = float(np.sum(out.displacement_m[right] * f)) / 2.
        else:
            work = np.mean(out.displacement_m[right] @ F) / 2.
        np.testing.assert_allclose(out.strain_energy_J, work, rtol=1e-9)
        return out

    def mech(b, F):
        load = force_mapping(F)
        out = solve_static_tet4(b, forces_by_id=load, fixed_dofs_by_id=fixed,
                                return_cell_fields=True, **mechanics_options)
        return check_mech(out, F, load)

    def update_R(b, m):
        xyz = b.points + m.displacement_m * 1e3  # SI displacement -> mm net geometry.
        before = np.linalg.det(Pc[:, 1:] - Pc[:, :1])
        after = np.linalg.det(xyz[C][:, 1:] - xyz[C][:, :1])
        if not np.all(before * after > 0):
            raise RuntimeError("Deformation inverted or collapsed a tetrahedron")
        out = solve_dc_tet4(replace(b, points=xyz), conductivity_S_per_m_by_material=sigma,
                           electrode_voltage_V_by_id=voltage, **dc_options)
        into_high = fsum(out.electrode_current_into_solid_A[right])
        if into_high <= 0 or abs(out.net_electrode_current_A) >= 1e-12:
            raise RuntimeError("Invalid electrode current balance")
        np.testing.assert_allclose(out.total_joule_power_W, into_high, rtol=1e-9)
        return 1. / into_high

    def slope(e):
        # At fixed voltage and conductivity, project strain along the local
        # current. Stretch along J increases resistance, area strain lowers it.
        along = np.einsum("ci,cij,cj->c", n, e, n)
        return fsum(power * (2 * along - np.trace(e, axis1=1, axis2=2))) / W0

    layouts = {}
    for name, mask in tags.items():
        material_ids = np.where(mask, demo.STIFF_ID, demo.BASE_ID).astype(np.uint64)
        b = replace(B, material_ids=material_ids)
        # Dynamics are not needed. Three independent elastic load cases supply
        # the derivative under x, y, and z force components on the same cap.
        basis_N = .25 * np.eye(3)
        basis_loads = [force_mapping(F) for F in basis_N]
        basis = solve_static_tet4_load_cases(
            b, force_cases=basis_loads, fixed_dofs_by_id=fixed,
            return_cell_fields=True, **mechanics_options,
        )
        grad = np.asarray([slope(check_mech(out, F, load).cell_fields.strain) / .25
                           for out, F, load in zip(basis, basis_N, basis_loads)])
        predicted = float(grad @ dirs)
        norm_e_max = 0.
        samples = []
        for h in (.30, .15, .075):
            plus = mech(b, h * dirs)
            minus = mech(b, -h * dirs)
            norm_e_max = max(norm_e_max, float(np.max(np.linalg.norm(plus.cell_fields.strain,
                                                                    axis=(1, 2)))))
            r_plus, r_minus = update_R(b, plus), update_R(b, minus)
            log_plus, log_minus = np.log(r_plus), np.log(r_minus)
            observed = float((log_plus - log_minus) / (2 * h))
            samples.append({
                "force_magnitude_N": h,
                "resistance_plus_ohm": r_plus,
                "resistance_minus_ohm": r_minus,
                "centered_log_R_slope_per_N": observed,
                "slope_error_per_N": observed - predicted,
                "even_log_resistance_change": float((log_plus + log_minus) / 2 - np.log(R0)),
            })
        layouts[name] = {
            "stiff_cell_count": int(mask.sum()),
            "stiff_volume_m3": vol_by_layout[name],
            "log_R_gradient_per_N": grad.tolist(),
            "predicted_log_R_slope_per_N": predicted,
            "peak_strain_tensor_norm": norm_e_max,
            "held_out_samples": samples,
        }
    result = {"nodes": len(P), "tetrahedra": len(C), "unloaded_resistance_ohm": R0,
              "held_out_force_direction_xyz": dirs.tolist(), "layouts": layouts}
    if traction:
        result.update(loading="constant_cartesian_traction", refinement=refinement,
                      loaded_cap_area_m2=area_m2)
    return result


def main(argv=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traction", action="store_true",
                        help="apply uniform Cartesian traction on the loaded cap")
    parser.add_argument("--refinement", type=int, choices=(1, 2, 3), default=1,
                        help="subdivide the same solid (2 or 3 require --traction and solid-iterative)")
    args = parser.parse_args(argv)
    if args.refinement > 1 and not args.traction:
        parser.error("--refinement above 1 requires --traction")
    print(json.dumps(run(traction=args.traction, refinement=args.refinement), indent=2,
                     allow_nan=False))


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
