# SPDX-License-Identifier: MIT
"""Predict how force direction changes DC resistance on one 3-D fiber solid.

Run from a checkout: python -m examples.tet4_directional_resistance

A small-strain, geometry-only sensitivity for a synthetic connected scaffold.
The clamp, electrodes and conductivity are fixed. The total applied force is
evenly divided among nodes on the opposite cap (not a uniform surface traction).
No intrinsic piezoresistivity or nonlinear mechanical response is assumed.
"""
from dataclasses import replace
from math import fsum
import json

import numpy as np
from fibernet.examples import tet4_mechanoelectric_looped_network as demo
from fibernet.sim.tet4 import solve_static_tet4, solve_static_tet4_load_cases
from fibernet.sim.tet4_dc import solve_dc_tet4

def run():
    """Return basis sensitivities and independently solved oblique checks."""
    P, C = demo._lattice()
    B = demo._bundle(P, C, "stiff_half")
    Pc = P[C]
    left = P[:, 0] == P[:, 0].min()
    right = P[:, 0] == P[:, 0].max()
    li, ri = [list(map(int, B.node_ids[m])) for m in (left, right)]
    fixed = dict.fromkeys(li, ("x", "y","z"))
    voltage = {**dict.fromkeys(li,0.), **dict.fromkeys(ri,1.)}
    sigma = dict.fromkeys(B.materials, 1.)
    J0 = solve_dc_tet4(B, conductivity_S_per_m_by_material=sigma,
                      electrode_voltage_V_by_id=voltage)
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
        return dict.fromkeys(ri, np.asarray(F) / len(ri))

    def check_mech(out, F):
        np.testing.assert_array_equal(out.cell_fields.cell_ids, J0.cell_ids)
        np.testing.assert_allclose(out.reaction_N[left].sum(axis=0), -F, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(out.strain_energy_J, np.mean(out.displacement_m[right] @ F) / 2,
                                   rtol=1e-9)
        return out

    def mech(b, F):
        out = solve_static_tet4(b, forces_by_id=force_mapping(F),
                                fixed_dofs_by_id=fixed, return_cell_fields=True)
        return check_mech(out, F)

    def update_R(b, m):
        xyz = b.points + m.displacement_m * 1e3  # SI displacement -> mm net geometry.
        before = np.linalg.det(Pc[:, 1:] - Pc[:, :1])
        after = np.linalg.det(xyz[C][:, 1:] - xyz[C][:, :1])
        if not np.all(before * after > 0):
            raise RuntimeError("Deformation inverted or collapsed a tetrahedron")
        out = solve_dc_tet4(replace(b, points=xyz), conductivity_S_per_m_by_material=sigma,
                           electrode_voltage_V_by_id=voltage)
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
        basis = solve_static_tet4_load_cases(
            b, force_cases=[force_mapping(F) for F in basis_N],
            fixed_dofs_by_id=fixed, return_cell_fields=True,
        )
        grad = np.asarray([slope(check_mech(out, F).cell_fields.strain) / .25
                           for out, F in zip(basis, basis_N)])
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
    return {"nodes": len(P), "tetrahedra": len(C), "unloaded_resistance_ohm": R0,
            "held_out_force_direction_xyz": dirs.tolist(), "layouts": layouts}


def main():
    print(json.dumps(run(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
