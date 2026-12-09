# SPDX-License-Identifier: MIT
"""Small-strain mechanics-to-DC frame covariance on a connected 3-D solid."""
from dataclasses import replace

import numpy as np

from fibernet.examples import tet4_mechanoelectric_looped_network as demo
from fibernet.sim.tet4 import solve_static_tet4
from fibernet.sim.tet4_dc import solve_dc_tet4
from fibernet.sim.tet4_resistance_attribution import tet4_resistance_sensitivity


def test_rigid_change_of_frame_preserves_loaded_network_response():
    points, cells = demo._lattice()
    bundle = demo._bundle(points, cells, "stiff_half")
    assert (len(points), len(cells), len(set(bundle.material_ids))) == (387, 1056, 2)
    x = points[:, 0]
    left, right = x == x.min(), x == x.max()
    left_ids, right_ids = [list(map(int, bundle.node_ids[m])) for m in (left, right)]
    fixed = dict.fromkeys(left_ids, ("x", "y", "z"))
    electrodes = {**dict.fromkeys(left_ids, 0.), **dict.fromkeys(right_ids, 1.)}
    conductivity = {demo.BASE_ID: 1., demo.STIFF_ID: 1.7}
    total_force = np.array([.30, .03, -.04])  # N, not a uniform surface traction.

    def solve(frame_mesh, force):
        mechanics = solve_static_tet4(
            frame_mesh, forces_by_id=dict.fromkeys(right_ids, force / len(right_ids)),
            fixed_dofs_by_id=fixed, return_cell_fields=True,
        )
        np.testing.assert_array_equal(mechanics.node_ids, bundle.node_ids)
        np.testing.assert_array_equal(mechanics.cell_fields.cell_ids, bundle.cell_ids)
        np.testing.assert_array_equal(mechanics.cell_fields.material_ids, bundle.material_ids)
        np.testing.assert_allclose(mechanics.reaction_N[left].sum(axis=0), -force, atol=1e-10)
        independent_work = (mechanics.displacement_m[right] @ force).mean() / 2
        np.testing.assert_allclose(mechanics.strain_energy_J, independent_work, rtol=1e-9)
        updated = replace(frame_mesh, points=frame_mesh.points + 1e3 * mechanics.displacement_m)
        electric = []
        for mesh in (frame_mesh, updated):
            dc = solve_dc_tet4(mesh, conductivity_S_per_m_by_material=conductivity,
                              electrode_voltage_V_by_id=electrodes)
            np.testing.assert_array_equal(dc.node_ids, bundle.node_ids)
            np.testing.assert_array_equal(dc.cell_ids, bundle.cell_ids)
            into_high = dc.electrode_current_into_solid_A[right].sum()
            assert into_high > 0
            assert abs(dc.net_electrode_current_A) < 1e-12
            np.testing.assert_allclose(dc.total_joule_power_W, into_high, rtol=1e-9)
            electric.append((dc, 1. / into_high))
        return mechanics, electric

    q = np.array([[.36, -.48, .80], [.80, .60, 0.], [-.48, .64, .60]])
    np.testing.assert_allclose(q @ q.T, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(np.linalg.det(q), 1., atol=1e-15)
    rotated = replace(bundle, points=points @ q.T + np.array([6., -4., 2.]))
    first, base_dc = solve(bundle, total_force)
    second, rotated_dc = solve(rotated, q @ total_force)
    np.testing.assert_allclose(second.displacement_m, first.displacement_m @ q.T,
                               rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(second.reaction_N, first.reaction_N @ q.T,
                               rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(second.strain_energy_J, first.strain_energy_J, rtol=1e-9)
    fields1, fields2 = first.cell_fields, second.cell_fields
    np.testing.assert_allclose(fields2.strain, q @ fields1.strain @ q.T,
                               rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(fields2.stress_Pa, q @ fields1.stress_Pa @ q.T,
                               rtol=1e-9, atol=1e-3)
    for (dc1, r1), (dc2, r2) in zip(base_dc, rotated_dc):
        np.testing.assert_allclose(r2, r1, rtol=1e-10)
        np.testing.assert_allclose(dc2.voltage_V, dc1.voltage_V, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(dc2.current_density_A_per_m2,
                                   dc1.current_density_A_per_m2 @ q.T,
                                   rtol=1e-9, atol=1e-6)
        np.testing.assert_allclose(dc2.joule_power_W_by_cell, dc1.joule_power_W_by_cell,
                                   rtol=1e-9, atol=1e-15)
    baseline_change = base_dc[1][1] - base_dc[0][1]
    rotated_change = rotated_dc[1][1] - rotated_dc[0][1]
    assert abs(baseline_change) > .1  # Ensure the load did measurably change resistance.
    np.testing.assert_allclose(rotated_change, baseline_change, rtol=1e-8)

    # The initial slope includes both geometry and independently specified
    # material-rate perturbations. IDs, not row order, identify motion.
    rates = {demo.BASE_ID: .4, demo.STIFF_ID: -.17}

    def slope(frame, motion, ids):
        return tet4_resistance_sensitivity(
            frame, motion, node_ids=ids, conductivity_S_per_m_by_material=conductivity,
            electrode_voltage_V_by_id=electrodes,
            log_conductivity_derivative_by_material=rates,
        )

    original = slope(bundle, first.displacement_m, first.node_ids)
    transformed = slope(rotated, second.displacement_m[::-1], second.node_ids[::-1])
    for key in ("reference_ohm", "current_aligned_log_derivative", "transverse_log_derivative"):
        np.testing.assert_allclose(getattr(transformed.geometry, key), getattr(original.geometry, key),
                                   rtol=1e-9, atol=1e-12)
    assert abs(original.geometry.log_derivative) > 1e-7
    assert abs(original.material_log_derivative) > 1e-3
    assert tuple(k for k, _ in transformed.material_log_derivatives) == tuple(
        k for k, _ in original.material_log_derivatives
    )
    np.testing.assert_allclose([v for _, v in transformed.material_log_derivatives],
                               [v for _, v in original.material_log_derivatives], rtol=1e-9)
    np.testing.assert_allclose(transformed.log_derivative, original.log_derivative, rtol=1e-9)

    def log_resistance(frame, displacement, step):
        mesh = replace(frame, points=frame.points + (1e3 * step) * displacement)
        sigma = {mid: value * np.exp(step * rates[mid]) for mid, value in conductivity.items()}
        result = solve_dc_tet4(
            mesh, conductivity_S_per_m_by_material=sigma, electrode_voltage_V_by_id=electrodes,
        )
        return -np.log(result.electrode_current_into_solid_A[right].sum())

    step = .002
    for frame, motion, result in ((bundle, first, original), (rotated, second, transformed)):
        plus = log_resistance(frame, motion.displacement_m, step)
        minus = log_resistance(frame, motion.displacement_m, -step)
        np.testing.assert_allclose((plus - minus) / (2 * step), result.log_derivative, rtol=1e-6)
