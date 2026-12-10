# SPDX-License-Identifier: MIT
"""Probe two lateral shear inputs with six fixed terminal pads.

Run python -m examples.tet4_six_terminal_shear (--max-refinement 3 needs
the solid-iterative extra). This is a synthetic voltage sensitivity benchmark,
not an instrument detection limit or a calibrated piezoresistive model.
"""
import argparse
from dataclasses import replace
import json

import numpy as np
from scipy.optimize import least_squares

from fibernet.examples.tet4_mechanoelectric_looped_network import _bundle, _lattice
from fibernet.sim.tet4 import solve_static_tet4
from fibernet.sim.tet4_dc import solve_terminal_dc_tet4_cases


_CURRENT_A = 10e-6
_DRIVES = np.array([[1, -1, 0, 0, 0, 0], [0, 0, 1, -1, 0, 0],
                    [0, 0, 0, 0, 1, -1], [1, 0, 0, 0, -1, 0]], dtype=float)
_PARAMETERS = ("axial strain", "log conductivity contrast", "common log conductivity",
               "right-grip y shift / length", "right-grip z shift / length")


def _grip_modes(bundle, left, right, refinement):
    length_m = np.ptp(bundle.points[:, 0]) * 1e-3
    fixed = dict.fromkeys(map(int, bundle.node_ids[left]), ("x", "y", "z"))
    for axis in "xyz":
        # Compute one response per imposed component; elastic superposition
        # is used only for these small-displacement grip modes.
        values = {name: .005 * length_m if name == axis else 0. for name in "xyz"}
        result = solve_static_tet4(
            bundle, forces_by_id={}, fixed_dofs_by_id=fixed,
            prescribed_displacements_m_by_id=dict.fromkeys(
                map(int, bundle.node_ids[right]), values),
            solver="banded" if refinement == 1 else "amg-cg",
        )
        np.testing.assert_array_equal(result.node_ids, bundle.node_ids)
        np.testing.assert_allclose(result.reaction_N.sum(axis=0), 0., atol=1e-8)
        yield result.displacement_m / .005


def run(refinement):
    points, cells = _lattice(refinement=refinement)
    bundle = _bundle(points, cells, "stiff_half")
    x, y = points[:, :2].T
    left, right = x == x.min(), x == x.max()
    near, far = (.5 <= x) & (x <= 1.), (2. <= x) & (x <= 2.5)
    high, low = y == y.max(), y == y.min()
    masks = np.array((right, left, near & high, near & low, far & high, far & low))
    if np.max(masks.sum(axis=0)) != 1 or np.min(masks.sum(axis=1)) == 0:
        raise ValueError("The example requires six separate nonempty pads")
    pads = tuple(tuple(map(int, bundle.node_ids[m])) for m in masks)
    modes = tuple(_grip_modes(bundle, left, right, refinement))
    original = points[cells]
    det0 = np.linalg.det(original[:, 1:] - original[:, :1])
    upper = np.triu_indices(4)
    reciprocal_error = 0.

    def measure(parameters, drives=_DRIVES):
        nonlocal reciprocal_error
        axial, contrast, common, shear_y, shear_z = parameters
        changed = points + 1e3 * (axial*modes[0] + shear_y*modes[1] + shear_z*modes[2])
        sample = changed[cells]
        if not np.all(det0 * np.linalg.det(sample[:, 1:] - sample[:, :1]) > 0.):
            raise ValueError("The imposed grip motion inverted a cell")
        results = solve_terminal_dc_tet4_cases(
            replace(bundle, points=changed),
            electrode_node_ids=pads, current_cases_A=tuple(map(tuple, _CURRENT_A*drives)),
            conductivity_S_per_m_by_material={7: np.exp(common+contrast),
                                               19: .8*np.exp(common-contrast)},
        )
        voltages = np.array([item.terminal_voltage_V for item in results])
        transfer_V = voltages @ drives.T
        error = np.max(np.abs(transfer_V-transfer_V.T)) / np.max(np.diag(transfer_V))
        reciprocal_error = max(reciprocal_error, float(error))
        if error > 1e-9 or np.linalg.eigvalsh((transfer_V+transfer_V.T)/2)[0] <= 0.:
            raise ValueError("Terminal response is not a reciprocal positive network")
        return (transfer_V+transfer_V.T)/2

    zero = np.zeros(5)
    base = measure(zero)
    np.testing.assert_allclose(base[:3, :3], measure(zero, _DRIVES[:3]), atol=5e-13)
    scale = np.max(np.diag(base))
    base_vector = base[upper]

    def centered(step):
        return np.column_stack([
            (measure(v)[upper]-measure(-v)[upper])/(2*step*scale)
            for v in step*np.eye(5)
        ])

    jacobian = centered(5e-5)
    np.testing.assert_allclose(jacobian, centered(1e-4), rtol=8e-5, atol=8e-8)
    # At prescribed currents a common factor in conductivity divides voltage.
    np.testing.assert_allclose(jacobian[:, 2], -base_vector/scale, rtol=1e-7, atol=1e-8)

    held_yz = np.array((.003, .008, .04, -.001, .001))
    witness = measure(held_yz)
    np.testing.assert_allclose(witness[:3, :3], measure(held_yz, _DRIVES[:3]), atol=5e-13)
    test_cases = [witness[upper], measure(np.r_[held_yz[:3], 0., 0.])[upper]]
    comparison = []
    for count in (3, 4):
        keep = upper[1] < count
        J = jacobian[keep]
        nuisance = J[:, :3]
        residual = J[:, 3:] - nuisance @ np.linalg.lstsq(nuisance, J[:, 3:], rcond=None)[0]
        sv_microvolts = np.linalg.svd(residual*.001*scale, compute_uv=False) * 1e6
        finite = []
        for case in test_cases:
            observed = (case-base_vector)[keep]/scale
            initial = np.linalg.lstsq(nuisance, observed, rcond=None)[0]

            def objective(u):
                return (measure(np.r_[u, 0., 0.])[upper]-base_vector)[keep]/scale-observed

            fit = least_squares(objective, initial, x_scale=(.005, .01, .05),
                                diff_step=1e-3, gtol=1e-14, xtol=1e-12, max_nfev=18)
            if not fit.success:
                raise ValueError("No-shear fit did not converge")
            finite.append(float(np.linalg.norm(fit.fun)*scale*1e6))
        comparison.append(dict(drive_count=count,
                               shear_singular_values_microvolt=sv_microvolts.tolist(),
                               mixed_shear_residual_microvolt=finite[0],
                               no_shear_control_microvolt=finite[1]))
    return dict(tetrahedra=len(cells), pads=len(pads), current_A=_CURRENT_A,
                local_shear_scale=.001, parameters=_PARAMETERS, reciprocity_error=reciprocal_error,
                comparison=comparison)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-refinement", type=int, default=1, choices=(1, 2, 3))
    options = p.parse_args()
    print(json.dumps([run(i) for i in range(1, options.max_refinement+1)],
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
