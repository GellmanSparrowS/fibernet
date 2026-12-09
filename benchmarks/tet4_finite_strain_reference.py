# SPDX-License-Identifier: MIT
"""Bounded finite-strain comparison for the looped solid scaffold.

Run from a checkout with FiberNet installed. This benchmark uses only its
core NumPy/SciPy dependencies. It is not a new library solver.
"""

import argparse
from dataclasses import replace
from math import fsum, log
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from fibernet.examples import tet4_mechanoelectric_looped_network as fixture


def _operators(points, cells, young_modulus, poisson_ratio):
    mu = young_modulus / (2 * (1 + poisson_ratio))
    lam = 2 * mu * poisson_ratio / (1 - 2 * poisson_ratio)
    coordinates = points[cells]
    edges = coordinates[:, 1:] - coordinates[:, :1]
    volume = abs(np.linalg.det(edges)) / 6
    gradients = np.linalg.inv(edges).swapaxes(-2, -1)
    gradients = np.concatenate((-gradients.sum(axis=1, keepdims=True), gradients), axis=1)
    indices = (3 * cells[..., None] + np.arange(3)).reshape(-1, 12)
    rows = np.broadcast_to(indices[:, :, None], (len(cells), 12, 12)).ravel()
    columns = np.broadcast_to(indices[:, None, :], (len(cells), 12, 12)).ravel()
    gram = np.einsum("eaj,ebj->eab", gradients, gradients)
    diagonal = mu * gram[:, :, None, :, None] * np.eye(3)[None, None, :, None, :]

    def state(displacement):
        F = np.eye(3) + np.einsum("eai,eaj->eij", displacement.reshape(-1, 3)[cells], gradients)
        J = np.linalg.det(F)
        if not np.all(J > 0):
            return None
        log_J = np.log(J)
        energy_density = (
            .5 * mu * (np.sum(F**2, axis=(1, 2)) - 3 - 2 * log_J)
            + .5 * lam * log_J**2
        )
        inverse_transpose = np.linalg.inv(F).swapaxes(-2, -1)
        stress = mu * F + (lam * log_J - mu)[:, None, None] * inverse_transpose
        local_force = volume[:, None, None] * np.einsum("eij,eaj->eai", stress, gradients)
        force = np.bincount(indices.ravel(), weights=local_force.ravel(), minlength=points.size)
        return fsum(volume * energy_density), force, inverse_transpose, log_J, float(J.min())

    def tangent(inverse_transpose, log_J):
        q = np.einsum("eij,eaj->eai", inverse_transpose, gradients)
        products = np.einsum("eai,ebk->eaibk", q, q)
        local = diagonal + lam * products + (
            (mu - lam * log_J)[:, None, None, None, None] * products.swapaxes(1, 3)
        )
        values = (volume[:, None, None, None, None] * local).ravel()
        return csr_matrix((values, (rows, columns)), shape=(points.size, points.size))

    return state, tangent


def _compare_resistance(points_mm, cells, displacement, linear, final):
    """Re-solve DC on the same mesh IDs, changing only the coordinates."""
    mesh = fixture._bundle(points_mm, cells, "uniform")
    right, _, _, electrodes, _ = fixture._fixture(mesh)
    conductivity = dict.fromkeys(mesh.materials, 1.)
    reference_edges = points_mm[cells[:, 1:]] - points_mm[cells[:, :1]]
    reference_volume = np.linalg.det(reference_edges)

    def resistance(motion_m):
        xyz = points_mm + 1e3 * motion_m.reshape(-1, 3)
        current_edges = xyz[cells[:, 1:]] - xyz[cells[:, :1]]
        relative_volume = np.linalg.det(current_edges) / reference_volume
        if not np.all(np.isfinite(relative_volume) & (relative_volume > 0)):
            raise ValueError("DC geometry inverted or collapsed an element")
        result = fixture.solve_dc_tet4(
            replace(mesh, points=xyz), conductivity_S_per_m_by_material=conductivity,
            electrode_voltage_V_by_id=electrodes, solver="cg",
        )
        current = fsum(result.electrode_current_into_solid_A[right])
        if not current > 0:
            raise ValueError("Expected positive current at the high electrode")
        return fixture.VOLTAGE_V / current

    strain = final["strain"]
    matched_strain = strain * final["reaction_N"] / final["linear_reaction_N"]
    rest = resistance(np.zeros_like(displacement))
    return dict(
        reference_resistance_ohm=rest,
        linear_reaction_matched_strain=matched_strain,
        finite_log_resistance_ratio=log(resistance(displacement) / rest),
        linear_stroke_matched_log_resistance_ratio=log(resistance(strain * linear) / rest),
        linear_reaction_matched_log_resistance_ratio=log(resistance(matched_strain * linear) / rest),
    )


def _run(refinement, *, compression=False, electrical=False):
    points_mm, cells = fixture._lattice(refinement=refinement)
    points = points_mm * 1e-3
    state, tangent = _operators(points, cells, 1e9, .3)
    x = points[:, 0]
    span = float(np.ptp(x))
    left, right = x == x.min(), x == x.max()
    fixed = np.flatnonzero(np.repeat(left | right, 3))
    free = np.setdiff1d(np.arange(points.size), fixed)
    pull = 3 * np.flatnonzero(right)
    u = np.zeros(points.size)
    zero = state(u)
    K0 = tangent(zero[2], zero[3])
    reference = np.zeros_like(u)
    reference[pull] = span
    reference[free] = spsolve(K0[free][:, free].tocsc(), -(K0 @ reference)[free])
    linear_force_per_strain = fsum((K0 @ reference)[pull])

    results = []
    work = previous_force = previous_stroke = 0.
    direction_sign = -1 if compression else 1
    for strain in direction_sign * np.linspace(.005, .08, 16):
        stroke = float(span * strain)
        u[pull] = stroke
        for iteration in range(16):
            evaluated = state(u)
            if evaluated is None:
                raise ValueError("Initial Newton state inverted an element")
            energy, force, inverse_transpose, log_J, min_J = evaluated
            if np.max(abs(force[free])) <= 1e-11 * max(1., fsum(abs(force[fixed]))):
                break
            matrix = tangent(inverse_transpose, log_J)
            increment = spsolve(matrix[free][:, free].tocsc(), -force[free])
            slope = float(force[free] @ increment)
            if not slope < 0:
                raise ValueError("Newton increment is not an energy descent direction")
            for cut in range(10):
                scale = .5**cut
                trial = u.copy()
                trial[free] += scale * increment
                new = state(trial)
                if new is not None and new[0] <= energy + .001 * scale * slope + 1e-14:
                    u = trial
                    break
            else:
                raise ValueError("No non-inverting energy descent step")
        else:
            raise ValueError("Free force did not converge")
        reaction = fsum(force[pull])
        force_scale = abs(reaction)
        nodal_force = force.reshape(-1, 3)
        current_points = points + u.reshape(-1, 3)
        np.testing.assert_allclose(nodal_force.sum(axis=0), 0., atol=1e-8 * force_scale)
        np.testing.assert_allclose(np.cross(current_points, nodal_force).sum(axis=0), 0.,
                                   atol=1e-8 * force_scale * span)
        work += .5 * (reaction + previous_force) * (stroke - previous_stroke)
        previous_force, previous_stroke = reaction, stroke
        results.append(dict(strain=float(strain), reaction_N=reaction,
                            linear_reaction_N=linear_force_per_strain * strain,
                            minimum_volume_ratio=min_J, strain_energy_J=energy,
                            newton_iterations=iteration))

    error = abs(work / energy - 1)
    if error > .0015:
        raise ValueError("Integrated grip work does not match strain energy")
    # Independent directional check on the assembled tangent at the final state.
    direction = np.sin(.37 * np.arange(points.size))
    direction[fixed] = 0
    epsilon = 1e-8
    plus, minus = state(u + epsilon * direction), state(u - epsilon * direction)
    if plus is None or minus is None:
        raise ValueError("The tangent check inverted an element")
    actual = (plus[1] - minus[1]) / (2 * epsilon)
    expected = tangent(inverse_transpose, log_J) @ direction
    tangent_error = float(np.max(abs(actual - expected)) / np.max(abs(expected)))
    if tangent_error > 2e-7:
        raise ValueError("Assembled tangent differs from the force derivative")
    result = dict(tetrahedra=len(cells), work_relative_error=error,
                  tangent_relative_error=tangent_error, states=results)
    if electrical:
        result["electrical"] = _compare_resistance(points_mm, cells, u, reference, results[-1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", action="store_true", help="use 8,448 instead of 1,056 tetrahedra")
    parser.add_argument("--electrical", action="store_true",
                        help="compare resistance at equal stroke and equal axial reaction in tension and compression")
    args = parser.parse_args()
    refinement = 2 if args.refined else 1
    if args.electrical:
        result = {
            "tension": _run(refinement, electrical=True),
            "compression": _run(refinement, compression=True, electrical=True),
        }
    else:
        result = _run(refinement)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
