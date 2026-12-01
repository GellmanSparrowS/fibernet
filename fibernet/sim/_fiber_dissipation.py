"""Private split flows for fiber-only drag and axial dashpots."""

from math import exp, expm1

import numpy as np


class FiberDissipation:
    """Exact half-step flows at fixed geometry, reversed on the second half."""

    def __init__(self, first, second, rest_length_m, mass_kg, fixed_rows, step_s,
                 drag_rate_per_s, axial_eta_A_N_s):
        if step_s * drag_rate_per_s > .5:
            raise ValueError("fiber drag rate requires a smaller time step")
        self.mass = mass_kg[:-1, None]
        self.drag_decay = exp(-.5 * step_s * drag_rate_per_s)
        self.drag_loss_coefficient = -.5 * expm1(-step_s * drag_rate_per_s)
        self.drag_work = 0.
        self.axial_work = 0.
        self.groups = []
        if not axial_eta_A_N_s:
            return

        # Within each group endpoints are distinct; group order is stable.
        groups = []
        for edge, (i, j) in enumerate(zip(first, second)):
            for occupied, indices in groups:
                if i not in occupied and j not in occupied:
                    occupied.update((i, j))
                    indices.append(edge)
                    break
            else:
                groups.append(({i, j}, [edge]))
        inv_mass = 1. / mass_kg[:-1]
        inv_mass[fixed_rows] = 0.
        for _, group in groups:
            idx = np.asarray(group, dtype=np.intp)
            left, right = first[idx], second[idx]
            inverse_reduced_mass = inv_mass[left] + inv_mass[right]
            mobile = inverse_reduced_mass > 0.
            if not mobile.any():
                continue
            left, right = left[mobile], right[mobile]
            reduced = 1. / inverse_reduced_mass[mobile]
            half_increment = .5 * step_s * (axial_eta_A_N_s / rest_length_m[idx[mobile]]) / reduced
            if np.max(half_increment) > .5:
                raise ValueError("fiber axial viscosity requires a smaller time step")
            impulse_factor = -np.expm1(-half_increment) * reduced
            energy_factor = -.5 * np.expm1(-2. * half_increment) * reduced
            self.groups.append((left, right, inv_mass[left], inv_mass[right],
                                impulse_factor, energy_factor))

    def _drag(self, velocities):
        if self.drag_loss_coefficient:
            fiber = velocities[:-1]
            self.drag_work += self.drag_loss_coefficient * float(np.sum(self.mass * fiber**2))
            fiber *= self.drag_decay

    def apply(self, positions, velocities, *, reverse=False):
        if not reverse:
            self._drag(velocities)
        groups = reversed(self.groups) if reverse else self.groups
        for i, j, inv_i, inv_j, impulse_factor, energy_factor in groups:
            direction = positions[j] - positions[i]
            direction /= np.linalg.norm(direction, axis=1)[:, None]
            extension_rate = np.einsum("ij,ij->i", velocities[j] - velocities[i], direction)
            impulse = (impulse_factor * extension_rate)[:, None] * direction
            velocities[i] += inv_i[:, None] * impulse
            velocities[j] -= inv_j[:, None] * impulse
            self.axial_work += float(np.dot(energy_factor, extension_rate**2))
        if reverse:
            self._drag(velocities)
