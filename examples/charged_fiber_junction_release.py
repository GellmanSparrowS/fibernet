# SPDX-License-Identifier: MIT
"""Compare rupture and retention of a junction between charged fiber sections.

Run with python -m examples.charged_fiber_junction_release. Two perpendicular
straight sections can move normally to an ideal grounded plate. They begin at
the onset of opening; the formed fraction is prescribed, not fitted to PCL.
Motion and loading time are nondimensional. This benchmark stops at the next
fiber-fiber contact; it does not infer new adhesion, jet motion or friction.
"""

import json
import math

import numpy as np
from scipy.integrate import solve_ivp

from fibernet.sim._cohesive_junction import BilinearPointJunction
from fibernet.sim._electrostatic_collector import EPS0


_HEIGHT_M = 10e-6
_LINE_CHARGE_C_M = 2e-10
_LENGTH = 12.
_RADIUS = .08
_HEIGHTS = np.array([1., .72])
_FORCE_N = _LINE_CHARGE_C_M**2 / (4 * math.pi * EPS0 * .025)
_ENERGY_J = _HEIGHT_M * _FORCE_N
_MASS = np.array([1., .90])
_STIFFNESS = np.array([1., 1.15])
_DAMPING = np.array([.28, .34])
_RAMP = np.array([.05, .095])
_PAIR = np.array([-1., 1.])
_PAIR_CLEARANCE = _HEIGHTS[0] - _HEIGHTS[1] - 2 * _RADIUS
_PLATE_CLEARANCE = _HEIGHTS[1] - _RADIUS
_START_LOWER_DISPLACEMENT = .2244
_START_NORMAL_SPEED = .2840
_OPENING_AT_PEAK = .018
_OPENING_AT_FAILURE = .055


def _rectangular_integral(distance):
    """Potential integral and its negative height derivative for crossed lines."""
    half = _LENGTH / 2
    diagonal = math.sqrt(2 * half**2 + distance**2)
    angle = math.atan(half**2 / (distance * diagonal))
    integral = 4 * (2 * half * math.asinh(half / math.hypot(half, distance))
                    - distance * angle)
    return integral, 4 * angle


def _field(displacement):
    # Only extend the image field from the feasible side for an ODE trial
    # that brackets contact. Accepted event states retain the exact gaps.
    lower = max(_HEIGHTS[1] - displacement[1], _RADIUS)
    upper = max(_HEIGHTS[0] - displacement[0], lower + 2 * _RADIUS)
    height = np.array([upper, lower])
    separation = 2 * height
    diagonal = np.hypot(_LENGTH, separation)
    self_potential = -np.sum(_LENGTH * np.arcsinh(_LENGTH / separation)
                             - (diagonal - separation))
    downward = 2 * (diagonal / separation - 1)
    direct_potential, direct_force = _rectangular_integral(upper - lower)
    image_potential, image_force = _rectangular_integral(upper + lower)
    # Opposite charges; cross-image terms are repulsive for this sign pair.
    downward -= _PAIR * direct_force + image_force
    return .025 * downward, .025 * (self_potential - direct_potential + image_potential)


def _junction(relative_stiffness):
    peak_N = relative_stiffness * _FORCE_N * _OPENING_AT_PEAK
    return BilinearPointJunction(relative_stiffness * _FORCE_N / _HEIGHT_M, peak_N,
                                 .5 * peak_N * _OPENING_AT_FAILURE * _HEIGHT_M)


def _run(relative_stiffness, formation_fraction, *, method="DOP853", max_step=.04):
    law = _junction(relative_stiffness)
    state = np.array([_START_LOWER_DISPLACEMENT + _PAIR_CLEARANCE,
                      _START_LOWER_DISPLACEMENT,
                      _START_NORMAL_SPEED, _START_NORMAL_SPEED, 0., 0.])
    free_load = _field(state[:2])[0] - _STIFFNESS * state[:2] - _DAMPING * state[2:4]
    # The setup begins when the bare pair no longer needs a compressive reaction.
    start_time = float(-(_PAIR @ (free_load / _MASS)) / (_PAIR @ (_RAMP / _MASS)))
    time = start_time
    maximum = 0.
    opening = True
    broken = False
    supported = False
    impact_loss = 0.
    defect = 0.
    events = []

    def pair_gap(state):
        return _PAIR_CLEARANCE + _PAIR @ state[:2]

    def cohesive(state):
        gap = max(0., pair_gap(state))
        trial_maximum = max(maximum, gap) if opening else maximum
        _, stiffness, stored, spent = law.trial(
            gap * _HEIGHT_M, trial_maximum * _HEIGHT_M,
            formation_fraction=formation_fraction,
        )
        return float(stiffness * gap * _HEIGHT_M / _FORCE_N), float((stored + spent) / _ENERGY_J)

    def energy(state):
        q, v = state[:2], state[2:4]
        return .5 * (_STIFFNESS @ (q*q) + _MASS @ (v*v)) + _field(q)[1]

    initial_energy = energy(state)

    def rhs(t, state):
        q, v = state[:2], state[2:4]
        drive = t * _RAMP
        tension, _ = cohesive(state)
        force = drive - _STIFFNESS * q - _DAMPING * v + _field(q)[0] - _PAIR * tension
        if supported:
            if force[1] < 0.:
                raise RuntimeError("benchmark requires the lower section to remain on the plate")
            force[1] = 0.
        return np.r_[v, force / _MASS, drive @ v, _DAMPING @ (v*v)]

    def plate(t, state):
        return _PLATE_CLEARANCE - state[1]

    def rupture(t, state):
        return pair_gap(state) - _OPENING_AT_FAILURE

    def turning(t, state):
        if t - start_time < .002:
            return 1e-7  # Do not count the zero initial relative normal speed.
        return _PAIR @ state[2:4]

    def recontact(t, state):
        return pair_gap(state)

    for event, direction in ((plate, -1), (rupture, 1), (turning, -1), (recontact, -1)):
        event.terminal, event.direction = True, direction

    for _ in range(7):
        detectors = [] if supported else [plate]
        detectors += [turning] if opening else [recontact]
        if opening and not broken and formation_fraction:
            detectors.append(rupture)
        result = solve_ivp(rhs, (time, 4.5), state, method=method, max_step=max_step,
                           rtol=5e-11, atol=3e-12, events=detectors, dense_output=True)
        if not result.success or result.status != 1:
            raise RuntimeError("expected a finite benchmark event")
        for trial in result.sol(np.linspace(time, result.t[-1], 45)).T:
            if min(plate(0., trial), pair_gap(trial)) < -1e-8:
                raise RuntimeError("accepted contact calculation penetrated")
            sign = 1. if opening else -1.
            if sign * (_PAIR @ trial[2:4]) < -1e-8:
                raise RuntimeError("opening history is not monotone on the event interval")
            defect = max(defect, abs(energy(trial) + cohesive(trial)[1] + impact_loss
                                     + trial[5] - trial[4] - initial_energy))
        if opening:
            maximum = max(maximum, pair_gap(result.y[:, -1]))
        index = next(i for i, times in enumerate(result.t_events) if len(times))
        event = detectors[index]
        time, state = float(result.t[-1]), result.y[:, -1].copy()
        if event is plate:
            supported = True
            impact_loss += .5 * _MASS[1] * state[3]**2
            state[3] = 0.
            if _PAIR @ state[2:4] <= 0.:
                opening = False
            events.append(("plate", time, float(pair_gap(state))))
        elif event is rupture:
            broken = True
            maximum = max(maximum, law.failure_m / _HEIGHT_M)
            events.append(("rupture", time, float(pair_gap(state))))
        elif event is turning:
            opening = False
        elif event is recontact:
            events.append(("recontact", time, float(pair_gap(state))))
            residual_stiffness = law.trial(0., maximum * _HEIGHT_M,
                                           formation_fraction=formation_fraction)[1]
            return {"events": events, "maximum_opening_over_height": float(maximum),
                    "old_junction_retained": bool(residual_stiffness > 0.),
                    "old_junction_secant_N_per_m": float(residual_stiffness),
                    "energy_defect": defect}
    raise RuntimeError("benchmark did not reach fiber recontact")


def run_example():
    """Return three outcomes for the same external drive and fixed charges."""
    return {label: _run(stiffness, fraction)
            for label, stiffness, fraction in (("unbonded", 12., 0.),
                                               ("weak_junction", 12., .1134),
                                               ("strong_junction", 80., .1134))}


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
