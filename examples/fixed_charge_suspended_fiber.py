"""Compare fixed-charge suspension above bare and dielectric-covered ground.

Run from the source tree: python -m examples.fixed_charge_suspended_fiber

A synthetic, initially straight, pinned-end fiber has fixed end separation
and carries fixed charge per reference length. Gravity and collector image
forces load a single bending mode; axial stretching stiffens that mode.
The calculation stops before contact. This is not calibrated PCL or a
full beam simulation. It does not model deposition,
charge transfer, or adhesion.
"""
import json
from functools import lru_cache
from math import pi, sqrt

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim._electrostatic_loads import electrostatic_loads

LENGTH_M = 3e-3
RADIUS_M = 1e-6
CLEARANCE_M = 80e-6
MODULUS_PA = 1e6
DENSITY_KG_M3 = 1100.
REFERENCE_CHARGE_PC_M = 24.0
REFERENCE_CHARGE_C_M = REFERENCE_CHARGE_PC_M * 1e-12
CLEARANCE_UM = CLEARANCE_M * 1e6
AREA_M2 = pi * RADIUS_M**2
INERTIA_M4 = pi * RADIUS_M**4 / 4
WEIGHT_N = DENSITY_KG_M3 * AREA_M2 * LENGTH_M * 9.81
GRAVITY_N = 2 * WEIGHT_N / pi
BEND = MODULUS_PA * INERTIA_M4 * pi**4 / (2 * LENGTH_M**3)
STRETCH = MODULUS_PA * AREA_M2 * pi**4 / (8 * LENGTH_M**3)


def _restoring_force(amplitude_um):
    amplitude = amplitude_um * 1e-6
    return BEND * amplitude + STRETCH * amplitude**3


def _run_case(collector, segments):
    x = np.linspace(0, LENGTH_M, segments + 1)
    mode = np.sin(pi * x / LENGTH_M)
    mode[[0, -1]] = 0.

    @lru_cache(maxsize=128)
    def pull(a_um):
        graph = StructureGraph(dimension=3, tolerance=1e-12)
        z = CLEARANCE_M + RADIUS_M - a_um * 1e-6 * mode
        ids = [graph.add_node([xi, 0., zi], merge=False) for xi, zi in zip(x, z)]
        edges = [graph.add_edge(i, j, radius=RADIUS_M) for i, j in zip(ids, ids[1:])]
        line = electrostatic_loads(
            graph,
            dict.fromkeys(edges, REFERENCE_CHARGE_C_M * LENGTH_M / segments),
            dict.fromkeys(edges, 0),
            length_unit="m",
            grounded_slab=collector,
        )
        rows = {n: k for k, n in enumerate(line.node_ids)}
        return -np.dot(line.forces_N[[rows[n] for n in ids], 2], mode)

    gravity_only_um = brentq(lambda a: _restoring_force(a) - GRAVITY_N, 0., 70.)

    def scale2(a_um):
        return (_restoring_force(a_um) - GRAVITY_N) / pull(a_um)

    # Resolve the first observed turnover on the branch rising from gravity-only.
    knots = np.linspace(gravity_only_um, 72., 9)
    vals = [scale2(k) for k in knots]
    m = int(np.argmax(vals))
    if not (
        0 < m < len(knots) - 1
        and np.all(np.diff(vals[:m + 1]) > 0.)
        and np.all(np.diff(vals[m:]) < 0.)
    ):
        raise RuntimeError("Sampled branch has no single bracketed turnover")
    turn = minimize_scalar(
        lambda a: -scale2(a),
        bounds=(knots[m - 1], knots[m + 1]),
        method="bounded",
        options={"xatol": 5e-4},
    )
    if not turn.success:
        raise RuntimeError("Cannot resolve the suspended branch turnover")
    a_fold = turn.x
    qscale2 = scale2(a_fold)

    def residual(a_um, k2=1.):
        return _restoring_force(a_um) - GRAVITY_N - k2 * pull(a_um)

    def tangent(a_um, k2):
        da = .1
        return (residual(a_um + da, k2) - residual(a_um - da, k2)) / (2e-6 * da)

    if not tangent(a_fold - 1., qscale2) > 0 > tangent(a_fold + 1., qscale2):
        raise RuntimeError("The candidate is not a checked fold")
    gap = None
    if qscale2 > 1.:
        a_stable = brentq(residual, gravity_only_um, a_fold, xtol=5e-4)
        if tangent(a_stable, 1.) <= 0.:
            raise RuntimeError("The candidate equilibrium is not stable within the mode")
        gap = CLEARANCE_UM - a_stable
    return {
        "gravity_only_midspan_gap_um": CLEARANCE_UM - gravity_only_um,
        "turnover_deflection_um": float(a_fold),
        "turnover_charge_pC_per_m": REFERENCE_CHARGE_PC_M * sqrt(qscale2),
        "tracked_stable_gap_at_reference_charge_um": gap,
    }


def run_example():
    """Report the tracked pre-contact branch; null means no stable gap on it at the reference charge."""
    return {
        "reference_charge_pC_per_m": REFERENCE_CHARGE_PC_M,
        "bare": _run_case((0., 1.), 24),
        "dielectric_covered": _run_case((150e-6, 4.), 24),
    }


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))
