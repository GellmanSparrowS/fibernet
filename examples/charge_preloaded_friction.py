"""Compare fixed and updated friction capacity in a connected 3D fixture.

Run: python -m examples.charge_preloaded_friction

A fixed-charge load preloads three unilateral point stops. Only the middle
stop has friction. Each load case starts from the same relaxed tangential
reference, then takes one quasistatic increment. This synthetic example is
not a general friction solver, a deposition trajectory, or an adhesion law.
"""

import argparse
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares, nnls

from examples.electrostatic_contact_feedback import _fixture
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim.electrostatics import (
    GroundedPlanarCollector,
    evaluate_electrostatic_loads,
)


def _loads(subdivisions):
    graph, xyz, edges, radii, charges, parents, ids, fixed, free, stops = _fixture(
        subdivisions, 1
    )
    result = BeamFrameFEM(230e6, 0.3).solve_3d(
        edges, xyz, radii, forces=np.zeros_like(xyz), fixed_nodes=fixed, damping=0.0
    )
    factor = cho_factor(result["K"][free, :][:, free].toarray())
    normal = (stops[:, None] == free[None, :]).astype(float)
    tangent = (np.array([stops[1] - 2, stops[1] - 1])[:, None] == free[None, :]).astype(
        float
    )
    outside_y = (free == stops[0] - 1).astype(float)
    field = evaluate_electrostatic_loads(
        graph, charges, parents, length_unit="m", collector=GroundedPlanarCollector()
    )
    lookup = {key: j for j, key in enumerate(field.node_ids)}
    force = np.zeros((len(ids), 6))
    force[:, :3] = field.forces_N[[lookup[i] for i in ids]]

    # Reduced coordinates use micrometers and nanonewtons.
    u0 = 1e6 * cho_solve(factor, force.ravel()[free])
    normal_response = 1e-3 * cho_solve(factor, normal.T)
    tangent_response = 1e-3 * cho_solve(factor, tangent.T)
    drive_response = 1e-3 * cho_solve(factor, np.column_stack([outside_y, tangent[0]]))
    return u0, normal, tangent, normal_response, tangent_response, drive_response


def run_example(subdivisions=16):
    """Return a same-preload comparison with changed force directions in SI."""
    if subdivisions not in (8, 16, 32):
        raise ValueError("subdivisions must be 8, 16, or 32")
    u0, normal, tangent, Yn, Yt, drive_response = _loads(subdivisions)
    clearance = np.array([0.095, 0.84, 0.14])
    coeff = 0.30
    elastic_tangent = 20.0
    Cn = normal @ Yn
    lower = np.linalg.cholesky(Cn)
    preload, _ = nnls(lower.T, np.linalg.solve(lower, -clearance - normal @ u0))
    reference = tangent @ (u0 + Yn @ preload)
    pinv = 1.0 / np.diag(Cn)

    def case(drive, friction):
        free = u0 + drive_response @ drive

        def fields(x):
            r, t = x[:3], x[3:]
            u = free + Yn @ r - Yt @ t
            return clearance + normal @ u, tangent @ u - reference - t / elastic_tangent

        def residual(x):
            r, t = x[:3], x[3:]
            gap, slip = fields(x)
            scaled = pinv * gap
            # Zero for nonnegative complementary normal reactions and gaps.
            comp = np.hypot(r, scaled) - r - scaled
            trial = t + elastic_tangent * slip
            cap = friction * max(r[1], 0.0)
            projected = trial * min(1.0, cap / max(np.linalg.norm(trial), 1e-90))
            return np.r_[comp, t - projected]

        answer = least_squares(
            residual,
            np.r_[preload, [0.0, 0.0]],
            xtol=1e-13,
            ftol=1e-13,
            gtol=1e-13,
            max_nfev=128,
        )
        defect = float(np.max(np.abs(residual(answer.x))))
        if not answer.success or defect > 1e-8:
            raise RuntimeError(
                "Normal and tangential contact did not reach equilibrium"
            )
        r, t = answer.x[:3], answer.x[3:]
        gap, slip = fields(answer.x)
        if r[1] < 1e-8:
            status = "open"
        elif friction == 0:
            status = "frictionless"
        elif np.linalg.norm(slip) < 1e-8:
            status = "stick"
        else:
            status = "slide"
        work = float(t @ slip)
        return {
            "drive_N": (1e-9 * np.asarray(drive)).tolist(),
            "normal_reaction_N": float(max(0.0, r[1])) * 1e-9,
            "gap_m": float(max(0.0, gap[1])) * 1e-6,
            "traction_N": float(np.linalg.norm(t)) * 1e-9,
            "slip_work_J": work * 1e-15,
            "contact_residual_N": defect * 1e-9,
            "state": status,
        }

    return {
        "subdivisions": subdivisions,
        "drive_ports": ["outer_stop_positive_y", "middle_stop_positive_x"],
        "reference_friction_cap_N": float(coeff * preload[1]) * 1e-9,
        "small_load": case([0.25, 0.25], coeff),
        "opening_load": case([6.9, 2.0], coeff),
        "reversed_load": case([-6.9, 2.0], coeff),
        "frictionless_control": case([-6.9, 2.0], 0.0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subdivisions", type=int, choices=(8, 16, 32), default=16)
    args = parser.parse_args()
    print(json.dumps(run_example(args.subdivisions), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
