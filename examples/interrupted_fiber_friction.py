"""Resolve a known unloading pulse before advancing friction history.

Run from a source checkout with python -m examples.interrupted_fiber_friction.
The synthetic example prescribes normal reactions on a fixed 3D frame. It
compares sampling at the endpoints and midpoint with stepping at known load
changes. It does not detect separation from moving geometry.
"""
import json

import numpy as np

from examples.preloaded_fiber_friction import _fixture, _project_tractions


def _replay(operator, cap, knots, steps):
    lipschitz = float(np.linalg.eigvalsh(operator)[-1])
    preload = np.zeros(2 * len(cap))
    preload[:2] = cap[0] * np.array([.35, -.22])
    translation = np.zeros_like(preload)
    translation[:2] = cap[0] * np.array([-.42, .41])
    a, b, c, d = knots
    drive0 = operator @ preload
    traction = preload.copy()
    slip = np.zeros_like(traction)
    drive_previous = drive0.copy()
    external_work = loss = 0.
    initial_energy = .5 * preload @ operator @ preload
    min_normal_fraction = 1.
    for phase in steps:
        # A's prescribed normal unloads, stays zero during tangential
        # transport, and reloads while the tangential drive stays fixed.
        normal_fraction = float(np.interp(phase, [0., a, b, c, d, 1.],
                                          [1., 1., 0., 0., 1., 1.]))
        min_normal_fraction = min(min_normal_fraction, normal_fraction)
        limit = cap.copy()
        limit[0] *= normal_fraction
        travel = float(np.clip((phase-b)/(c-b), 0., 1.))
        drive = drive0 + operator @ (travel * translation)
        updated = _project_tractions(operator, drive-slip, traction, limit, lipschitz)
        slip_next = drive - operator @ updated
        average = .5 * (traction + updated)
        step_loss = float(average @ (slip_next-slip))
        if step_loss < -1e-11:
            raise RuntimeError("Negative incremental friction work in the replay.")
        loss += step_loss
        external_work += float(average @ (drive-drive_previous))
        traction, slip, drive_previous = updated, slip_next, drive
    stored_change = .5 * traction @ operator @ traction - initial_energy
    # This identity checks bookkeeping for the sampled path, not whether
    # the steps resolved every load event.
    return {"minimum_sampled_normal_fraction": min_normal_fraction,
            "final_contact_traction": traction[:2].tolist(),
            "tangential_loss": float(loss),
            "discrete_work_identity_residual": float(external_work-stored_change-loss)}


def run_example():
    normal, directions, maps, _, _ = _fixture()
    operator = np.einsum("ijk,ljk->il", directions, maps) + np.eye(len(directions))/.45
    cap = .5 * normal
    knots = (.09375, .15625, .21875, .28125)
    coarse = [0., .5, 1.]
    aligned = sorted(set(coarse + list(knots)))
    fine = sorted(set(coarse + [float(s) for a, b in zip(knots[:-1], knots[1:])
                                for s in np.linspace(a, b, 65)]))
    return {name: _replay(operator, cap, knots, steps)
            for name, steps in (("coarse", coarse), ("aligned", aligned), ("fine", fine))}


if __name__ == "__main__":
    print(json.dumps(run_example(), sort_keys=True))
