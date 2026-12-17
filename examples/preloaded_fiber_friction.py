# SPDX-License-Identifier: MIT
"""Compare sticking and slip on a preloaded panel of crossed beams.

Run from a source checkout: python -m examples.preloaded_fiber_friction
Linear beam compliance and nominated contact points are fixed. Forces use
nN and displacements use µm in the contact calculation. This example does
not detect impacts, move contact points, or update the normal preload.
"""
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import nnls
from scipy.sparse.linalg import splu

from fibernet import StructureGraph
from fibernet.ml.beam_frame_fem import BeamFrameFEM


def _fixture():
    xyz, spans, fixed = [], [], []
    fiber_radius_um = 0.75

    def add_beam(points):
        start = len(xyz)
        xyz.extend(points)
        stop = len(xyz) - 1
        spans.extend((i, i + 1) for i in range(start, stop))
        fixed.extend((start, stop))
        return start

    crossings = np.arange(-3, 4) * 20.0
    top = add_beam([(x, 0.08*x, 2.0) for x in np.r_[-85.0, crossings, 85.0]])
    pairs = []
    for k, x in enumerate(crossings, start=1):
        y = 0.08 * x
        lower = add_beam([(x - 2.5, y - 30., 0.), (x, y, 0.), (x + 2.5, y + 30., 0.)])
        pairs.append((top+k, lower+1))

    ids = [2**54 + 97 + 13*i for i in range(len(xyz))]
    graph = StructureGraph.from_dict({
        "dimension": 3,
        "nodes": [dict(id=i, position=p) for i, p in zip(ids, xyz)],
        "edges": [dict(id=2**54 + 119 + 17*k, node_i=ids[i], node_j=ids[j], radius=fiber_radius_um)
                  for k, (i, j) in enumerate(spans)],
    })
    order = {n: i for i, n in enumerate(graph.nodes)}
    positions = np.asarray([node.position for node in graph.nodes.values()]) * 1e-6
    edges = np.array([(order[e.node_i], order[e.node_j]) for e in graph.edges.values()]).T
    radii = np.asarray([edge.radius for edge in graph.edges.values()]) * 1e-6
    fixed_rows = [order[ids[i]] for i in fixed]
    row = [order[ids[top+i]] for i in range(1, 8)]
    normal = np.zeros((len(pairs), len(ids), 3))
    for k, (u, v) in enumerate(pairs):
        normal[k, [order[ids[u]], order[ids[v]]], 2] = [1., -1.]
    beam = BeamFrameFEM(25e6, .33)

    # All unit contact loads use the same material, geometry and zero clamps.
    ndofs = 6 * len(positions)
    stiffness = beam._assemble_3d_physical_stiffness(
        edges, positions, radii, None, np.arange(len(radii)), ndofs,
    )
    fixed_dofs = (6*np.asarray(fixed_rows)[:, None] + np.arange(6)).ravel()
    free = np.setdiff1d(np.arange(ndofs), fixed_dofs)
    factor = splu(stiffness[np.ix_(free, free)].tocsc())

    def displacement(force):
        rhs = np.zeros((len(positions), 6))
        rhs[:, :3] = force * 1e-9
        flat = np.zeros(ndofs)
        flat[free] = factor.solve(rhs.ravel()[free])
        return flat.reshape(-1, 6)[:, :3] * 1e6

    preload = np.zeros_like(positions)
    preload[np.asarray(row)[[0, 4, 6]], 2] = [-.75, -.35, -.60]
    maps = np.stack([displacement(b) for b in normal])
    compliance = np.einsum("ijk,ljk->il", normal, maps)
    center_distance = np.einsum("ijk,jk->i", normal, positions) * 1e6
    free_gap = center_distance - 2*fiber_radius_um
    free_gap += np.einsum("ijk,jk->i", normal, displacement(preload))
    lower = np.linalg.cholesky(compliance)
    reactions, _ = nnls(lower.T, np.linalg.solve(lower, -free_gap))
    gap = free_gap + compliance @ reactions
    if np.min(gap) < -1e-10 or np.max(np.abs(gap*reactions)) > 1e-10:
        raise RuntimeError("Normal preload does not satisfy contact equilibrium.")
    active = reactions > 1e-9
    directions = np.stack([np.roll(normal[active], i, axis=2) for i in (1, 2)], axis=1)
    directions = directions.reshape(-1, len(ids), 3)
    maps = np.stack([displacement(q) for q in directions])
    if np.max(np.abs(np.einsum("ijk,ljk->il", normal, maps))) > 1e-10:
        raise RuntimeError("Fixture no longer decouples normal from tangent.")
    force_a, force_b = np.zeros_like(positions), np.zeros_like(positions)
    force_a[row[2], 1] = .21
    force_b[row[3], :2] = [.35, -.19]
    return reactions[active], directions, maps, (force_a, force_b), (
        displacement(force_a), displacement(force_b),
    )


def _contact_residual(operator, rhs, traction, cap, diagonal):
    slip = rhs - operator @ traction
    trial = (traction + slip / diagonal).reshape(-1, 2)
    lengths = np.linalg.norm(trial, axis=1)
    factors = np.minimum(1.0, cap / np.maximum(1e-100, lengths))
    projected = (trial * factors[:, None]).ravel()
    residual = ((projected - traction) * diagonal).reshape(-1, 2)
    return np.max(np.linalg.norm(residual, axis=1))


def _project_tractions(operator, rhs, traction, cap, lipschitz):
    diagonal = np.repeat(np.diag(operator).reshape(-1, 2).mean(axis=1), 2)
    for _ in range(700):
        trial = (traction - (operator @ traction - rhs) / lipschitz).reshape(-1, 2)
        lengths = np.linalg.norm(trial, axis=1)
        scaled = trial * np.minimum(1.0, cap / np.maximum(1e-100, lengths))[:, None]
        update = scaled.ravel()
        error = np.linalg.norm(update-traction, np.inf)
        traction = update
        if error < 1e-13:
            if _contact_residual(operator, rhs, traction, cap, diagonal) <= 1e-11:
                return traction
            break
    return _project_scaled_tractions(operator, rhs, traction, cap)


def _project_scaled_tractions(operator, rhs, traction, cap):
    """Retry with per-disk scaling, then bounded momentum if needed."""
    diagonal = np.repeat(np.diag(operator).reshape(-1, 2).mean(axis=1), 2)
    scale = np.sqrt(diagonal)
    scaled_operator = operator / scale[:, None] / scale[None, :]
    scaled_rhs = rhs / scale
    scaled_cap = cap * scale[::2]
    eigenvalues = np.linalg.eigvalsh(scaled_operator)
    lipschitz = eigenvalues[-1]

    def project(trial):
        blocks = trial.reshape(-1, 2)
        lengths = np.linalg.norm(blocks, axis=1)
        factors = np.minimum(1.0, scaled_cap / np.maximum(1e-100, lengths))
        return (blocks * factors[:, None]).ravel()

    x = scale * traction
    for _ in range(700):
        x = project(x - (scaled_operator @ x - scaled_rhs) / lipschitz)
        # Check the block projected residual in original displacement units.
        physical = x / scale
        if _contact_residual(operator, rhs, physical, cap, diagonal) <= 1e-11:
            return physical

    # Preserve the plain scaled solve before trying acceleration. Some
    # contact configurations converge with a plain step but not momentum.
    if 0.0 < eigenvalues[0] < lipschitz:
        ratio = np.sqrt(eigenvalues[0] / lipschitz)
        momentum = (1.0 - ratio) / (1.0 + ratio)
        trial = x
        for _ in range(700):
            update = project(trial - (scaled_operator @ trial - scaled_rhs) / lipschitz)
            physical = update / scale
            if _contact_residual(operator, rhs, physical, cap, diagonal) <= 1e-11:
                return physical
            trial = update + momentum * (update - x)
            x = update
    raise RuntimeError("Tangential solve did not converge.")


def _cycle(fixture, coefficient, amplitude):
    normal, basis, response, (fa, fb), (ua, ub) = fixture
    stiffness = .45
    operator = np.einsum("ijk,ljk->il", basis, response) + np.eye(len(basis))/stiffness
    lipschitz = np.linalg.eigvalsh(operator)[-1]
    tangent_factor = cho_factor(operator)
    cap = coefficient * normal
    slip = np.zeros(len(basis))
    traction = slip.copy()
    previous_load = np.zeros_like(fa)
    previous_displacement = previous_load.copy()
    work = dissipation = defect = 0.
    path = [(0., 0.), (1., 0.), (1., 1.), (0., 1.), (0., 0.)]
    for start, end in zip(path, path[1:]):
        for a, b in amplitude*np.linspace(start, end, 193)[1:]:
            free = a*ua + b*ub
            load = a*fa + b*fb
            rhs = np.einsum("ijk,jk->i", basis, free) - slip
            if coefficient == 0.0:
                # Zero-radius force disks contain only zero.
                traction.fill(0.)
            else:
                unconstrained = cho_solve(tangent_factor, rhs, check_finite=False)
                if np.all(np.linalg.norm(unconstrained.reshape(-1, 2), axis=1) <= cap):
                    traction = unconstrained
                else:
                    traction = _project_tractions(
                        operator, rhs, traction, cap, lipschitz
                    )
            increment = rhs - operator @ traction
            slip += increment
            loss = float(traction @ increment)
            expected = float(cap @ np.linalg.norm(increment.reshape(-1, 2), axis=1))
            if abs(loss - expected) > 3e-11:
                raise RuntimeError("Traction violates the slip work check.")
            dissipation += expected
            displacement = free - np.einsum("i,ijk->jk", traction, response)
            balance = load - np.einsum("i,ijk->jk", traction, basis)
            energy = .5 * (np.sum(balance*displacement) + (traction @ traction)/stiffness)
            work += .5 * np.sum((load+previous_load)*(displacement-previous_displacement))
            defect = max(defect, abs(work-energy-dissipation))
            previous_load, previous_displacement = load, displacement
    return dict(
        actuator_work_nN_um=float(work),
        stored_energy_nN_um=float(energy),
        slip_dissipation_nN_um=float(dissipation),
        max_energy_residual_nN_um=float(defect),
    )


def run_example():
    fixture = _fixture()
    return {
        "active_contacts": int(len(fixture[0])),
        "zero_friction": _cycle(fixture, 0., 1.),
        "sticking": _cycle(fixture, .35, .008),
        "sliding": _cycle(fixture, .35, 1.),
    }


if __name__ == "__main__":
    print(json.dumps(run_example(), indent=2, allow_nan=False))


