"""Compare frozen and updated electrostatic loads near a 3D contact threshold.

Run from a source checkout: python -m examples.electrostatic_contact_feedback

Three beams joined by four oblique ties sit near frictionless point stops above an ideal
ground plane. Updating geometry changes the electric loads, not the material
charges or the reference beam stiffness. Parameters are synthetic. This is a
static contact example, not an adhesion or deposition model.
"""

import argparse
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import nnls

from fibernet.core.structure_graph import StructureGraph
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim.electrostatics import (
    GroundedPlanarCollector,
    evaluate_electrostatic_loads,
)


_SPAN_M = 180e-6
_FORCE_RESIDUAL_TOL_N = 3e-14


def _fixture(n, polarity):
    off = np.array([-30.0, 0.0, 32.0])
    height = np.array([13.0, 18.0, 15.0])
    phi = np.array([-0.06, 0.018, 0.08])
    s = np.linspace(-90, 90, n + 1)
    coords = (
        np.vstack(
            [
                np.column_stack([s, v + sign * s, h + 0.7 * np.cos(np.pi * s / 180)])
                for v, h, sign in zip(off, height, phi)
            ]
        )
        * 1e-6
    )
    g = StructureGraph(dimension=3, tolerance=1e-12)
    ids = [g.add_node(p, merge=False) for p in coords]
    elems = []
    rads = []
    ch = {}
    fib = {}
    for line, total in enumerate([0.16e-12, polarity * 0.12e-12, 0.09e-12]):
        for j in range(n):
            a = line * (n + 1) + j
            b = a + 1
            eid = g.add_edge(ids[a], ids[b], radius=1.4e-6)
            elems.append((a, b))
            rads.append(1.4e-6)
            ch[eid] = total / n
            fib[eid] = line
    for k, (line, ja, jb) in enumerate(
        [
            (0, n // 4, n // 2),
            (1, n // 2, 3 * n // 4),
            (0, 3 * n // 4, 3 * n // 4),
            (1, n // 4, n // 4),
        ]
    ):
        a = line * (n + 1) + ja
        b = (line + 1) * (n + 1) + jb
        eid = g.add_edge(ids[a], ids[b], radius=0.85e-6)
        elems.append((a, b))
        rads.append(0.85e-6)
        ch[eid] = 0.0
        fib[eid] = 3 + k
    fixed = [i * (n + 1) + j for i in range(3) for j in (0, n)]
    zidx = np.array([(i * (n + 1) + n // 2) * 6 + 2 for i in range(3)])
    free = np.setdiff1d(
        np.arange(6 * len(coords)), np.ravel([6 * i + np.arange(6) for i in fixed])
    )
    return g, coords, np.array(elems).T, np.array(rads), ch, fib, ids, fixed, free, zidx



def _normal_reactions(compliance, free_gap):
    """Solve fixed, independent normal stops with a positive-definite compliance."""
    if not np.isfinite(free_gap).all() or not np.isfinite(compliance).all():
        raise RuntimeError("The normal-contact inputs are not finite")
    if not np.any(free_gap < 0.0):
        return np.zeros_like(free_gap)
    # The dual minimizes 0.5 * r.T @ compliance @ r + free_gap.T @ r, r >= 0.
    # Factor once and solve as NNLS. Both gap and reaction remain in SI.
    factor = cholesky(compliance, lower=True)
    target = solve_triangular(factor, -free_gap, lower=True)
    # NNLS has machine-scale stopping rules. Scale the unknown to avoid treating
    # ordinary small SI reactions as a zero-gradient solution.
    target_scale = np.max(np.abs(target))
    matrix_scale = np.max(np.abs(factor))
    if not np.isfinite(target_scale) or target_scale == 0.0:
        raise RuntimeError("The normal-contact target is outside the supported scale")
    reactions, _ = nnls(
        factor.T / matrix_scale, target / target_scale, maxiter=5 * free_gap.size
    )
    def balanced(candidate):
        # Measure round-off row by row. A well-scaled contact elsewhere
        # must not hide penetration at a weak, independent stop.
        with np.errstate(over="ignore", invalid="ignore"):
            gap = free_gap + compliance @ candidate
            eps = 256 * np.finfo(float).eps
            tol = eps * np.abs(free_gap) + (eps * np.abs(compliance)) @ candidate
        return (
            np.isfinite(candidate).all()
            and np.isfinite(gap).all()
            and np.isfinite(tol).all()
            and np.all(candidate >= 0.0)
            and np.all(gap >= -tol)
            and np.all((candidate == 0.0) | (np.abs(gap) <= tol))
        )

    with np.errstate(over="ignore", invalid="ignore"):
        reactions *= target_scale / matrix_scale
    if balanced(reactions):
        return reactions

    # NNLS residuals are found in transformed coordinates. If the positive
    # support is right, solve once on those physical rows before rejecting.
    if np.isfinite(reactions).all() and np.all(reactions >= 0.0):
        active = np.flatnonzero(reactions > 0.0)
        if active.size:
            polished = np.zeros_like(reactions)
            try:
                with np.errstate(over="ignore", invalid="ignore"):
                    polished[active] = np.linalg.solve(
                        compliance[np.ix_(active, active)], -free_gap[active]
                    )
            except np.linalg.LinAlgError as exc:
                raise RuntimeError("The normal-contact balance did not close") from exc
            if np.all(polished[active] > 0.0) and balanced(polished):
                return polished
    raise RuntimeError("The normal-contact balance did not close")


def _solve_case(subdivisions, middle_clearance_um, polarity, charge_scale=1.0):
    graph, coords, edges, radii, charges, parent, node_ids, fixed, free, stops = (
        _fixture(subdivisions, polarity)
    )
    referenced = BeamFrameFEM(230e6, 0.3).solve_3d(
        edges,
        coords,
        radii,
        forces=np.zeros_like(coords),
        fixed_nodes=fixed,
        damping=0.0,
    )
    stiffness = referenced["K"][free, :][:, free].toarray()
    factor = cho_factor(stiffness)
    selector = (stops[:, None] == free[None, :]).astype(float)
    compliance_columns = cho_solve(factor, selector.T)
    compliance = selector @ compliance_columns
    clearance = np.array([0.095, middle_clearance_um, 0.14]) * 1e-6
    collector = GroundedPlanarCollector()
    charges = {edge: charge_scale * value for edge, value in charges.items()}

    def loads(u):
        full = np.zeros((len(node_ids), 6))
        full.ravel()[free] = u
        shifted = StructureGraph(dimension=3, tolerance=1e-12)
        mapped = [shifted.add_node(x, merge=False) for x in coords + full[:, :3]]
        mapped_edges = [
            shifted.add_edge(mapped[a], mapped[b], radius=radius)
            for (a, b), radius in zip(edges.T, radii)
        ]
        if mapped != node_ids or mapped_edges != list(graph.edges):
            raise RuntimeError("Geometry update changed the graph identifiers")
        result = evaluate_electrostatic_loads(
            shifted, charges, parent, length_unit="m", collector=collector
        )
        rows = {node: i for i, node in enumerate(result.node_ids)}
        force = np.zeros_like(full)
        force[:, :3] = result.forces_N[[rows[node] for node in node_ids]]
        return force.ravel()[free]

    def contact(force):
        unrestrained = cho_solve(factor, force)
        free_gap = clearance + selector @ unrestrained
        reactions = _normal_reactions(compliance, free_gap)
        return (
            unrestrained + compliance_columns @ reactions,
            reactions,
            free_gap + compliance @ reactions,
        )

    u = np.zeros(free.size)
    frozen = contact(loads(u))
    for iteration in range(1, 21):
        updated, reaction, gap = contact(loads(u))
        error = np.zeros((len(node_ids), 6))
        error.ravel()[free] = updated - u
        u = updated
        translation_error = np.max(np.abs(error[:, :3]))
        rotation_error = _SPAN_M * np.max(np.abs(error[:, 3:]))
        if max(translation_error, rotation_error) < 1e-12:
            force = loads(u)
            residual = stiffness @ u - force - selector.T @ reaction
            # Generalized residual entries have different units for forces and moments.
            force_error = float(np.max(np.abs(residual[free % 6 < 3])))
            moment_error = float(np.max(np.abs(residual[free % 6 >= 3])))
            if not (
                force_error <= _FORCE_RESIDUAL_TOL_N
                and moment_error <= _SPAN_M * _FORCE_RESIDUAL_TOL_N
            ):
                raise RuntimeError("The force and moment balance did not close")
            break
    else:
        raise RuntimeError("The electrostatic geometry update did not converge")
    return {
        "edges": len(charges),
        "initial_middle_clearance_m": float(clearance[1]),
        "iterations": iteration,
        "force_residual_N": force_error,
        "moment_residual_Nm": moment_error,
        "frozen": _outputs(frozen[1], frozen[2]),
        "updated": _outputs(reaction, gap),
    }


def _outputs(reaction, gap):
    return {
        "reaction_N": np.maximum(reaction, 0.0).tolist(),
        "gap_m": np.maximum(gap, 0.0).tolist(),
    }


def run_example(subdivisions=16):
    """Return matched electrostatic contact controls in SI units."""
    if subdivisions not in (8, 16, 32):
        raise ValueError("subdivisions must be 8, 16, or 32")
    return {
        "subdivisions": subdivisions,
        "near_threshold": _solve_case(subdivisions, 0.87, 1),
        "above_threshold": _solve_case(subdivisions, 0.95, 1),
        "middle_charge_reversed": _solve_case(subdivisions, 0.40, -1),
        "uncharged": _solve_case(subdivisions, 0.87, 1, charge_scale=0.0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subdivisions", type=int, choices=(8, 16, 32), default=16)
    args = parser.parse_args()
    print(json.dumps(run_example(args.subdivisions), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
