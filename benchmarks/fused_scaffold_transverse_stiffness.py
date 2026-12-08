# SPDX-License-Identifier: MIT
"""Compare a 3-D beam frame with two displacement orders on one fused solid mesh.

From a matching FiberNet checkout, install Gmsh 4.13.1 and the optional
solid-iterative and pore-flow extras (the latter supplies scikit-fem).
Run python benchmarks/fused_scaffold_transverse_stiffness.py [--refined].
The x/y outputs are axial/transverse grip stiffness, not elastic moduli.
The solid displacement order changes on the same affine mesh. The pore
mesh from the fixture is not used for a flow solve.
"""

import argparse
import json
from contextlib import redirect_stdout
import sys

import numpy as np
from scipy.sparse.linalg import splu
from skfem import Basis, ElementTetP1, ElementTetP2, ElementVector, MeshTet, asm
from skfem.models.elasticity import lame_parameters, linear_elasticity

from fibernet.examples.tet4_round_pore import _make_domains, _scaffold_graph
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim.tet4 import solve_static_tet4


STROKE = 2e-6
E = 1e9
NU = .3
CAP_M = .003


def _beam_grips(graph):
    ids = {nid: row for row, nid in enumerate(graph.nodes)}
    xyz = np.array([node.position for node in graph.nodes.values()]) * 1e-3
    connectivity = np.asarray(
        [(ids[e.node_i], ids[e.node_j]) for e in graph.edges.values()]
    ).T
    radii = np.asarray([e.radius for e in graph.edges.values()]) * 1e-3
    left = np.flatnonzero(xyz[:, 0] == 0.).tolist()
    right = np.flatnonzero(xyz[:, 0] == CAP_M).tolist()
    frame = BeamFrameFEM(E=E, nu=NU)
    records = {}
    for restrained in (False, True):
        stiffness = []
        for axis in (0, 1):
            translation = tuple(np.eye(3)[axis] * STROKE)
            imposed = translation + ((0., 0., 0.) if restrained else ())
            result = frame.solve_3d(
                connectivity, xyz, radii, fixed_nodes=left,
                prescribed_disp=dict.fromkeys(right, imposed), damping=0.,
            )
            reactions = result["reactions"]
            np.testing.assert_allclose(reactions[:, :3].sum(axis=0), 0., atol=2e-10)
            force = float(reactions[right, axis].sum())
            np.testing.assert_allclose(result["beam_energy"]["strain_energy"],
                                       .5 * force * STROKE, rtol=1e-8, atol=0.)
            stiffness.append(force / STROKE)
        records["rotation_fixed" if restrained else "rotation_free"] = stiffness
    return records


def _tet4_grips(mesh):
    x = mesh.points[:, 0]
    left = [int(i) for i in mesh.node_ids[x == 0.]]
    right = [int(i) for i in mesh.node_ids[x == 3.]]
    result = []
    for axis in ("x", "y"):
        fixed = dict.fromkeys(left, ("x", "y", "z"))
        fixed.update(dict.fromkeys(right, tuple(i for i in "xyz" if i != axis)))
        u = solve_static_tet4(
            mesh, forces_by_id={}, fixed_dofs_by_id=fixed,
            prescribed_displacements_m_by_id={i: {axis: STROKE} for i in right},
            solver="amg-cg",
        )
        force = float(u.reaction_N[x == 3., "xyz".index(axis)].sum())
        np.testing.assert_allclose(u.reaction_N.sum(axis=0), 0., atol=2e-10)
        np.testing.assert_allclose(u.strain_energy_J, .5 * force * STROKE,
                                   rtol=1e-8, atol=0.)
        result.append(force / STROKE)
    return result


def _independent_grips(solid):
    mesh = MeshTet(np.ascontiguousarray((solid.points * 1e-3).T),
                   np.ascontiguousarray(solid.tetrahedra.T))
    boundary = mesh.boundary_facets()
    x = mesh.p[0, mesh.facets[:, boundary]]
    caps = [boundary[np.all(np.isclose(x, plane, atol=1e-15, rtol=0.), axis=0)]
            for plane in (0., CAP_M)]
    if not all(c.size for c in caps) or np.intersect1d(*caps).size:
        raise ValueError("Expected separate exterior caps")
    coefficients = linear_elasticity(*lame_parameters(E, NU))
    orders = []
    for element in (ElementTetP1(), ElementTetP2()):
        basis = Basis(mesh, ElementVector(element), intorder=4)
        if basis.N > 130_000:
            raise ValueError("Benchmark degree-of-freedom limit")
        sides = [basis.get_dofs(facets=cap) for cap in caps]
        for side, plane in zip(sides, (0., CAP_M)):
            expected = np.flatnonzero(np.isclose(basis.doflocs[0], plane, atol=1e-15, rtol=0.))
            np.testing.assert_array_equal(np.sort(side.all()), expected)
        fixed = np.union1d(*(side.all() for side in sides))
        free = np.setdiff1d(np.arange(basis.N), fixed)
        k = asm(coefficients, basis).tocsr()
        factor = splu(k[free][:, free].tocsc())
        stiffness = []
        for axis in (1, 2):
            driven = sides[1].all(f"u^{axis}")
            u = np.zeros(basis.N)
            u[driven] = STROKE
            u[free] = factor.solve(-(k @ u)[free])
            f = k @ u
            force = float(f[driven].sum())
            if not force > 0. or np.max(np.abs(f[free])) > 1e-8 * force:
                raise ValueError("Elasticity reaction and free residual did not close")
            np.testing.assert_allclose(.5 * (u @ f), .5 * STROKE * force, rtol=1e-8, atol=0.)
            stiffness.append(force / STROKE)
        orders.append(stiffness)
    return orders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", action="store_true", help="use the finer solid mesh")
    refine = 22 if parser.parse_args().refined else 11
    graph = _scaffold_graph("reference")
    # Reserve stdout for the benchmark record.
    with redirect_stdout(sys.stderr):
        solid, _, _, _ = _make_domains(refine, graph=graph)
        beam = _beam_grips(graph)
        p1 = _tet4_grips(solid)
        independent_p1, independent_p2 = _independent_grips(solid)
    np.testing.assert_allclose(p1, independent_p1, rtol=3e-8, atol=0.)
    if np.any(np.asarray(independent_p2) > (1. + 3e-8) * np.asarray(independent_p1)):
        raise ValueError("Nested quadratic space increased the same-mesh grip stiffness")
    print(json.dumps({
        "axes": ["x", "y"], "solid_cells": len(solid.cell_ids), "grip_translation_m": STROKE,
        "beam_stiffness_N_per_m": beam, "fibernet_tet4_stiffness_N_per_m": p1,
        "independent_linear_stiffness_N_per_m": independent_p1,
        "independent_quadratic_stiffness_N_per_m": independent_p2,
    }, allow_nan=False))


if __name__ == "__main__":
    main()
