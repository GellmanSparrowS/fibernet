# SPDX-License-Identifier: MIT
"""Compare a 3-D beam frame with two displacement orders on one fused solid mesh.

From a matching FiberNet checkout, install Gmsh 4.13.1 and the optional
solid-iterative and pore-flow extras (the latter supplies scikit-fem).
Run python benchmarks/fused_scaffold_transverse_stiffness.py [--refined].
The x/y outputs are axial/transverse grip stiffness, not elastic moduli.
The solid displacement order changes on the same affine mesh. The pore
mesh from the fixture is not used for a flow solve.
Add --resistance to compare electrical shape derivatives while keeping the
original scalar potential approximation linear.
"""

import argparse
import json
import sys
from contextlib import redirect_stdout
from dataclasses import replace
from math import fsum, log

import numpy as np
from scipy.sparse.linalg import splu, spsolve
from skfem import Basis, BilinearForm, FacetBasis, LinearForm, ElementTetP1, ElementTetP2, ElementVector, MeshTet, asm
from skfem.models.elasticity import lame_parameters, linear_elasticity

from fibernet.examples.tet4_round_pore import _make_domains, _scaffold_graph
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim.tet4 import solve_static_tet4
from fibernet.sim.tet4_dc import solve_dc_tet4
from fibernet.sim.tet4_resistance_attribution import tet4_geometric_resistance_sensitivity


STROKE = 2e-6
E = 1e9
NU = .3
CAP_M = .003


def _beam_grips(graph, *, nu=NU):
    ids = {nid: row for row, nid in enumerate(graph.nodes)}
    xyz = np.array([node.position for node in graph.nodes.values()]) * 1e-3
    connectivity = np.asarray(
        [(ids[e.node_i], ids[e.node_j]) for e in graph.edges.values()]
    ).T
    radii = np.asarray([e.radius for e in graph.edges.values()]) * 1e-3
    left = np.flatnonzero(xyz[:, 0] == 0.).tolist()
    right = np.flatnonzero(xyz[:, 0] == CAP_M).tolist()
    frame = BeamFrameFEM(E=E, nu=nu)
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


def _mesh_caps(solid):
    mesh = MeshTet(np.ascontiguousarray((solid.points * 1e-3).T),
                   np.ascontiguousarray(solid.tetrahedra.T))
    boundary = mesh.boundary_facets()
    x = mesh.p[0, mesh.facets[:, boundary]]
    caps = [boundary[np.all(np.isclose(x, plane, atol=1e-15, rtol=0.), axis=0)]
            for plane in (0., CAP_M)]
    if not all(c.size for c in caps) or np.intersect1d(*caps).size:
        raise ValueError("Expected separate exterior caps")
    return mesh, caps


def _elastic_bases(mesh, caps, *, nu=NU):
    coefficients = linear_elasticity(*lame_parameters(E, nu))
    for element in (ElementTetP1(), ElementTetP2()):
        basis = Basis(mesh, ElementVector(element), intorder=4)
        if basis.N > 130_000:
            raise ValueError("Benchmark degree-of-freedom limit")
        sides = [basis.get_dofs(facets=cap) for cap in caps]
        for side, plane in zip(sides, (0., CAP_M)):
            expected = np.flatnonzero(np.isclose(basis.doflocs[0], plane, atol=1e-15, rtol=0.))
            np.testing.assert_array_equal(np.sort(side.all()), expected)
        yield basis, sides, asm(coefficients, basis).tocsr()


def _independent_grips(solid, *, nu=NU):
    orders = []
    for basis, sides, k in _elastic_bases(*_mesh_caps(solid), nu=nu):
        fixed = np.union1d(*(side.all() for side in sides))
        free = np.setdiff1d(np.arange(basis.N), fixed)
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


def _resistance_orders(solid):
    mesh, caps = _mesh_caps(solid)
    points = mesh.p
    np.testing.assert_array_equal(
        np.sort(mesh.t, axis=0), np.sort(solid.tetrahedra.T, axis=0)
    )
    left, right = (points[0] == 0., points[0] == CAP_M)
    right_triangles = mesh.facets[:, caps[1]].T
    a, b, c = points.T[right_triangles].transpose(1, 0, 2)
    area = .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total_area = fsum(area)
    vertex_weights = np.bincount(
        right_triangles.ravel(), weights=np.repeat(area / 3, 3),
        minlength=points.shape[1],
    ) / total_area

    voltage, conductivity = .001, 1000.
    electrodes = dict.fromkeys(solid.node_ids[left], 0.)
    electrodes.update(dict.fromkeys(solid.node_ids[right], voltage))
    dc_options = dict(
        conductivity_S_per_m_by_material=dict.fromkeys(solid.materials, conductivity),
        electrode_voltage_V_by_id=electrodes, solver="cg",
    )
    reference = solve_dc_tet4(solid, **dc_options)
    np.testing.assert_array_equal(reference.cell_ids, solid.cell_ids)
    current = reference.current_density_A_per_m2
    power = reference.joule_power_W_by_cell
    norms = np.linalg.norm(current, axis=1)
    if np.any(power[norms == 0.] != 0.) or not reference.total_joule_power_W > 0.:
        raise ValueError("Inconsistent reference current and power")
    direction = np.divide(
        current, norms[:, None], out=np.zeros_like(current), where=norms[:, None] > 0.,
    )
    shares = power / fsum(power)
    fixed_e = np.flatnonzero(left | right)
    free_e = np.flatnonzero(~(left | right))

    @BilinearForm
    def conduction(p, q, data):
        return np.einsum("ieq,ijeq,jeq->eq", q.grad, data.conductivity, p.grad)

    def full_shape_derivative(basis, displacement):
        gradient = basis.interpolate(displacement).grad.transpose(2, 3, 0, 1)
        weights = shares[:, None] * (basis.dx / basis.dx.sum(axis=1, keepdims=True))
        along = np.einsum("ei,eqij,ej->eq", direction, gradient, direction)
        trace = np.trace(gradient, axis1=2, axis2=3)
        analytic = fsum((weights * (2 * along - trace)).ravel())
        potential_basis = Basis(mesh, ElementTetP1(), quadrature=basis.quadrature)
        np.testing.assert_allclose(potential_basis.doflocs, points, atol=1e-18, rtol=5e-15)

        def resolved_power(step):
            # Pull back the scalar conductivity from the deformed mesh.
            transform = np.eye(3) + step * gradient
            jacobian = np.linalg.det(transform)
            if np.any(jacobian <= 0.):
                raise ValueError("Deformation inverted a quadrature point")
            inverse = np.linalg.inv(transform)
            pullback = conductivity * jacobian[..., None, None] * (
                inverse @ inverse.swapaxes(-2, -1)
            )
            operator = asm(
                conduction, potential_basis, conductivity=pullback.transpose(2, 3, 0, 1),
            ).tocsr()
            potential = np.zeros(potential_basis.N)
            potential[right] = voltage
            potential[free_e] = spsolve(
                operator[free_e][:, free_e].tocsc(), -(operator @ potential)[free_e],
            )
            flux = operator @ potential
            current_into_right = fsum(flux[right])
            if not current_into_right > 0. or max(
                abs(fsum(flux[fixed_e])), fsum(abs(flux[free_e])),
            ) > 1e-8 * current_into_right:
                raise ValueError("Electric current did not balance")
            result = voltage * current_into_right
            np.testing.assert_allclose(potential @ flux, result, rtol=1e-10, atol=0.)
            return result

        np.testing.assert_allclose(
            resolved_power(0.), reference.total_joule_power_W, rtol=2e-9, atol=0.,
        )
        step = .125
        re_solved = -log(resolved_power(step) / resolved_power(-step)) / (2 * step)
        np.testing.assert_allclose(re_solved, analytic, rtol=3e-5, atol=5e-11)
        return analytic, re_solved

    @LinearForm
    def unit_transverse_traction(test, _):
        return test[1] / total_area

    orders = {}
    for order, (basis, (held, loaded), stiffness) in zip(("P1", "P2"), _elastic_bases(mesh, caps)):
        if np.unique(basis.nodal_dofs).size != points.size:
            raise ValueError("Expected a distinct nodal DOF for every coordinate")
        for axis in range(3):
            np.testing.assert_allclose(
                basis.doflocs[:, basis.nodal_dofs[axis]], points, rtol=5e-15, atol=1e-18,
            )
        cap_basis = FacetBasis(mesh, basis.elem, facets=caps[1], intorder=4)
        unit_load = asm(unit_transverse_traction, cap_basis)
        np.testing.assert_allclose(unit_load.sum(), 1., rtol=1e-12, atol=0.)
        results = {}
        for kind in ("grip", "traction"):
            driven = loaded.all("u^2")
            displacement = np.zeros(basis.N)
            load = np.zeros(basis.N)
            fixed = held.all()
            if kind == "grip":
                fixed = np.union1d(fixed, loaded.all())
                displacement[driven] = STROKE
            else:
                load = unit_load * .001
            free = np.setdiff1d(np.arange(basis.N), fixed)
            displacement[free] = splu(stiffness[free][:, free].tocsc()).solve(
                (load - stiffness @ displacement)[free],
            )
            reaction = stiffness @ displacement
            force = fsum(reaction[driven]) if kind == "grip" else fsum(load)
            mean = float(unit_load @ displacement)
            if not (mean > 0. and force > 0.) or (
                np.max(abs((reaction - load)[free])) > 1e-8 * force
            ):
                raise ValueError("Elasticity reaction and free residual did not close")
            np.testing.assert_allclose(displacement @ reaction, force * mean, rtol=1e-8, atol=0.)
            displacement *= STROKE / mean
            projected = displacement[basis.nodal_dofs].T
            vertex = tet4_geometric_resistance_sensitivity(
                solid, projected, node_ids=solid.node_ids, **dc_options,
            ).log_derivative
            full, re_solved = full_shape_derivative(basis, displacement)
            if order == "P1":
                np.testing.assert_allclose(full, vertex, rtol=1e-9, atol=1e-13)
            results[kind] = {
                "stiffness_N_per_m": force / mean,
                "projected_mean_stroke_m": float(vertex_weights @ projected[:, 1]),
                "vertex_log_R_derivative": vertex,
                "full_log_R_derivative": full,
                "re_solved_log_R_derivative": re_solved,
            }
        orders[order] = results
    for kind in ("grip", "traction"):
        if orders["P2"][kind]["stiffness_N_per_m"] > (1. + 3e-8) * orders["P1"][kind]["stiffness_N_per_m"]:
            raise ValueError("Nested quadratic space increased effective stiffness")
    return {"solid_cells": len(solid.cell_ids), "mean_transverse_displacement_m": STROKE, "orders": orders}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", action="store_true", help="use the finer solid mesh")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resistance", action="store_true", help="compare geometric resistance slopes")
    mode.add_argument("--near-incompressible", action="store_true",
                      help="use Poisson ratio 0.49 in the stiffness comparison")
    args = parser.parse_args()
    refine = 22 if args.refined else 11
    graph = _scaffold_graph("reference")
    # Reserve stdout for the benchmark record.
    with redirect_stdout(sys.stderr):
        solid, _, _, _ = _make_domains(refine, graph=graph)
        if args.resistance:
            resistance = _resistance_orders(solid)
        else:
            resistance = None
    if resistance is not None:
        print(json.dumps(resistance, allow_nan=False))
        return
    nu = .49 if args.near_incompressible else NU
    if args.near_incompressible:
        solid = replace(solid, materials={
            mid: {**record, "poisson_ratio": nu} for mid, record in solid.materials.items()
        })
    with redirect_stdout(sys.stderr):
        beam = _beam_grips(graph, nu=nu)
        p1 = _tet4_grips(solid)
        independent_p1, independent_p2 = _independent_grips(solid, nu=nu)
    np.testing.assert_allclose(p1, independent_p1, rtol=3e-8, atol=0.)
    if np.any(np.asarray(independent_p2) > (1. + 3e-8) * np.asarray(independent_p1)):
        raise ValueError("Nested quadratic space increased the same-mesh grip stiffness")
    result = {
        "axes": ["x", "y"], "solid_cells": len(solid.cell_ids), "grip_translation_m": STROKE,
        "beam_stiffness_N_per_m": beam, "fibernet_tet4_stiffness_N_per_m": p1,
        "independent_linear_stiffness_N_per_m": independent_p1,
        "independent_quadratic_stiffness_N_per_m": independent_p2,
    }
    if args.near_incompressible:
        result["poisson_ratio"] = nu
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
