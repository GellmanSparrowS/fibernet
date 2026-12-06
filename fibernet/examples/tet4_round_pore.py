# SPDX-License-Identifier: MIT
"""Run one-way solid-to-pore flow on a fused round-fiber scaffold."""
import argparse
import json
from dataclasses import replace
from itertools import combinations
from math import fsum, isfinite, log
from numbers import Real

import numpy as np

from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4 import solve_static_tet4
from fibernet.sim.tet4_pore_interface import prepare_conforming_pore_wall
from fibernet.utils.geometry import segment_distance

from .tet4_round_multipath import _fuse_round_fibers


def _scaffold_graph(variant):
    from fibernet.core.structure_graph import StructureGraph

    graph = StructureGraph(dimension=3, tolerance=1e-9)
    yz = ((.23, .26), (.80, .26), (.23, .80))
    links = [((x, *yz[0]), (x, *yz[1]), .074) for x in (.68, 2.15)]
    links += [((x, *yz[0]), (x, *yz[2]), .074) for x in (1.05, 2.42)]
    links += [((1.20, *yz[1]), (1.83, *yz[2]), .07)]
    if variant == "extra-crosslink":
        links.append(((2.75, *yz[1]), (2.75, *yz[2]), .062))
    for path in yz:
        x = sorted({0., 3.} | {p[0] for a, b, _ in links for p in (a, b) if p[1:] == path})
        ids = [graph.add_node((u, *path)) for u in x]
        for i, j in zip(ids, ids[1:]):
            graph.add_edge(i, j, radius=.11)
    for a, b, r in links:
        graph.add_edge(graph.add_node(a), graph.add_node(b), radius=r)
    return graph


def _round_graph_cylinders(graph):
    # Units are mm, and the small straight graph is generated above.
    segments = []
    for e in graph.edges.values():
        a = graph.nodes[e.node_i].position
        b = graph.nodes[e.node_j].position
        if e.internal_points is not None and len(e.internal_points):
            raise ValueError("Expected straight scaffold graph edges")
        segments.append(({e.node_i, e.node_j}, a, b, e.radius))
    # A cylinder is contained in its radius-expanded segment (capsule).
    # Reject even possible contact unless the two graph edges share a node.
    for (ij, a, b, r), (kl, c, d, s) in combinations(segments, 2):
        if not ij & kl and segment_distance(a, b, c, d)[0] <= r + s + 1e-8:
            raise ValueError("Round edges without a shared graph node are too close")
    return [(a, b-a, r) for _, a, b, r in segments]


_MATERIAL_PROFILES = {"uniform": (1e9, 1e9), "soft-left": (.5e9, 1e9), "soft-right": (1e9, .5e9)}
_MATERIAL_CUT_MM = 1.50


def _split_solid_for_materials(model, network):
    occ = model.occ
    original = sum(occ.getMass(*item) for item in network)
    points = [occ.addPoint(_MATERIAL_CUT_MM, y, z)
              for y, z in ((0., 0.), (1.10, 0.), (1.10, 1.10), (0., 1.10))]
    loop = occ.addCurveLoop([occ.addLine(a, b) for a, b in zip(points, points[1:] + points[:1])])
    sheet = occ.addPlaneSurface([loop])
    _, mapping = occ.fragment(network, [(2, sheet)])
    bodies = sorted({item for group in mapping[:-1] for item in group if item[0] == 3})
    if len(bodies) != 2 or abs(sum(occ.getMass(*item) for item in bodies) - original) > 1e-6 * original:
        raise ValueError("Material plane did not produce two regions of the original solid")
    occ.synchronize()
    kept = {face for piece in bodies for face in model.getBoundary([piece], oriented=False)}
    scraps = set(mapping[-1]) - kept
    if scraps:
        occ.remove(sorted(scraps), recursive=True)
    return bodies


def _make_domains(curvature, *, graph=None, material_profile=None):
    try:
        import gmsh
    except (ImportError, OSError) as exc:
        raise ImportError("The round pore example requires Gmsh 4.13.1") from exc
    if gmsh.isInitialized():
        raise ValueError("Run the round pore example in a fresh Gmsh process")
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("embedded-round-fibers")
        occ = gmsh.model.occ
        if graph is None:
            network = _fuse_round_fibers(occ)
        else:
            tools = [(3, occ.addCylinder(*a, *direction, radius))
                     for a, direction, radius in _round_graph_cylinders(graph)]
            network, _ = occ.fuse(tools[:1], tools[1:])
            if len(network) != 1 or network[0][0] != 3:
                raise ValueError("The graph-derived cylinders must fuse to one solid volume")
        pieces = network if material_profile is None else _split_solid_for_materials(gmsh.model, network)
        box = (3, occ.addBox(-.25, 0., 0., 3.5, 1.1, 1.1))
        _, groups = occ.fragment([box], pieces)
        occ.synchronize()
        volumes = set(gmsh.model.getEntities(3))
        solids = sorted({item for group in groups[1:] for item in group} & volumes,
                        key=lambda item: occ.getCenterOfMass(*item)[0])
        if len(solids) != len(pieces) or len(volumes) != len(solids) + 1:
            raise ValueError("Expected a conforming solid and one surrounding pore")
        fluid, = volumes - set(solids)
        s_volume = sum(occ.getMass(*item) for item in solids)
        f_volume = occ.getMass(*fluid)
        if not .36 < s_volume < .51 or abs(s_volume+f_volume-4.235)>1e-6:
            raise ValueError("CAD solid and pore do not partition the enclosing box")
        solid_faces = set(gmsh.model.getBoundary(solids, combined=True, oriented=False))
        fluid_faces = set(gmsh.model.getBoundary([fluid], oriented=False))
        if not solid_faces or solid_faces - fluid_faces:
            raise ValueError("The complete fused solid surface must be inside the pore")
        if material_profile is not None:
            left, right = (occ.getCenterOfMass(*item)[0] for item in solids)
            faces = [set(gmsh.model.getBoundary([item], oriented=False)) for item in solids]
            interface = faces[0] & faces[1]
            if not left < _MATERIAL_CUT_MM < right or not interface or interface & fluid_faces:
                raise ValueError("The solid material interface is not conforming and internal")
        for key, value in {
            "General.NumThreads": 1, "Mesh.MaxNumThreads1D": 1,
            "Mesh.MaxNumThreads2D": 1, "Mesh.MaxNumThreads3D": 1,
            "Mesh.RandomSeed": 1, "Mesh.MeshSizeFromPoints": 0,
            "Mesh.MeshSizeFromCurvature": curvature, "Mesh.MeshSizeExtendFromBoundary": 0,
            "Mesh.ElementOrder": 1, "Mesh.MeshSizeMin": .038, "Mesh.MeshSizeMax": .15,
            "Mesh.Algorithm3D": 1,
        }.items():
            gmsh.option.setNumber(key, value)
        gmsh.model.mesh.generate(3)
        ids, coordinates, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(ids)
        sorted_ids = ids[order]
        points = coordinates.reshape(-1, 3)[order]
        if len(np.unique(sorted_ids)) != len(sorted_ids):
            raise ValueError("Gmsh returned repeated node IDs")
        # Snap the explicitly planar grips and box, within OCC roundoff.
        # Use one shared coordinate table for both domains.
        for axis, planes in enumerate(((-.25, 0., 3., 3.25), (0., 1.1), (0., 1.1))):
            for plane in planes:
                near = np.isclose(points[:, axis], plane, rtol=0, atol=1e-10)
                points[near, axis] = plane

        def block(entities, moduli):
            cells, nodes, materials = [], [], []
            for tag, entity in enumerate(entities, 1):
                types, ids_by_type, conn = gmsh.model.mesh.getElements(*entity)
                if list(types) != [4] or len(ids_by_type[0]) == 0:
                    raise ValueError("Expected one nonempty linear tetrahedron element block per volume")
                cells.append(ids_by_type[0])
                nodes.append(conn[0])
                materials.append(np.full(len(ids_by_type[0]), tag, dtype=np.uint64))
            cell_ids = np.concatenate(cells)
            if len(np.unique(cell_ids)) != len(cell_ids):
                raise ValueError("Gmsh returned repeated cell IDs")
            node_ids, take = np.unique(np.concatenate(nodes), return_inverse=True)
            rows = np.searchsorted(sorted_ids, node_ids)
            if np.any(rows>=len(sorted_ids)) or not np.array_equal(sorted_ids[rows],node_ids):
                raise ValueError("Element references missing Gmsh nodes")
            model = {tag: dict(young_modulus_pa=E, poisson_ratio=.3)
                     for tag, E in enumerate(moduli, 1)}
            return Tet4Bundle(points[rows], take.reshape(-1, 4), node_ids, cell_ids,
                              np.concatenate(materials), model, "mm")

        moduli = (1e9,) if material_profile is None else _MATERIAL_PROFILES[material_profile]
        return block(solids, moduli), block([fluid], (1e9,)), float(s_volume), len(solid_faces)
    finally:
        gmsh.finalize()


def _conductivity_response(solid, before, after):
    """Hold both geometries fixed and differentiate the ratio against one common table."""
    tags = sorted(solid.materials)
    states = []
    for result in (before, after):
        total = result.total_joule_power_W
        if not isfinite(total) or not total > 0.:
            raise ValueError("Positive terminal power is required for conductivity sensitivity")
        if not np.array_equal(result.cell_ids, solid.cell_ids):
            raise ValueError("Conductivity sensitivity requires matched cell IDs")
        regional = [fsum(result.joule_power_W_by_cell[solid.material_ids == tag]) for tag in tags]
        if any(not isfinite(p) or p < 0. for p in regional) or abs(fsum(regional)/total - 1.) > 1e-9:
            raise ValueError("Regional Joule power did not close to total power")
        states.append((regional, [p / total for p in regional]))
    (watts0, shares0), (watts1, shares1) = states
    return [
        dict(material_id=int(tag), joule_power_before_W=watts0[i], joule_power_after_W=watts1[i],
             share_before=shares0[i], share_after=shares1[i],
             dlog_resistance_ratio_dlog_conductivity=shares0[i]-shares1[i])
        for i, tag in enumerate(tags)
    ]


def _compare_dc(solid, motion, held, pulled, *, conductivity_by_material=None, fields=None,
                conductivity_response=False):
    from fibernet.sim.tet4_dc import solve_dc_tet4
    from fibernet.sim.tet4_resistance_attribution import tet4_geometric_resistance_sensitivity

    voltage, conductivity = .001, 1000.
    electrodes = dict.fromkeys(map(int, solid.node_ids[held]), 0.)
    electrodes.update(dict.fromkeys(map(int, solid.node_ids[pulled]), voltage))
    conductivity_table = (dict.fromkeys(solid.materials, conductivity) if conductivity_by_material is None
                          else conductivity_by_material)
    options = dict(conductivity_S_per_m_by_material=conductivity_table,
                   electrode_voltage_V_by_id=electrodes, solver="cg")
    sensitivity = tet4_geometric_resistance_sensitivity(
        solid, motion.displacement_m, node_ids=motion.node_ids, **options)
    changed = replace(solid, points=solid.points + 1000. * motion.displacement_m)
    states = []
    response_inputs = []
    for domain in (solid, changed):
        result = solve_dc_tet4(domain, **options)
        if not (np.array_equal(result.node_ids, domain.node_ids)
                and np.array_equal(result.cell_ids, domain.cell_ids)):
            raise ValueError("Electrical results did not match the solid mesh IDs")
        if fields is not None:
            fields.append(result)
        if conductivity_response:
            response_inputs.append(result)
        current = fsum(result.electrode_current_into_solid_A[pulled])
        if current <= 0.:
            raise ValueError("Expected current entering the high-voltage grip")
        states.append(dict(current_A=current, resistance_ohm=voltage / current,
                           joule_power_W=result.total_joule_power_W,
                           terminal_current_relative_error=abs(result.net_electrode_current_A) / current,
                           terminal_power_relative_error=abs(result.total_joule_power_W / (voltage * current) - 1.)))
    before, after = states
    ratio = after["resistance_ohm"] / before["resistance_ohm"]
    report = dict(voltage_drop_V=voltage)
    if conductivity_by_material is None:
        report["conductivity_S_per_m"] = conductivity
    else:
        report["conductivity_S_per_m_by_material"] = {
            str(tag): conductivity_table[tag] for tag in sorted(conductivity_table)
        }
    report.update(before=before, after=after, relative_resistance_change=ratio - 1.,
                  log_resistance_change=log(ratio),
                  log_resistance_linear_prediction=sensitivity.log_derivative)
    if conductivity_response:
        report["regional_conductivity_response"] = _conductivity_response(solid, *response_inputs)
    return report


def _solve_grip(solid, held, pulled, target_force_N):
    fixed = dict.fromkeys(map(int, solid.node_ids[held]), ("x", "y", "z"))
    fixed.update(dict.fromkeys(map(int, solid.node_ids[pulled]), ("y", "z")))
    ids = tuple(map(int, solid.node_ids[pulled]))

    def solve(stroke):
        motion = solve_static_tet4(
            solid, forces_by_id={}, fixed_dofs_by_id=fixed, solver="amg-cg",
            prescribed_displacements_m_by_id={i: {"x": stroke} for i in ids},
        )
        if not np.array_equal(solid.node_ids, motion.node_ids):
            raise ValueError("Mechanical result node order did not match its input")
        reaction = float(motion.reaction_N[pulled, 0].sum())
        held_reaction = float(motion.reaction_N[held, 0].sum())
        if not isfinite(reaction) or not isfinite(held_reaction) or reaction * stroke <= 0. or abs(reaction + held_reaction) > 1e-8 * abs(reaction):
            raise ValueError("Solid grip reaction is unbalanced")
        return motion, reaction

    stroke = 2e-6
    motion, reaction = solve(stroke)
    if target_force_N is not None:
        if abs(reaction / target_force_N - 1.) > 1e-8:
            # Linear elasticity at fixed grip direction; measure the calibrated
            # reaction again before transferring the displacement to the pore.
            stroke *= target_force_N / reaction
            if not 2e-8 <= abs(stroke) <= 5e-6:
                raise ValueError("Grip force would require a stroke outside 0.02 to 5 micrometres")
            motion, reaction = solve(stroke)
        if abs(reaction / target_force_N - 1.) > 1e-8:
            raise ValueError("Calibrated grip reaction did not match the requested force")
    return motion, stroke, reaction


def _check_surface_force(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("surface_force_N must be a real number")
    value = float(value)
    if not 0. < abs(value) <= .6:
        raise ValueError("surface_force_N must be nonzero with magnitude at most 0.6 N")
    return value


def _solve_surface_force(solid, held, pulled, surface_force_N):
    from fibernet.sim.tet4_loads import nodal_forces_from_traction
    from fibernet.sim.tet4_pore_interface import _faces

    faces = _faces(solid.tetrahedra)
    cap = faces[np.all(pulled[faces], axis=1)]
    xyz_m = solid.points * .001
    points = xyz_m[cap]
    face_area_m2 = .5 * np.linalg.norm(
        np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1,
    )
    area_m2 = fsum(face_area_m2)
    if not isfinite(area_m2) or area_m2 <= 0.:
        raise ValueError("The loaded solid cap must have positive exterior area")
    traction_Pa = surface_force_N / area_m2
    forces = nodal_forces_from_traction(solid, solid.node_ids[cap],
                                       traction_Pa=(traction_Pa, 0., 0.))
    fixed = dict.fromkeys(map(int, solid.node_ids[held]), ("x", "y", "z"))
    motion = solve_static_tet4(solid, forces_by_id=forces, fixed_dofs_by_id=fixed,
                               solver="amg-cg", return_cell_fields=True)
    if not np.array_equal(motion.node_ids, solid.node_ids):
        raise ValueError("Mechanical result node order did not match its input")
    force_N = np.asarray((surface_force_N, 0., 0.))
    resultant = np.asarray(tuple(forces.values())).sum(axis=0)
    center_m = np.average(points.mean(axis=1), axis=0, weights=face_area_m2)
    force_balance = float(np.linalg.norm(motion.reaction_N.sum(axis=0) + force_N) / abs(surface_force_N))
    moment_balance = float(np.linalg.norm(
        np.cross(xyz_m, motion.reaction_N).sum(axis=0) + np.cross(center_m, force_N)
    ) / (abs(surface_force_N) * np.ptp(xyz_m, axis=0).max()))
    energy_balance = motion.relative_energy_work_error
    max_strain = float(np.max(np.abs(np.linalg.eigvalsh(motion.cell_fields.strain))))
    if (np.linalg.norm(resultant - force_N) > 1e-12 * abs(surface_force_N)
            or not all(isfinite(e) and e <= 1e-8 for e in (force_balance, moment_balance, energy_balance))):
        raise ValueError("Solid surface load or mechanical equilibrium is unbalanced")
    if not isfinite(max_strain) or max_strain > .01:
        raise ValueError("Surface loading exceeded the example's 1% small-strain limit")
    return motion, dict(surface_force_N=surface_force_N, surface_traction_x_Pa=traction_Pa,
                        loaded_surface_area_m2=area_m2, loaded_surface_triangles=len(cap),
                        peak_abs_principal_strain=max_strain,
                        force_balance_relative_error=force_balance,
                        moment_balance_relative_error=moment_balance,
                        energy_work_relative_error=energy_balance)


def _match_reference_flow(pressure_drop_Pa, reference_flow_m3_s, loaded_flow_m3_s):
    """Predict the pressure and terminal pump work at the reference flow."""
    dp, q0, q1 = pressure_drop_Pa, reference_flow_m3_s, loaded_flow_m3_s
    if (not all(isfinite(x) for x in (dp, q0, q1))
            or dp == 0. or q0 == 0. or q1 == 0.
            or (q0 > 0.) != (dp > 0.) or (q1 > 0.) != (dp > 0.)):
        raise ValueError("Matched flow needs finite, nonzero flow in the imposed pressure direction")
    resistance0, resistance1 = dp / q0, dp / q1
    pressure_factor = q0 / q1
    dp1 = dp * pressure_factor
    power0, power1 = dp * q0, dp1 * q0
    if (not all(isfinite(x) and x > 0. for x in
                (resistance0, resistance1, pressure_factor, power0, power1))
            or not isfinite(dp1) or dp1 == 0.):
        raise ValueError("Matched-flow quantities are outside the representable range")
    return dict(
        target_axial_flow_m3_s=q0,
        reference=dict(pressure_drop_Pa=dp, hydraulic_resistance_Pa_s_per_m3=resistance0,
                       pumping_power_W=power0),
        loaded=dict(pressure_drop_Pa=dp1, hydraulic_resistance_Pa_s_per_m3=resistance1,
                    pumping_power_W=power1),
        relative_pumping_power_change=(q0 - q1) / q1,
    )


def compare_round_pore(*, refined=False, reuse_initial_guess=False, include_dc=False,
                       graph_variant=None, field_archive=None, material_profile=None, grip_force_N=None,
                       attribute_dc=False, conductivity_S_per_m_by_material=None,
                       conductivity_response=False, pressure_drop_Pa=.0035, viscosity_Pa_s=.001,
                       attribute_flow=False, match_reference_flow=False, surface_force_N=None):
    """Compare flow and optional DC before and after solid loading.

    Set surface_force_N to distribute a signed axial resultant as uniform
    Cartesian traction over the undeformed right cap, leaving the right face
    free to deform. This is an alternative to a translating grip.

    If field_archive is a new ZIP path, export matched SI VTU fields as well.
    An explicit conductivity table sets the scalar conductivity of each region,
    unchanged between the reference and loaded states. Pressure drop (signed Pa)
    and dynamic viscosity (Pa s) are shared by both pore states. Optionally
    use linear Stokes scaling to predict loaded pumping at the reference
    axial flow without another solve; saved fields keep their solved load.
    """
    from fibernet.sim.tet4_open_stokes import (
        _flow_conditions, solve_matched_open_pressure_stokes, solve_open_pressure_stokes,
    )

    mu, dp = _flow_conditions(viscosity_Pa_s, pressure_drop_Pa)
    if not isinstance(attribute_flow, bool):
        raise TypeError("attribute_flow must be a boolean")
    if not isinstance(match_reference_flow, bool):
        raise TypeError("match_reference_flow must be a boolean")

    if not isinstance(include_dc, bool) or not isinstance(attribute_dc, bool):
        raise TypeError("include_dc and attribute_dc must be booleans")
    if not isinstance(conductivity_response, bool):
        raise TypeError("conductivity_response must be a boolean")
    if conductivity_response and not include_dc:
        raise ValueError("conductivity_response requires include_dc")
    if attribute_dc and not include_dc:
        raise ValueError("attribute_dc requires include_dc")
    if graph_variant is not None and (not isinstance(graph_variant, str)
                                      or graph_variant not in ("reference", "extra-crosslink")):
        raise ValueError("graph_variant must be reference, extra-crosslink or None")
    if material_profile is not None and (not isinstance(material_profile, str)
                                         or material_profile not in _MATERIAL_PROFILES):
        raise ValueError("material_profile must be uniform, soft-left, soft-right or None")
    conductivity = conductivity_S_per_m_by_material
    if conductivity is not None:
        if not include_dc:
            raise ValueError("conductivity_S_per_m_by_material requires include_dc")
        from fibernet.sim.tet4_dc import _table

        tags = {1} if material_profile is None else {1, 2}
        conductivity = _table(conductivity, tags, 1e-6, 1e6, "DC conductivity", True)
    if grip_force_N is not None:
        if isinstance(grip_force_N, bool) or not isinstance(grip_force_N, Real):
            raise TypeError("grip_force_N must be a real number")
        if not 0. < abs(grip_force_N) <= 1. or not float(grip_force_N):
            raise ValueError("grip_force_N must be nonzero with magnitude at most 1 N")
        grip_force_N = float(grip_force_N)
    if surface_force_N is not None:
        if grip_force_N is not None:
            raise ValueError("surface_force_N and grip_force_N are mutually exclusive")
        surface_force_N = _check_surface_force(surface_force_N)
    if field_archive is not None:
        from ._round_pore_fields import prepare_field_destination, write_field_archive

        target, meshio = prepare_field_destination(field_archive)
    graph = _scaffold_graph(graph_variant) if graph_variant is not None else None
    # Margin below the native pore limits; the finer private audit tier is not portable.
    solid, pore, cad_volume, shared_surfaces = _make_domains(11 if refined else 8, graph=graph, material_profile=material_profile)
    wall = prepare_conforming_pore_wall(solid, pore, solver="cg")
    x = solid.points[:, 0]
    held, pulled = x == 0., x == 3.
    if not held.any() or not pulled.any():
        raise ValueError("The fused solid grip node sets are missing")
    if surface_force_N is None:
        mechanics, stroke, reaction = _solve_grip(solid, held, pulled, grip_force_N)
        loading = dict(grip_stroke_m=stroke, grip_reaction_N=reaction)
    else:
        mechanics, details = _solve_surface_force(solid, held, pulled, surface_force_N)
        loading = dict(surface_traction=details)
    new_pore = wall.deform(mechanics.displacement_m, node_ids=mechanics.node_ids)

    options = dict(viscosity_Pa_s=mu, pressure_drop_Pa=dp)
    if field_archive is not None or attribute_flow:
        options["include_quadratic_velocity"] = True
    if reuse_initial_guess:
        results = solve_matched_open_pressure_stokes(pore, new_pore, **options)
    else:
        results = tuple(solve_open_pressure_stokes(domain, **options) for domain in (pore, new_pore))

    def read_flow(r):
        return dict(flow_m3_s=r.axial_flow_m3_s, cap_outward_flow_m3_s=list(r.outward_cap_flow_m3_s),
                    cap_mass_relative_error=r.cap_mass_relative_error,
                    pressure_work_relative_error=r.dissipation_relative_error,
                    iterations=r.iterations)

    before, after = map(read_flow, results)
    t = solid.points[solid.tetrahedra]
    measure = float(np.abs(np.linalg.det(t[:,1:]-t[:,:1])).sum()/6.)
    summary = dict(tier="refined" if refined else "standard", solid_tetrahedra=len(solid.cell_ids),
                pore_tetrahedra=len(pore.cell_ids), shared_cad_surfaces=shared_surfaces,
                solid_CAD_volume_mm3=cad_volume, solid_mesh_volume_mm3=measure,
                **loading, pressure_drop_Pa=dp,
                viscosity_Pa_s=mu, before=before, after=after,
                relative_flow_change=after["flow_m3_s"]/before["flow_m3_s"]-1.)
    if match_reference_flow:
        summary["matched_reference_flow"] = _match_reference_flow(
            dp, before["flow_m3_s"], after["flow_m3_s"],
        )
    if grip_force_N is not None:
        summary["target_grip_force_N"] = grip_force_N
    flow_geometry = None
    if attribute_flow:
        from fibernet.sim._tet4_stokes_geometry_attribution import _attribute_stokes_geometry

        flow_geometry = _attribute_stokes_geometry(
            *results, viscosity_Pa_s=mu, pressure_drop_Pa=dp,
        )
        summary["flow_geometry_power"] = flow_geometry.summary
    electric = [] if field_archive is not None or attribute_dc else None
    geometry_power = None
    if include_dc:
        summary["solid_dc"] = _compare_dc(
            solid, mechanics, held, pulled, conductivity_by_material=conductivity, fields=electric,
            conductivity_response=conductivity_response,
        )
    if attribute_dc:
        from fibernet.sim.tet4_resistance_attribution import _finite_geometry_power_distribution

        by_cell = (summary["solid_dc"]["conductivity_S_per_m"] if conductivity is None else
                   np.fromiter((conductivity[int(tag)] for tag in solid.material_ids),
                               dtype=float, count=len(solid.material_ids)))
        changed_m = (solid.points + 1000. * mechanics.displacement_m) * .001
        geometry_power = _finite_geometry_power_distribution(
            solid.points * .001, changed_m, solid.tetrahedra, *electric, by_cell,
        )
        p0, p1 = (summary["solid_dc"][s]["joule_power_W"] for s in ("before", "after"))
        total = fsum(geometry_power)
        expected = p1 - p0
        error = abs(total - expected)
        # Scale the error by the base power, not just a potentially zero change.
        relative = error / max(p0, p1)
        if relative > 1e-9:
            raise ValueError("Cell geometry attribution does not close the terminal power change")
        summary["solid_dc"]["finite_geometry_power"] = dict(
            change_W=expected, cell_sum_W=total, closure_relative_to_state_power=relative,
            by_material_W=[dict(material_id=int(tag),
                               change_W=fsum(geometry_power[solid.material_ids == tag]))
                           for tag in sorted(solid.materials)],
        )
    if graph is not None:
        summary["graph"] = dict(variant=graph_variant, nodes=graph.num_nodes, edges=graph.num_edges)
    if material_profile is not None:
        summary["materials"] = dict(profile=material_profile, interface_x_m=_MATERIAL_CUT_MM * .001,
                                    regions=[dict(material_id=tag, young_modulus_Pa=item["young_modulus_pa"],
                                                  poisson_ratio=item["poisson_ratio"],
                                                  tetrahedra=int(np.count_nonzero(solid.material_ids == tag)))
                                             for tag, item in solid.materials.items()])
    if field_archive is not None:
        write_field_archive(target, meshio, solid, mechanics, results, electric, summary,
                            geometry_power=geometry_power, flow_geometry=flow_geometry)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", action="store_true", help="use a finer curved wall mesh")
    parser.add_argument("--reuse-initial-guess", action="store_true",
                        help="initialize the deformed solve from the unloaded solution if compatible")
    parser.add_argument("--dc", action="store_true", help="also compare resistance through the loaded solid")
    parser.add_argument("--graph", choices=("reference", "extra-crosslink"),
                        help="build the round solid from the reference or crosslinked StructureGraph")
    parser.add_argument("--fields", metavar="OUTPUT.zip", help="save the paired SI VTU fields in a new ZIP")
    parser.add_argument("--materials", choices=tuple(_MATERIAL_PROFILES),
                        help="use a two-region solid with the selected elastic contrast")
    parser.add_argument("--attribute-flow", action="store_true",
                        help="attribute the change in pumping work to the pore geometry")
    parser.add_argument("--match-reference-flow", action="store_true",
                        help="predict pressure and pumping power at the reference flow")
    parser.add_argument("--pressure-drop-pa", type=float, default=.0035, metavar="Pa",
                        help="signed pressure difference across the pore")
    parser.add_argument("--viscosity-pa-s", type=float, default=.001, metavar="Pa.s",
                        help="dynamic viscosity of the pore fluid")
    forces = parser.add_mutually_exclusive_group()
    forces.add_argument("--grip-force-n", type=float, metavar="N",
                        help="set the signed translating-grip reaction (negative for compression)")
    forces.add_argument("--surface-force-n", type=float, metavar="N",
                        help="distribute a signed axial force as uniform traction on the reference cap")
    parser.add_argument("--attribute-dc", action="store_true",
                        help="attribute the finite terminal power change to solid mesh cells (requires --dc)")
    parser.add_argument("--conductivity", action="append", metavar="TAG=S/m",
                        help="set constant isotropic conductivity per material tag (requires --dc)")
    parser.add_argument("--conductivity-response", action="store_true",
                        help="report regional sensitivity of the loaded/unloaded resistance ratio (requires --dc)")
    args = parser.parse_args(argv)
    from fibernet.sim.tet4_open_stokes import _flow_conditions

    try:
        _flow_conditions(args.viscosity_pa_s, args.pressure_drop_pa)
        if args.surface_force_n is not None:
            _check_surface_force(args.surface_force_n)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.conductivity_response and not args.dc:
        parser.error("--conductivity-response requires --dc")
    if args.attribute_dc and not args.dc:
        parser.error("--attribute-dc requires --dc")
    conductivity = None
    if args.conductivity is not None:
        if not args.dc:
            parser.error("--conductivity requires --dc")
        conductivity = {}
        for entry in args.conductivity:
            try:
                tag_raw, value_raw = entry.split("=", 1)
                tag, value = int(tag_raw), float(value_raw)
            except ValueError:
                parser.error("--conductivity expects TAG=S/m")
            if tag in conductivity:
                parser.error("--conductivity repeats a material tag")
            conductivity[tag] = value
    result = compare_round_pore(refined=args.refined, reuse_initial_guess=args.reuse_initial_guess,
                                include_dc=args.dc, graph_variant=args.graph, field_archive=args.fields,
                                material_profile=args.materials, grip_force_N=args.grip_force_n,
                                attribute_dc=args.attribute_dc, conductivity_S_per_m_by_material=conductivity,
                                conductivity_response=args.conductivity_response,
                                pressure_drop_Pa=args.pressure_drop_pa, viscosity_Pa_s=args.viscosity_pa_s,
                                attribute_flow=args.attribute_flow,
                                match_reference_flow=args.match_reference_flow,
                                surface_force_N=args.surface_force_n)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
