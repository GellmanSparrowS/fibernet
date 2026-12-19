"""Transfer fixed-charge forces to a 3-D beam frame with end moments.

Run from the source checkout: python -m examples.electrostatic_beam_load_transfer
Only the mechanical mesh is coarsened in the comparison. The electric field
is evaluated on the same straight subsegments in both transfer methods.
This synthetic, one-way example does not model contact or charge transfer.
"""

import itertools
import json

import numpy as np

from fibernet import StructureGraph
from fibernet.core.material import Material
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim import prepare_nodal_controls
from fibernet.sim.electrostatics import (
    GroundedPlanarCollector, PrescribedChargeSheet, evaluate_electrostatic_loads,
)


def _network():
    grid = list(itertools.product(range(4), range(3), range(2)))
    rows = {point: row for row, point in enumerate(grid)}
    rng = np.random.default_rng(931)
    xyz = np.asarray(grid, dtype=float) * [110., 88., 115.]
    xyz += rng.uniform(-1., 1., xyz.shape) * [9., 4., 6.] + [0., -65., 62.]
    c, s = np.cos(.34), np.sin(.34)
    xyz = xyz @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]]) * 1e-6
    edges, radii, materials, charges, fibers = [], [], [], [], []
    offsets = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1))
    for i, origin in enumerate(grid):
        for di, dj, dk in offsets:
            x, y, z = origin
            j = rows.get((x+di, y+dj, z+dk))
            if j is None:
                continue
            edges.append((i, j))
            radii.append(float(rng.uniform(1.1, 2.1))*1e-6)
            materials.append(Material(name="synthetic beam", youngs_modulus=float(rng.uniform(11, 52))*1e6,
                                      poissons_ratio=.31))
            longitudinal = (di, dj, dk) == (1, 0, 0)
            density = (((-3., 0., 0.), (10., -7., 5.))[z][y] if longitudinal else 0.) * 18e-12
            charges.append(density * np.linalg.norm(xyz[j]-xyz[i]))
            fibers.append(20*y+2*z if longitudinal else 1000+len(edges))
    return xyz, edges, np.asarray(radii), materials, np.asarray(charges), np.asarray(fibers), grid


def _graph(xyz, edges, radii):
    nodes = [2**54+7+13*i for i in range(len(xyz))]
    edge_ids = [2**55+11+17*i for i in range(len(edges))]
    graph = StructureGraph.from_dict({
        "dimension": 3,
        "nodes": [{"id": node, "position": point.tolist()} for node, point in zip(nodes, xyz)],
        "edges": [{"id": edge, "node_i": nodes[i], "node_j": nodes[j], "radius": float(r)}
                  for edge, (i, j), r in zip(edge_ids, edges, radii)],
    })
    return graph, nodes, edge_ids


def _transfer(direction, length, t, forces):
    """Equivalent endpoint loads for interior force samples on one straight beam."""
    t = np.asarray(t)
    axial = (forces @ direction)[:, None] * direction
    transverse = forces - axial
    h3 = t*t*(3.-2.*t)
    h2 = length*t*(1.-t)**2
    h4 = -length*t*t*(1.-t)
    return (
        np.stack(((1.-t) @ axial + (1.-h3) @ transverse, t @ axial + h3 @ transverse)),
        np.stack((h2 @ np.cross(direction, transverse), h4 @ np.cross(direction, transverse))),
        np.stack(((1.-t) @ forces, t @ forces)),
    )


def run_example(collector="sheet"):
    """Compare load transfers on a braced frame, using metres, newtons and newton-metres."""
    collectors = {"sheet": PrescribedChargeSheet(170e-6, 150e-6, -7e-6),
                  "dielectric_ground": GroundedPlanarCollector(38e-6, 3.7)}
    boundary = collectors[collector]
    xyz, edges, radii, materials, charges, fibers, grid = _network()
    n = len(xyz)
    subdivisions = 4
    t = np.arange(1, subdivisions)/subdivisions
    points = list(xyz)
    fine_edges = []
    for i, j in edges:
        internal = list(range(len(points), len(points)+len(t)))
        points.extend(xyz[i] + t[:, None]*(xyz[j]-xyz[i]))
        path = [i, *internal, j]
        fine_edges.extend(zip(path[:-1], path[1:]))
    fine_radii = np.repeat(radii, subdivisions)
    fine, fine_nodes, fine_ids = _graph(points, fine_edges, fine_radii)
    loads = evaluate_electrostatic_loads(
        fine, dict(zip(fine_ids, np.repeat(charges/subdivisions, subdivisions))),
        dict(zip(fine_ids, np.repeat(fibers, subdivisions))), length_unit="m", collector=boundary,
    )
    by_id = dict(zip(loads.node_ids, loads.forces_N))
    f = np.stack([by_id[node] for node in fine_nodes])
    consistent, linear = f[:n].copy(), f[:n].copy()
    moments = np.zeros_like(consistent)
    for row, (i, j) in enumerate(edges):
        segment = xyz[j]-xyz[i]
        length = np.linalg.norm(segment)
        start = n+row*len(t)
        f_b, m_b, f_l = _transfer(segment/length, length, t, f[start:start+len(t)])
        consistent[[i, j]] += f_b
        moments[[i, j]] += m_b
        linear[[i, j]] += f_l

    beam = BeamFrameFEM(220e6, .31)
    fixed = np.array([i for i, point in enumerate(grid) if point[0] == 0])
    distal = [i for i, point in enumerate(grid) if point[0] == 3]

    def solve(graph, nodes, material, force, moment=None):
        controls = prepare_nodal_controls(
            graph, fixed_node_ids=[nodes[i] for i in fixed],
            forces_by_id=dict(zip(nodes, force)),
            moments_by_id=None if moment is None else dict(zip(nodes, moment)),
        )
        inputs = beam.graph_to_fem_input(graph, dim=3)
        result = beam.solve_3d(inputs["edge_index"], inputs["node_pos"], inputs["radii"],
                               **controls.fem_kwargs(graph), edge_materials=material, damping=0.)
        return result["u"][:n], result["reactions"][fixed]

    coarse, nodes, _ = _graph(xyz, edges, radii)
    ref_u, ref_r = solve(fine, fine_nodes, [mat for mat in materials for _ in range(subdivisions)], f)
    def errors(force, moment=None):
        u, reaction = solve(coarse, nodes, materials, force, moment)
        def relative(a, b):
            return float(np.linalg.norm(a-b)/np.linalg.norm(b))
        return dict(translation_relative_error=relative(u[:, :3], ref_u[:, :3]),
                    rotation_relative_error=relative(u[:, 3:], ref_u[:, 3:]),
                    clamp_force_relative_error=relative(reaction[:, :3], ref_r[:, :3]),
                    clamp_moment_relative_error=relative(reaction[:, 3:], ref_r[:, 3:]))

    ref_force = f.sum(axis=0)
    ref_torque = np.cross(np.asarray(points), f).sum(axis=0)
    def balance(force, moment=None):
        torque = np.cross(xyz, force).sum(axis=0)
        if moment is not None:
            torque += moment.sum(axis=0)
        return dict(force_error_N=float(np.linalg.norm(force.sum(axis=0)-ref_force)),
                    torque_error_Nm=float(np.linalg.norm(torque-ref_torque)))

    return dict(
        collector=collector, joints=n, members=len(edges), sampled_joints=len(points),
        reference_distal_z_displacement_m=ref_u[distal, 2].tolist(),
        force_and_moment={**errors(consistent, moments), **balance(consistent, moments)},
        force_only={**errors(linear), **balance(linear)},
    )


if __name__ == "__main__":
    print(json.dumps({kind: run_example(kind) for kind in ("sheet", "dielectric_ground")},
                     indent=2, allow_nan=False))

