"""Budgeted periodic frame refinement using FiberNet's existing APIs.

Synthetic welded-node beam cell with variable material and radius. The
linear bending score is a selection heuristic, not an error bound.
Install the solid-iterative extra and supported PyTorch 2.7.1 CPU provider.
The compatible solver is experimental and resource-bounded.
"""
import numpy as np
from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import homogenize_periodic_frame
from fibernet.sim.geometrically_exact import solve_periodic_geometrically_exact_frame_3d


def main():
    n, pitch = 4, 20e-6
    lattice = np.indices((n, n, n)).reshape(3, -1).T
    directions = np.array([
        (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1),
        (0, 1, 1), (0, 1, -1),
    ])
    nodes = lattice * pitch
    cell = np.eye(3) * n * pitch
    lifted = (lattice[None, :, :] + directions[:, None, :]).reshape(-1, 3)
    edges = np.column_stack((
        np.tile(np.arange(len(nodes)), len(directions)),
        np.ravel_multi_index((lifted % n).T, (n, n, n)),
    ))
    images = lifted // n
    ids = np.arange(len(edges), dtype=np.int64) + 2**54
    shifts = {int(ids[k]): tuple(map(int, images[k]))
              for k in np.flatnonzero(np.any(images != 0, axis=1))}
    rng = np.random.default_rng(17)
    high = rng.random(len(edges)) < 0.5
    modulus = np.where(high, 200e6, 20e6)
    radii = 1e-6 * (0.85 + 0.3 * rng.random(len(edges)))
    materials = {int(k): Material(youngs_modulus=float(E), poissons_ratio=.3)
                 for k, E in zip(ids, modulus)}
    graph = StructureGraph.from_numpy(nodes, edges, radii=radii, dimension=3,
                                      edge_ids=ids, tolerance=1e-12)
    strain = np.array([0.015, 0, 0, 0, 0, 0])
    linear = homogenize_periodic_frame(
        graph, cell, shifts, length_unit="m", material_override=materials,
        beam_model="euler_bernoulli", solver="direct",
    )
    # Reconstruct the linear Hermite curvature from the native fluctuations.
    i, j = edges.T
    d = nodes[j] - nodes[i] + images @ cell.T
    L = np.linalg.norm(d, axis=1)
    axis = d / L[:, None]
    u = linear.translation_fluctuation_m @ strain
    rotation = linear.rotation_fluctuation_rad @ strain
    F = np.diag(strain[:3])
    difference = d @ F.T + u[j] - u[i]
    transverse = difference - np.sum(axis * difference, axis=1)[:, None] * axis
    ti, tj = np.cross(rotation[i], axis), np.cross(rotation[j], axis)
    c0 = 6 * transverse / L[:, None]**2 - (4*ti + 2*tj) / L[:, None]
    c1 = -6 * transverse / L[:, None]**2 + (2*ti + 4*tj) / L[:, None]
    bending = modulus * (np.pi*radii**4/4) * L / 6 * (
        np.sum(c0*c0, axis=1) + np.sum(c0*c1, axis=1) + np.sum(c1*c1, axis=1)
    )
    # One additional segment for the highest bending-energy third.
    counts = np.ones(len(edges), dtype=np.int64)
    order = np.lexsort((ids, -bending))
    counts[order[:len(edges)//3]] = 2
    subdivisions = dict(zip(map(int, ids), map(int, counts)))

    def solve(mesh):
        return solve_periodic_geometrically_exact_frame_3d(
            graph, cell, shifts, length_unit="m", material_override=materials,
            macro_strain=strain.tolist(), backend="compatible",
            shear_formulation="timoshenko_consistent", subdivisions=mesh,
            load_steps=12, globalization="trust-region", adaptive_load=True,
        )

    coarse, selected, reference = (solve(mesh) for mesh in (1, subdivisions, 2))
    for name, result in (("coarse", coarse), ("selected", selected), ("reference", reference)):
        if result.equilibrium_relative >= 1e-7 or result.work_relative_error >= 1e-3:
            raise RuntimeError(f"Unresolved {name} equilibrium or work")
        print(name, "stress (Pa)", result.macro_stress_Pa[0],
              "relative to uniform-two", result.macro_stress_Pa[0] / reference.macro_stress_Pa[0] - 1)
    print("segments:", len(edges), int(counts.sum()), 2*len(edges))


if __name__ == "__main__":
    main()
