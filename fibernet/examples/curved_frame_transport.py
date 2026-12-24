"""One-way mechanics-to-transport on a smooth 3D welded fiber network.

Requires the optional "exudyn" extra. Electrical conductivity stays fixed;
the example compares fixed area with local volume conservation. All data are
synthetic and SI.
"""
import numpy as np

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.geometrically_exact import solve_geometrically_exact_frame_3d
from fibernet.sim.linear_transport import solve_linear_transport


def main():
    points = 0.01 * np.array([
        [0, 0, 0], [1, 0, 0], [1.8, .45, .2], [1.7, -.5, .3],
        [2.5, .30, .5], [2.35, -.4, .75],
    ])
    connectivity = [(0, 1), (1, 2), (1, 3), (2, 4), (3, 5), (2, 3), (4, 5), (2, 5)]
    graph = StructureGraph(dimension=3, tolerance=1e-12)
    node_ids = [graph.add_node(p) for p in points]
    conductivity = {}
    for k, (i, j) in enumerate(connectivity):
        start, end = points[[i, j]]
        delta = end - start
        t = np.array([.2, .47, .79])[:, None]
        direction = delta / np.linalg.norm(delta)
        side = np.eye(3)[np.argmin(np.abs(direction))]
        side -= direction * (side @ direction)
        side /= np.linalg.norm(side)
        normal = np.cross(direction, side)
        curve = start + t * delta + np.linalg.norm(delta) * (
            .11 * np.sin(np.pi * t) * side + (.03 + .01 * k) * np.sin(2 * np.pi * t) * normal
        )
        edge_id = graph.add_edge(node_ids[i], node_ids[j], radius=3e-5 * (1 + .08 * k),
                                 internal_points=curve, material=Material(youngs_modulus=1e9 * (.5 + .2*k)))
        conductivity[edge_id] = 1e5 * (.5 + .2*k)

    mechanics = solve_geometrically_exact_frame_3d(
        graph, length_unit="m", fixed_node_ids=[node_ids[0]],
        forces_by_id={node_ids[4]: [0, 1.2e-8, 8e-8], node_ids[5]: [0, -8e-9, 6.4e-8]},
        subdivisions=1, reference_tolerance_m=1e-6,
    )
    unchanged_area = {}
    conserved_volume = {}
    for edge_id, geo in mechanics.edge_geometry.items():
        area = np.pi * graph.edges[edge_id].radius ** 2
        initial = geo.initial_segment_arc_lengths_m
        current = geo.deformed_segment_arc_lengths_m
        sigma = conductivity[edge_id]
        unchanged_area[edge_id] = sigma * area / np.sum(current)
        conserved_volume[edge_id] = 1 / np.sum(current ** 2 / (sigma * area * initial))

    electrodes = {node_ids[0]: 0.0, node_ids[4]: 1.0, node_ids[5]: 0.4}
    fixed_area_result = solve_linear_transport(graph, unchanged_area, electrodes, length_unit="m")
    fixed_volume_result = solve_linear_transport(graph, conserved_volume, electrodes, length_unit="m")
    print(f"Maximum displacement: {np.linalg.norm(mechanics.displacements_m, axis=1).max():.6g} m")
    print(f"Fixed area dissipation: {fixed_area_result.dissipated_power_W:.12g} W")
    print(f"Conserved volume dissipation: {fixed_volume_result.dissipated_power_W:.12g} W")


if __name__ == "__main__":
    main()
