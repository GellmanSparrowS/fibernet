# SPDX-License-Identifier: MIT
"""Generate a signed 3-D DC result and read it back from VTU before plotting.

Run from a FiberNet checkout with Matplotlib and Meshio installed:
    python -m examples.current_direction_vtu --output current-direction

This synthetic, fixed-conductance graph has straight fibers. The glyphs
represent conventional current on a fiber, not current density or carrier speed.
"""
import argparse
from pathlib import Path

import numpy as np


def _roundtrip(destination):
    import meshio
    import fibernet as fn
    from fibernet.gen.standard_lattice import octet_fcc_v1
    from fibernet.io.meshio_adapter import write_vtu_bundle

    graph = octet_fcc_v1(a=1e-3, grid=(3, 3, 3), radius=25e-6,
                         material=fn.Material(name="synthetic"))
    x = {nid: node.position[0] for nid, node in graph.nodes.items()}
    low, high = min(x.values()), max(x.values())
    terminals = {nid: float(value == high) for nid, value in x.items()
                 if value in (low, high)}
    conductance = {eid: (1 + (row % 5) / 10) * 1e-3
                   for row, eid in enumerate(graph.edges)}
    results = []
    meshes = []
    for name, voltage in (("negative-x", terminals),
                          ("positive-x", {k: 1 - v for k, v in terminals.items()})):
        result = fn.solve_linear_transport(graph, conductance, voltage, length_unit="m")
        artifact = write_vtu_bundle(
            destination / name, graph, length_unit="m",
            point_data_by_id={"voltage_V": dict(zip(result.node_ids, result.voltage_V))},
            cell_data_by_id={"current_A": dict(zip(result.edge_ids, result.current_A))},
            field_metadata={
                "point": {"voltage_V": {"units": "V", "meaning": "electrical potential"}},
                "cell": {"current_A": {"units": "A", "meaning": "signed node_i to node_j"}},
            },
        )
        mesh = meshio.read(artifact / "network.vtu")
        lines = mesh.cells_dict["line"]
        edge_ids = mesh.cell_data_dict["edge_id"]["line"]
        node_ids = mesh.point_data["node_id"]
        stored_voltage = mesh.point_data["voltage_V"]
        stored_current = mesh.cell_data_dict["current_A"]["line"]
        expected_edges = [(graph.edges[int(eid)].node_i, graph.edges[int(eid)].node_j)
                          for eid in edge_ids]
        np.testing.assert_array_equal(node_ids[lines], expected_edges)
        id_voltage = dict(zip(result.node_ids, result.voltage_V))
        np.testing.assert_array_equal(stored_voltage, [id_voltage[int(nid)] for nid in node_ids])
        signed_drop = stored_voltage[lines[:, 0]] - stored_voltage[lines[:, 1]]
        np.testing.assert_allclose(stored_current,
                                   signed_drop * [conductance[int(eid)] for eid in edge_ids],
                                   rtol=1e-12, atol=1e-15)
        meshes.append(mesh)
        results.append(result)
    negative, positive = meshes
    lines = negative.cells_dict["line"]
    edge_ids = negative.cell_data_dict["edge_id"]["line"]
    node_ids = negative.point_data["node_id"]
    np.testing.assert_array_equal(positive.cells_dict["line"], lines)
    np.testing.assert_array_equal(positive.cell_data_dict["edge_id"]["line"], edge_ids)
    np.testing.assert_array_equal(positive.point_data["node_id"], node_ids)
    np.testing.assert_array_equal(positive.points, negative.points)
    current = [m.cell_data_dict["current_A"]["line"] for m in (negative, positive)]
    np.testing.assert_allclose(current[0], -current[1], rtol=0, atol=1e-14)
    np.testing.assert_allclose(results[0].dissipated_power_W,
                               results[1].dissipated_power_W, rtol=1e-12)
    points_mm = negative.points * 1e3
    return points_mm[lines], current, terminals, dict(zip(node_ids, points_mm))


def _glyphs(points, directions, rgba):
    """Return uniformly sized shaft-and-head segments and one color per segment."""
    # Construct all three segments explicitly; color ordering need not depend
    # on a Matplotlib version's 3-D quiver implementation.
    lateral = np.cross(directions, [0., 0., 1.])
    lengths = np.linalg.norm(lateral, axis=1)
    vertical = lengths < 1e-12
    lateral[vertical] = np.cross(directions[vertical], [0., 1., 0.])
    lateral /= np.linalg.norm(lateral, axis=1)[:, None]
    tip = points + .105 * directions          # mm
    tail = points - .105 * directions
    shoulder = tip - .081 * directions
    side = .036 * lateral
    segments = np.concatenate([np.stack((tail, tip), axis=1),
                               np.stack((tip, shoulder + side), axis=1),
                               np.stack((tip, shoulder - side), axis=1)])
    return segments, np.tile(rgba, (3, 1))


def _plot(destination, xyz, currents, terminals, positions):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import FuncFormatter
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    peak = max(np.max(np.abs(current)) for current in currents)
    masks = [np.abs(current) >= .88 * peak for current in currents]
    np.testing.assert_array_equal(masks[0], masks[1])
    norm = Normalize(vmin=0, vmax=peak)
    cmap = plt.get_cmap("plasma")
    centers = xyz.mean(axis=1)
    diff = xyz[:, 1] - xyz[:, 0]
    dirs = diff / np.linalg.norm(diff, axis=1)[:, None]

    ink, bg = "#dfedf7", "#101925"
    fig = plt.figure(figsize=(8.27, 11.69), dpi=120, facecolor=bg)
    fig.text(.10, .94, "Reverse the voltage.\nReverse the current.", color=ink,
             fontsize=29, weight="semibold", va="top")
    fig.text(.10, .842, "Synthetic 3D fiber network  /  fixed geometry", color="#a4bacb", fontsize=13)
    for i, (current, mask, labels) in enumerate(zip(currents, masks, (("0 V", "1 V"), ("1 V", "0 V")))):
        ax = fig.add_axes([.07, .465 - i*.328, .86, .38], projection="3d", facecolor=bg)
        ax.set_proj_type("ortho")
        ax.view_init(elev=18, azim=-66)
        ax.add_collection3d(Line3DCollection(xyz, colors="#6a8aa4", linewidths=.42, alpha=.48))
        for high in (False, True):
            group = np.asarray([positions[n] for n, v in terminals.items()
                                if bool(v if i == 0 else 1-v) == high])
            ax.scatter(*group.T, c="#80e7f8" if high else "#9aa9b6",
                       s=9 if high else 6, alpha=.73, depthshade=False, linewidths=0)
        points = centers[mask]
        vect = dirs[mask] * np.sign(current[mask, None])
        rgba = cmap(norm(abs(current[mask])))
        segments, colors = _glyphs(points, vect, rgba)
        ax.add_collection3d(Line3DCollection(segments, colors=colors, linewidths=1.12))
        mins, maxs = xyz.min(axis=(0,1)), xyz.max(axis=(0,1))
        axes = [ax.set_xlim, ax.set_ylim, ax.set_zlim]
        for setter, low, high in zip(axes, mins, maxs):
            setter(low-.1, high+.1)
        ax.set_box_aspect(maxs-mins+.2, zoom=1.03)
        ax.set_axis_off()
        fig.text(.11,.752-i*.328, f"{labels[0]}   ·   {labels[1]}", color=ink, fontsize=13, weight="medium")
        fig.text(.11,.725-i*.328, "Cyan dots: 1 V", color="#a4bacb", fontsize=10)

    bars = fig.add_axes([.12,.123,.54,.014])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bars, orientation="horizontal",
                      ticks=[0, .5*peak, peak])
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda z,pos:f"{z*1e6:.0f}"))
    cb.ax.tick_params(colors=ink, labelsize=9)
    cb.outline.set_visible(False)
    fig.text(.12,.067,"|Current| (µA)  ·  same scale in both views",color=ink,fontsize=11)
    fig.text(.12, .042,
             f"Conventional current arrows: {masks[0].sum()} of {len(xyz)} fibers (≥88% of peak).",
             color="#a4bacb", fontsize=9)
    fig.savefig(destination / "current-direction.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    destination = parser.parse_args().output
    if destination.exists() or destination.is_symlink():
        parser.error("output directory already exists")
    import matplotlib
    import meshio  # noqa: F401  # Check both optional providers before creating output.

    matplotlib.use("Agg")
    destination.mkdir()
    _plot(destination, *_roundtrip(destination))


if __name__ == "__main__":
    main()
