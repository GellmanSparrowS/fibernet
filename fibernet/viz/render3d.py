"""
3D visualization for fiber networks using PyVista.

Provides:
- 3D fiber rendering with tube geometry
- Cross-section visualization
- Deformation animation
- Multi-material color mapping
"""

import numpy as np
from typing import Optional, List, Tuple, Dict
from fibernet.core.network import FiberNetwork


def _resolve_colormap(colormap):
    """Resolve caller palettes without requiring the post-3.5 registry API."""
    from matplotlib import colormaps, rcParams
    from matplotlib.colors import Colormap

    if isinstance(colormap, Colormap):
        return colormap
    if colormap is None:
        colormap = rcParams["image.cmap"]
    if not isinstance(colormap, str):
        raise TypeError("colormap must be a string, Colormap, or None")
    try:
        return colormaps[colormap]
    except KeyError as exc:
        raise ValueError(f"{colormap!r} is not a registered colormap") from exc


def _require_pyvista():
    """Load only on an explicit render call; do not mask broken installations."""
    try:
        import pyvista
    except ModuleNotFoundError as exc:
        if exc.name != "pyvista":
            raise
        raise ImportError(
            "PyVista rendering requires the optional visualization dependency; "
            "install it with: python -m pip install 'fibernet[viz]'"
        ) from exc
    return pyvista


def render_network_3d(
    network: FiberNetwork,
    color_by: str = "uniform",
    colormap: str = "viridis",
    tube_radius: Optional[float] = None,
    show_crosslinks: bool = True,
    background: str = "white",
    window_size: Tuple[int, int] = (1024, 768),
    save_path: Optional[str] = None,
    show_axes: bool = True,
    camera_position: Optional[List] = None,
    off_screen: bool = True,
) -> Optional[object]:
    """Render fiber network in 3D using PyVista.
    
    Parameters
    ----------
    color_by : str
        'uniform', 'material', 'orientation', 'stress', 'length'.
    tube_radius : float, optional
        Override tube radius for rendering. Uses actual fiber radius if None.
    off_screen : bool
        If True, renders without display window (for saving images).
    
    Returns
    -------
    PyVista Plotter. Missing PyVista raises an actionable ImportError.
    """
    pv = _require_pyvista()
    
    plotter = pv.Plotter(off_screen=off_screen, window_size=window_size)
    plotter.background_color = background
    
    if network.num_fibers == 0:
        plotter.add_text("Empty network", font_size=20)
        if save_path:
            plotter.screenshot(save_path)
        return plotter
    
    for f_idx, fiber in enumerate(network.fibers):
        pts = fiber.centerline
        if len(pts) < 2:
            continue
        
        spline = pv.Spline(pts, n_points=max(len(pts), 10))
        
        r = tube_radius if tube_radius is not None else fiber.radius
        
        tube = spline.tube(radius=r, capping=True)
        
        if color_by == "uniform":
            plotter.add_mesh(tube, color="steelblue", opacity=0.9)
        elif color_by == "material":
            mat_colors = {
                "nylon": "orange", "carbon_fiber": "darkgray",
                "steel": "silver", "collagen": "pink",
                "silk": "gold", "generic_fiber": "steelblue",
            }
            c = mat_colors.get(fiber.material.name, "steelblue")
            plotter.add_mesh(tube, color=c, opacity=0.9)
        elif color_by == "orientation":
            d = fiber.direction
            angle = np.arctan2(d[1], d[0])
            cmap = _resolve_colormap(colormap)
            norm_val = (angle + np.pi) / (2 * np.pi)
            color = [int(c * 255) for c in cmap(norm_val)[:3]]
            plotter.add_mesh(tube, color=color, opacity=0.9)
        elif color_by == "length":
            cmap = _resolve_colormap(colormap)
            lengths = network.fiber_lengths()
            if len(lengths) > 0 and lengths.max() > lengths.min():
                norm_val = (fiber.length - lengths.min()) / (lengths.max() - lengths.min())
            else:
                norm_val = 0.5
            color = [int(c * 255) for c in cmap(norm_val)[:3]]
            plotter.add_mesh(tube, color=color, opacity=0.9)
        else:
            plotter.add_mesh(tube, color="steelblue", opacity=0.9)
    
    if show_crosslinks and network.crosslinks:
        cl_pts = np.array([cl.position for cl in network.crosslinks])
        if len(cl_pts) > 0:
            cl_cloud = pv.PolyData(cl_pts)
            plotter.add_mesh(cl_cloud, color="red", point_size=5, render_points_as_spheres=True)
    
    if show_axes:
        plotter.add_axes()
    
    if camera_position:
        plotter.camera_position = camera_position
    
    if save_path:
        plotter.screenshot(save_path)
    
    if not off_screen:
        plotter.show()
    
    return plotter


def render_deformation(
    network: FiberNetwork,
    displacements: np.ndarray,
    scale_factor: float = 1.0,
    save_path: Optional[str] = None,
    off_screen: bool = True,
) -> Optional[object]:
    """Render displacement of every centerline point in fiber/point order.

    Supply one six-DOF row [ux,uy,uz,rx,ry,rz] per stored centerline sample,
    flattened or (N,6). Rotations are not applied to this centerline-only
    rendering. It is not an adapter for deduplicated StructureGraph nodes.
    """
    pv = _require_pyvista()
    from .advanced import _field_array
    values = _field_array(displacements,"displacements")
    scale = _field_array(scale_factor,"scale_factor")
    if scale.ndim != 0:
        raise ValueError("scale_factor must be a finite scalar")
    count = sum(len(f.centerline) for f in network.fibers)
    if values.shape == (6*count,):
        values = values.reshape(count,6)
    if values.shape != (count,6):
        raise ValueError("displacements must contain one complete six-DOF row per centerline point")

    # Validate all coordinates before creating a scene or output file.
    prepared=[];offset=0
    for fiber in network.fibers:
        original = _field_array(fiber.centerline,"centerline")
        if original.ndim!=2 or original.shape[1]!=3 or len(original)<2:
            raise ValueError("rendered centerlines require at least two 3D points")
        n_pts=len(original)
        pts=original+float(scale)*values[offset:offset+n_pts,:3]
        if not np.isfinite(pts).all():
            raise ValueError("deformed centerline coordinates must be finite")
        prepared.append((fiber,original,pts))
        offset+=n_pts
    plotter = pv.Plotter(off_screen=off_screen)
    plotter.background_color = "white"

    for fiber,original,pts in prepared:
        spline = pv.Spline(pts, n_points=max(len(pts), 10))
        tube = spline.tube(radius=fiber.radius, capping=True)
        plotter.add_mesh(tube, color="orangered", opacity=0.9)
        
        spline_orig = pv.Spline(original, n_points=max(len(original), 10))
        tube_orig = spline_orig.tube(radius=fiber.radius * 0.3, capping=True)
        plotter.add_mesh(tube_orig, color="lightgray", opacity=0.3)
        
    plotter.add_axes()
    
    if save_path:
        plotter.screenshot(save_path)
    
    return plotter


_FORCE_STUDIO_BACKGROUND = object()


def render_structure_graph_3d(
    graph,
    sim_result=None,
    *,
    color_by="uniform",
    colormap="viridis",
    tube_radius=None,
    show_nodes=True,
    background=None,
    window_size=(1280, 960),
    save_path=None,
    off_screen=True,
    camera_position=None,
):
    """Render StructureGraph in 3D using PyVista with tube geometry.

    Parameters
    ----------
    graph : StructureGraph
        3D structure graph.
    sim_result : SimResult, optional
        Simulation result for stress/displacement coloring.
        To show a moving curved edge, render its saved interior and endpoint
        coordinates as a graph without additional nodal motion.
    color_by : str
        "uniform", "stress" (edge force), "stretch", "displacement", "orientation".
    tube_radius : float, optional
        Override tube radius. Default: uses edge.radius or 0.05.
    show_nodes : bool
        Render node junctions as spheres.
    background : color or None
        By default, use the studio gradient and its neutral geometry palette.
        Pass a color such as "white" for a solid background and the legacy
        geometry palette. Simulation colormaps and their ranges are unchanged.
    """
    pv = _require_pyvista()

    from fibernet.viz.render import _align_result, _require_known_curve_motion
    sim_result = _align_result(graph, sim_result, require_edges=color_by in ("stress", "stretch"))
    if sim_result is not None:
        _require_known_curve_motion(graph, sim_result.deformed_positions)

    plotter = pv.Plotter(off_screen=off_screen, window_size=window_size)
    force_studio = background is _FORCE_STUDIO_BACKGROUND
    studio = background is None or force_studio
    pale_studio = (
        force_studio and sim_result is not None
        and sim_result.edge_forces is not None and graph.num_edges > 0
    )
    dark_studio = studio and not pale_studio
    if pale_studio:
        plotter.set_background("#DCE9F2", top="#FAFCFF")
    elif dark_studio:
        plotter.set_background("#09121D", top="#25394C")
    else:
        plotter.background_color = background

    if graph.num_edges == 0:
        plotter.add_text("Empty graph", font_size=20, **({"color": "#D8E5EE"} if dark_studio else {}))
        if save_path:
            plotter.screenshot(save_path)
        return plotter

    # Use deformed positions if available
    node_ids = sorted(graph.nodes.keys())
    node_to_idx = {nid: i for i, nid in enumerate(node_ids)}

    if sim_result is not None and sim_result.deformed_positions is not None:
        positions = sim_result.deformed_positions
    else:
        positions = np.array([graph.nodes[nid].position for nid in node_ids])

    # Determine edge colors
    edges_list = list(graph.edges.values())
    from matplotlib import colormaps

    if color_by == "stress" and sim_result is not None and sim_result.edge_forces is not None:
        edge_vals = np.abs(sim_result.edge_forces)
        cmap = colormaps["RdYlBu_r"]
        vmin, vmax = edge_vals.min(), edge_vals.max()
        if vmax - vmin < 1e-12:
            vmax = vmin + 1
    elif color_by == "stretch" and sim_result is not None and sim_result.edge_stretches is not None:
        edge_vals = sim_result.edge_stretches
        cmap = colormaps["hot"]
        vmin, vmax = edge_vals.min(), edge_vals.max()
        if vmax - vmin < 1e-12:
            vmax = vmin + 1
    elif color_by == "displacement" and sim_result is not None and sim_result.displacements is not None:
        edge_vals = None  # computed per-edge from displacement
        cmap = colormaps["coolwarm"]
        disp_mags = np.linalg.norm(sim_result.displacements[:, :3], axis=1)
        vmin, vmax = disp_mags.min(), disp_mags.max()
        if vmax - vmin < 1e-12:
            vmax = vmin + 1
    elif color_by == "orientation":
        edge_vals = None
        cmap = colormaps["hsv"]
        vmin, vmax = 0, 1
    else:
        edge_vals = None
        cmap = None
        vmin, vmax = 0, 1

    for ei, edge in enumerate(edges_list):
        i_idx = node_to_idx.get(edge.node_i, 0)
        j_idx = node_to_idx.get(edge.node_j, 0)
        pi = positions[i_idx]
        pj = positions[j_idx]

        if edge.internal_points is not None and len(edge.internal_points) > 0:
            pts = np.vstack([pi[None, :], edge.internal_points, pj[None, :]])
        else:
            pts = np.vstack([pi[None, :], pj[None, :]])

        r = tube_radius if tube_radius is not None else edge.radius

        try:
            spline = pv.Spline(pts, n_points=max(len(pts) * 3, 6))
            tube = spline.tube(radius=r, capping=True)

            # Determine color
            if cmap is not None:
                if edge_vals is not None and ei < len(edge_vals):
                    val = (edge_vals[ei] - vmin) / max(vmax - vmin, 1e-12)
                elif color_by == "displacement":
                    di = disp_mags[i_idx] if i_idx < len(disp_mags) else 0
                    dj = disp_mags[j_idx] if j_idx < len(disp_mags) else 0
                    val = ((di + dj) / 2 - vmin) / max(vmax - vmin, 1e-12)
                elif color_by == "orientation":
                    d = pj - pi
                    val = (np.arctan2(d[1], d[0]) + np.pi) / (2 * np.pi)
                else:
                    val = 0.5
                color = [int(c * 255) for c in cmap(val)[:3]]
                plotter.add_mesh(tube, color=color, opacity=0.9)
            else:
                plotter.add_mesh(tube, color="#8BD1E8" if studio else "steelblue", opacity=0.9)
        except Exception:
            pass

    # Show nodes as spheres
    if show_nodes and len(positions) > 0:
        node_cloud = pv.PolyData(positions)
        plotter.add_mesh(node_cloud, color="#9DB9C8" if studio else "red", point_size=4,
                         render_points_as_spheres=True, opacity=0.7)

    plotter.add_axes(**({"color": "#D8E5EE"} if dark_studio else {}))

    if camera_position:
        plotter.camera_position = camera_position

    if save_path:
        plotter.screenshot(save_path)

    if not off_screen:
        plotter.show()

    return plotter


def render_stress_pyvista(
    graph,
    sim_result,
    *,
    save_path=None,
    window_size=(1280, 960),
    background=None,
    off_screen=True,
):
    """Render edge-force magnitudes on a pale gradient; use white for a solid fill."""
    return render_structure_graph_3d(
        graph, sim_result,
        color_by="stress",
        save_path=save_path,
        window_size=window_size,
        background=_FORCE_STUDIO_BACKGROUND if background is None else background,
        off_screen=off_screen,
    )
