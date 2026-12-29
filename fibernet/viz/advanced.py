"""
Advanced visualization utilities.

Provides:
- Stress field visualization
- Temperature field visualization
- Displacement field visualization
- Cross-section views
- Animation creation
"""

import numpy as np
from typing import Optional, List, Tuple, Dict
from fibernet.core.network import FiberNetwork
from fibernet.core.fiber import _centerline_has_mask


def _field_array(value, name):
    if _centerline_has_mask(value):
        raise ValueError(f"{name} must not contain missing values")
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
        raise ValueError(f"{name} must be finite real numbers")
    result = raw.astype(float, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} exceeds floating-point range")
    return result


def plot_stress_field(
    network: FiberNetwork,
    stresses: np.ndarray,
    filename: str = None,
    colormap: str = "viridis",
    vmin: float = None,
    vmax: float = None,
):
    """Plot stress field on fiber network.
    
    Parameters
    ----------
    network : FiberNetwork
        Fiber network.
    stresses : np.ndarray
        One stress per fiber, or per centerline segment in fiber/segment order.
    filename : str, optional
        Output filename for saving.
    colormap : str
        Matplotlib colormap name.
    vmin, vmax : float, optional
        Color scale limits.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
    except ImportError:
        print("matplotlib required for stress visualization")
        return
    
    stresses = _field_array(stresses, "stresses")
    counts = [len(fiber.centerline) - 1 for fiber in network.fibers]
    if stresses.shape == (len(counts),):
        colors = np.repeat(stresses, counts)
    elif stresses.shape == (sum(counts),):
        colors = stresses
    else:
        raise ValueError("stresses must include every fiber or every centerline segment")
    segments = [[pts[j][:2], pts[j + 1][:2]]
                for fiber in network.fibers for pts in [fiber.centerline]
                for j in range(len(pts) - 1)]
    fig, ax = plt.subplots(figsize=(10, 8))

    if not segments:
        print("No segments to plot")
        return
    
    lc = LineCollection(segments, cmap=colormap, linewidths=2)
    lc.set_array(np.array(colors))
    
    if vmin is not None or vmax is not None:
        lc.set_clim(vmin, vmax)
    
    line = ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect('equal')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Stress Field')
    
    cbar = plt.colorbar(lc, ax=ax)
    cbar.set_label('Stress (Pa)')
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
    
    return fig, ax


def plot_temperature_field(
    network: FiberNetwork,
    temperatures: np.ndarray,
    filename: str = None,
    colormap: str = "hot",
):
    """Plot temperature field on fiber network.
    
    Parameters
    ----------
    network : FiberNetwork
        Fiber network.
    temperatures : np.ndarray
        Temperature values at centerline points, concatenated in fiber order.
    filename : str, optional
        Output filename.
    colormap : str
        Matplotlib colormap name.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
    except ImportError:
        print("matplotlib required")
        return
    
    temperatures = _field_array(temperatures, "temperatures")
    if temperatures.shape != (sum(len(f.centerline) for f in network.fibers),):
        raise ValueError("temperatures must include every centerline point")
    segments, colors = [], []
    offset = 0
    for fiber in network.fibers:
        pts = fiber.centerline
        values = temperatures[offset:offset + len(pts)]
        for j in range(len(pts) - 1):
            segments.append([pts[j][:2], pts[j + 1][:2]])
            colors.append(0.5 * values[j] + 0.5 * values[j + 1])
        offset += len(pts)
    fig, ax = plt.subplots(figsize=(10, 8))

    if not segments:
        return
    
    lc = LineCollection(segments, cmap=colormap, linewidths=2)
    lc.set_array(np.array(colors))
    
    line = ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect('equal')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Temperature Field')
    
    cbar = plt.colorbar(lc, ax=ax)
    cbar.set_label('Temperature (K)')
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
    
    return fig, ax


def plot_displacement_field(
    network: FiberNetwork,
    displacements: np.ndarray,
    filename: str = None,
    scale: float = 1.0,
    colormap: str = "coolwarm",
):
    """Plot displacement field on fiber network.
    
    Parameters
    ----------
    network : FiberNetwork
        Fiber network.
    displacements : np.ndarray
        Displacement vectors (N, 3), all centerline points in fiber order.
    filename : str, optional
        Output filename.
    scale : float
        Displacement scaling factor.
    colormap : str
        Matplotlib colormap name.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib required")
        return
    
    from matplotlib.colors import Normalize
    displacements = _field_array(displacements, "displacements")
    n = sum(len(f.centerline) for f in network.fibers)
    if displacements.shape != (n, 3):
        raise ValueError("displacements must have shape (total centerline points, 3)")
    if n == 0:
        return
    magnitudes = np.linalg.norm(displacements, axis=1)
    if not np.isfinite(magnitudes).all() or not np.isfinite(scale):
        raise ValueError("displacement magnitudes and scale must be finite")
    lo, hi = float(magnitudes.min()), float(magnitudes.max())
    norm = Normalize(lo, hi)
    fig, ax = plt.subplots(figsize=(10, 8))
    offset = 0
    for fiber in network.fibers:
        pts = fiber.centerline
        end = offset + len(pts)
        displaced = pts + displacements[offset:end] * scale
        ax.plot(pts[:, 0], pts[:, 1], 'gray', alpha=0.3, linewidth=1)
        scatter = ax.scatter(displaced[:, 0], displaced[:, 1],
                             c=magnitudes[offset:end], cmap=colormap, norm=norm, s=10)
        ax.plot(displaced[:, 0], displaced[:, 1], 'b-', alpha=0.5, linewidth=1)
        offset = end

    ax.set_aspect('equal')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(f'Displacement Field (scale={scale})')
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Displacement Magnitude')
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
    
    return fig, ax


def plot_cross_section(
    network: FiberNetwork,
    axis: int = 2,
    position: float = None,
    thickness: float = 1.0,
    filename: str = None,
):
    """Visualize centerline crossings of an axis-aligned plane.

    A strict crossing is shown once at its interpolated location using the
    nominal fiber-radius glyph (blue for normal, teal for oblique). A tangent
    touch, endpoint or entry into a coplanar segment is an open glyph, not
    a through-crossing. Consecutive coincident samples of the same fiber
    are ignored, but independent passes/fibers are not merged. These glyphs
    are not exact solid sections or area/porosity estimates. Thickness gives
    the slab of parallel centerline traces displayed in gray.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    if isinstance(axis,(bool,np.bool_)) or not isinstance(axis,(int,np.integer)) or axis not in (0,1,2):
        raise ValueError("axis must be 0, 1 or 2")
    width=_field_array(thickness,"thickness")
    if width.ndim!=0 or width<=0:
        raise ValueError("thickness must be positive")
    if position is None:
        bb_min,bb_max=network.bounding_box()
        position = bb_min[axis]/2+bb_max[axis]/2
    pos=_field_array(position,"position")
    if pos.ndim!=0:raise ValueError("position must be a finite scalar")
    position=float(pos)
    plane=[i for i in range(3) if i!=axis]
    fig,ax=plt.subplots(figsize=(10,8))
    for fiber in network.fibers:
        pts=_field_array(fiber.centerline,"centerline")
        if pts.ndim!=2 or pts.shape[1]!=3:raise ValueError("cross-section requires 3D centerline points")
        # A run of identical samples is one geometric vertex. Do not merge
        # nonconsecutive repeated positions (separate passes) or other fibers.
        if len(pts)>1:
            pts=pts[np.r_[True,np.any(pts[1:]!=pts[:-1],axis=1)]]
        seen_vertices=set()
        for i,(a,b) in enumerate(zip(pts[:-1],pts[1:])):
            da,db=a[axis]-position,b[axis]-position
            if not np.isfinite([da,db]).all():raise ValueError("cross-section offset is not finite")
            if da==db:
                # Parallel centerline trace within the requested display slab.
                if abs(da)<=float(width)/2 and not np.array_equal(a[plane],b[plane]):
                    ax.plot([a[plane[0]],b[plane[0]]],[a[plane[1]],b[plane[1]]],
                            color="#8595a5",linewidth=1.2,alpha=.65)
                continue
            if (da>0 and db>0) or (da<0 and db<0):continue
            vertex=i if da==0 else (i+1 if db==0 else None)
            if vertex is not None:
                if vertex in seen_vertices:continue
                seen_vertices.add(vertex)
                point=pts[vertex]
            else:
                # Scale distances before interpolation to avoid overflow.
                scale=max(abs(da),abs(db))
                wa,wb=abs(da)/scale,abs(db)/scale
                point=(wb/(wa+wb))*a+(wa/(wa+wb))*b
            if not np.isfinite(point).all():raise ValueError("cross-section intersection is not finite")
            # At a shared vertex, classify the adjoining segments together
            # so reversing centerline storage cannot change its glyph color.
            if vertex is not None:
                adjacent=pts[max(0,vertex-1):min(len(pts),vertex+2)]
                normal=np.all(adjacent[1:,plane]==adjacent[:-1,plane])
                # A plane vertex is an actual through-crossing only if the
                # immediately adjoining segments go to opposite half-spaces.
                strict=False
                if 0<vertex<len(pts)-1:
                    before=pts[vertex-1,axis]
                    after=pts[vertex+1,axis]
                    strict=(before<position<after or after<position<before)
            else:
                normal=np.all(a[plane]==b[plane])
                strict=True
            circle=Circle(tuple(point[plane]),fiber.radius,fill=bool(strict),
                          facecolor=("steelblue" if normal else "#159d91") if strict else "none",
                          edgecolor="#22313e" if strict else "#8b6b23",linewidth=.5 if strict else 1.)
            ax.add_patch(circle)

    ax.set_aspect('equal')
    labels = ['X', 'Y', 'Z']
    if axis == 0:
        ax.set_xlabel('Y')
        ax.set_ylabel('Z')
    elif axis == 1:
        ax.set_xlabel('X')
        ax.set_ylabel('Z')
    else:
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
    
    ax.set_title(f'Plane intersections at {labels[axis]}={position:.4g} (radius glyphs)')
    ax.autoscale()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
    
    return fig, ax


def create_animation(
    frames: List[Dict],
    filename: str,
    fps: int = 10,
):
    """Create animation from simulation frames.
    
    Parameters
    ----------
    frames : list of dict
        Each frame contains 'network', 'data', etc.
    filename : str
        Output filename (.gif or .mp4).
    fps : int
        Frames per second.
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.animation as animation
    except ImportError:
        print("matplotlib required")
        return
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    def animate(i):
        ax.clear()
        frame = frames[i]
        
        network = frame.get('network')
        if network:
            for fiber in network.fibers:
                pts = fiber.centerline
                ax.plot(pts[:, 0], pts[:, 1], 'b-', linewidth=1)
        
        ax.set_aspect('equal')
        ax.set_title(f'Frame {i+1}/{len(frames)}')
    
    anim = animation.FuncAnimation(fig, animate, frames=len(frames), interval=1000/fps)
    
    if filename.endswith('.gif'):
        anim.save(filename, writer='pillow', fps=fps)
    else:
        anim.save(filename, writer='ffmpeg', fps=fps)
    
    plt.close()
