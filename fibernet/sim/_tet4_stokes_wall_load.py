# SPDX-License-Identifier: MIT
"""Consistent P1 wall loads from affine-tetrahedron P2/P1 Stokes fields."""
from numbers import Real
from dataclasses import replace
import numpy as np
from fibernet.io.tet4_meshio import _integers, _points, _float64
from fibernet.sim.tet4_open_stokes import OpenStokesQuadraticVelocity
from fibernet.sim.tet4 import _LENGTH_TO_M
from .tet4_pore import _matched_volume_range

_PAIRS=np.array(((0,1),(1,2),(2,0),(0,3),(1,3),(2,3)))


def _mesh_rows(reference, mesh):
    # Return reference row -> current row, checking all stable cell incidences.
    ids={int(k):i for i,k in enumerate(mesh.node_ids)}
    cells={int(k):i for i,k in enumerate(mesh.cell_ids)}
    if len(ids)!=len(reference.node_ids) or len(cells)!=len(reference.cell_ids):
        raise ValueError("pore topology does not match the prepared interface")
    try:
        node_rows=np.array([ids[int(k)] for k in reference.node_ids])
        cell_rows=np.array([cells[int(k)] for k in reference.cell_ids])
    except KeyError as exc:
        raise ValueError("pore stable IDs do not match the prepared interface") from exc
    if not np.array_equal(np.sort(node_rows[reference.tetrahedra],axis=1),
                          np.sort(mesh.tetrahedra[cell_rows],axis=1)):
        raise ValueError("pore cell incidences do not match the prepared interface")
    if not np.array_equal(reference.material_ids,mesh.material_ids[cell_rows]) or reference.materials!=mesh.materials:
        raise ValueError("pore material labels do not match the prepared interface")
    return node_rows


def weak_wall_forces(reference, mesh, field, viscosity, wall_rows, free_rows):
    if not isinstance(field,OpenStokesQuadraticVelocity):
        raise TypeError("expected OpenStokesQuadraticVelocity returned by the open Stokes solver")
    if not isinstance(viscosity,Real) or isinstance(viscosity,(bool,np.bool_)):
        raise ValueError("explicit real positive viscosity in Pa s required")
    mu=_float64(viscosity,"viscosity_Pa_s")
    if mu<=0:raise ValueError("positive viscosity required")
    ref_to_mesh=_mesh_rows(reference,mesh)
    # Check signed reference-cell volume ratios in reference corner order,
    # even if the current bundle reordered local tetrahedron vertices.
    _matched_volume_range(reference,replace(reference,points=mesh.points[ref_to_mesh]))
    outside=np.setdiff1d(np.arange(len(reference.points)),np.r_[wall_rows,free_rows])
    if not np.array_equal(reference.points[outside],mesh.points[ref_to_mesh[outside]]):
        raise ValueError("outer pore boundary must stay fixed")
    n= len(mesh.points);ne=len(mesh.tetrahedra)
    if n>8000 or ne>22000:raise ValueError("open Stokes wall-load mesh exceeds bounded range")
    np2=len(field.points_m)
    if not n<=np2<=125000:raise ValueError("invalid P2 point count")
    xyz=_points(field.points_m);u=_points(field.velocity_m_s)
    if xyz.shape!=(np2,3) or u.shape!=xyz.shape:
        raise ValueError("P2 velocity and geometry must match")
    if field.pressure_Pa is None or np.ma.isMaskedArray(field.pressure_Pa):
        raise ValueError("P1 pressure samples are required")
    pressure=np.asarray(field.pressure_Pa)
    if pressure.shape!=(np2,) or pressure.dtype.kind not in "iuf":
        raise ValueError("P1 pressure requires finite real values")
    if not np.isfinite(pressure).all():raise ValueError("nonfinite pressure")
    pressure=np.array([_float64(v,"pressure_Pa") for v in pressure],dtype=float)
    point_ids=_integers(field.source_node_ids,(np2,2),"P2 source node IDs")
    cell_ids=_integers(field.source_cell_ids,(ne,),"P2 cell IDs",unique=True)
    cells10=_integers(field.tetrahedra10,(ne,10),"P2 tetrahedra",signed_only=True)
    if np.max(cells10)>=np2 or len(np.unique(cells10))!=np2:
        raise ValueError("P2 connectivity does not cover exactly the supplied points")
    node_index={int(k):i for i,k in enumerate(mesh.node_ids)}
    cell_index={int(k):i for i,k in enumerate(cell_ids)}
    point_index={}
    points=mesh.points*_LENGTH_TO_M[mesh.length_unit]
    # Validate canonical stable point pairs, their actual SI coordinates and
    # continuous P1 pressure at edge midpoints, independent of storage order.
    for row,pair in enumerate(point_ids):
        a,b=map(int,pair)
        if a>b or (a,b) in point_index:raise ValueError("duplicate or noncanonical P2 source point")
        point_index[a,b]=row
        try:
            pa,pb=points[node_index[a]],points[node_index[b]]
        except KeyError as exc:raise ValueError("unknown P2 source node") from exc
        expected=pa if a==b else (pa+pb)*.5
        if not np.array_equal(xyz[row],expected):raise ValueError("P2 field geometry differs from current pore")
    try:
        vertex_rows=np.array([point_index[int(k),int(k)] for k in mesh.node_ids])
        cell_order=np.array([cell_index[int(k)] for k in mesh.cell_ids])
    except KeyError as exc:raise ValueError("missing P2 stable node or cell") from exc
    for row,(a,b) in enumerate(point_ids):
        if a!=b:
            try:
                pa,pb=pressure[point_index[int(a),int(a)]],pressure[point_index[int(b),int(b)]]
            except KeyError as exc:
                raise ValueError("midpoint source vertex is missing") from exc
            if pressure[row]!=(pa*.5+pb*.5):
                raise ValueError("pressure samples are not a continuous P1 field")
    c=cells10[cell_order];pids=point_ids[c]
    if not np.array_equal(pids[:,:4,0],pids[:,:4,1]):
        raise ValueError("Tet10 corners must be original vertex samples")
    corners=pids[:,:4,0]
    if not np.array_equal(np.sort(corners,axis=1),np.sort(mesh.node_ids[mesh.tetrahedra],axis=1)):
        raise ValueError("Tet10 corner identities differ from the pore")
    if not np.array_equal(pids[:,4:],np.sort(corners[:,_PAIRS],axis=2)):
        raise ValueError("Tet10 midpoint identities differ from their endpoints")
    rows=np.array([[node_index[int(k)] for k in cell] for cell in corners])
    # Verify no-slip on the actual inner boundary P2 vertex/edge trace.
    from .tet4_pore_interface import _faces
    is_wall=np.zeros(len(reference.points),dtype=bool);is_wall[wall_rows]=True
    faces=_faces(reference.tetrahedra)
    faces=faces[np.all(is_wall[faces],axis=1)]
    ids=reference.node_ids[faces]
    inner_pairs={tuple(sorted((int(a),int(b)))) for face in ids for a in face for b in face}
    try:
        trace=np.array([point_index[k] for k in inner_pairs],dtype=int)
    except KeyError as exc:
        raise ValueError("P2 inner wall trace is incomplete") from exc
    umax=float(np.max(abs(u),initial=0.))
    if np.max(abs(u[trace]),initial=0.)>1e-10*umax:
        raise ValueError("P2 inner wall does not satisfy no slip")
    # A P1 test has constant gradient, so the centroid P2 velocity gradient
    # and centroid P1 pressure integrate the viscous and pressure terms exactly.
    x=points[rows];J=x[:,1:]-x[:,:1]
    vol=abs(np.linalg.det(J))/6
    g=np.linalg.inv(J).transpose(0,2,1);g=np.concatenate([-g.sum(axis=1,keepdims=True),g],axis=1)
    G=np.einsum("epi,epj->eij",u[c[:,4:]],g[:,_PAIRS].sum(axis=2))
    p=pressure[c[:,:4]].mean(axis=1)
    stress=mu*G-p[:,None,None]*np.eye(3)
    local=vol[:,None,None]*np.einsum("eij,eaj->eai",stress,g)
    reaction=np.zeros_like(points);np.add.at(reaction,rows.ravel(),local.reshape(-1,3))
    if not np.isfinite(reaction).all():raise ValueError("nonfinite Stokes weak reaction")
    # P1 tests vanishing on the outer boundary should have no interior load.
    scale=np.linalg.norm(reaction)
    interior=np.linalg.norm(reaction[ref_to_mesh[free_rows]])
    if not np.isfinite([scale,interior]).all() or interior>1e-8*scale:
        raise ValueError("P2/P1 field does not close its discrete interior momentum balance")
    # Return force ON the solid, opposite to fluid's constraint reaction.
    return -reaction[ref_to_mesh[wall_rows]]
