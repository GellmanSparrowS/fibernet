# SPDX-License-Identifier: MIT
"""Signed fixed-traction pumping-work attribution for matched Stokes fields."""
from dataclasses import dataclass
from math import fsum, isfinite, sqrt

import numpy as np

_SMALL = (5. - sqrt(5.)) / 20.
_QUAD = np.eye(4) * (1. - 4. * _SMALL) + _SMALL
_EDGES = np.array(((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)))


def _form_by_tet(corners, left_u, left_p, right_u, right_p, mu):
    # Barycentric derivatives from the affine map, with positive SI volume.
    transform = corners[:, 1:] - corners[:, :1]
    volumes = np.linalg.det(transform) / 6.
    if np.any(volumes <= 0.) or not np.isfinite(volumes).all():
        raise ValueError("Expected positive finite affine tetrahedral volumes")
    inv = np.linalg.inv(transform).transpose((0, 2, 1))
    grad_l = np.concatenate((-inv.sum(axis=1, keepdims=True), inv), axis=1)
    visc = np.zeros(len(corners))
    mixed = np.zeros(len(corners))
    for l in _QUAD:
        # This four-point rule is exact for both quadratic products.
        grad_corner = (4. * l - 1.)[None, :, None] * grad_l
        i, j = _EDGES.T
        grad_edge = 4. * (l[i][None, :, None] * grad_l[:, j] + l[j][None, :, None] * grad_l[:, i])
        grad_shape = np.concatenate((grad_corner, grad_edge), axis=1)
        lgrad = np.einsum("nki,nkj->nij", left_u, grad_shape)
        rgrad = np.einsum("nki,nkj->nij", right_u, grad_shape)
        visc += mu * np.einsum("nij,nij->n", lgrad, rgrad)
        mixed -= (left_p @ l) * np.trace(rgrad, axis1=1, axis2=2)
        mixed -= (right_p @ l) * np.trace(lgrad, axis1=1, axis2=2)
    weight = volumes * .25
    return visc * weight, mixed * weight


_FACE = np.array(((1,2,3),(0,3,2),(0,1,3),(0,2,1)))
_FACE_EDGE = np.array(((5,8,9),(6,7,9),(4,7,8),(4,5,6)))
_MAX_CELLS = 22000
_MAX_POINTS = 125000 // 3


@dataclass(frozen=True)
class _State:
    xyz: np.ndarray
    cells: np.ndarray
    node_ids: np.ndarray
    cell_ids: np.ndarray
    velocity: np.ndarray
    pressure: np.ndarray


def _validated(state):
    if not isinstance(state, _State):
        raise TypeError("Expected a matched affine P2/P1 state")
    xyz,cells,ids,cids,u,p=(state.xyz,state.cells,state.node_ids,state.cell_ids,
                            state.velocity,state.pressure)
    if not (xyz.ndim==2 and xyz.shape[1]==3 and xyz.dtype == np.float64
            and 10<=len(xyz)<=_MAX_POINTS and cells.ndim==2 and cells.shape[1]==10
            and 1<=len(cells)<=_MAX_CELLS and cells.dtype.kind in "iu"
            and cells.min()>=0 and cells.max()<len(xyz) and u.shape==xyz.shape
            and p.shape==(len(xyz),) and ids.shape==(len(xyz),2)
            and cids.shape==(len(cells),) and ids.dtype==np.uint64 and cids.dtype==np.uint64
            and len(np.unique(cids))==len(cids)):
        raise ValueError("Invalid matched Stokes field shapes or stable IDs")
    if not all(x.dtype==np.float64 and np.isfinite(x).all() for x in (xyz,u,p)):
        raise ValueError("Non-finite or non-float64 Stokes field")
    c4=cells[:,:4]
    corners=np.unique(c4)
    if (len(np.unique(cells))!=len(xyz) or not np.all(ids[corners,0]==ids[corners,1])
            or len(np.unique(ids[corners,0]))!=len(corners)):
        raise ValueError("Stokes fields require distinct stable vertex IDs")
    mids=cells[:,4:]
    edge_ids=np.sort(ids[c4[:,_EDGES],0],axis=-1)
    if (not np.array_equal(ids[mids],edge_ids)
            or len(np.unique(ids,axis=0))!=len(ids)):
        raise ValueError("Stokes edge midpoint lineage is not bijective")
    scale=np.ptp(xyz,axis=0).max()
    if not 0.<scale<=20. or not np.allclose(xyz[mids],xyz[c4[:,_EDGES]].mean(axis=2),
                                          rtol=0.,atol=2e-12*scale):
        raise ValueError("Expected an affine tetra10 field")
    p_scale=np.max(abs(p))
    if not np.allclose(p[mids],p[c4[:,_EDGES]].mean(axis=2),rtol=0.,atol=1e-12*p_scale):
        raise ValueError("Expected linear P1 pressure on tetra10 samples")
    return state


def _caps(cells, xyz0, xyz1, u0, u1):
    faces=np.sort(cells[:,:4][:,_FACE].reshape(-1,3),axis=1)
    _, first, count = np.unique(faces,return_index=True,return_counts=True,axis=0)
    if np.any(count>2):
        raise ValueError("Nonmanifold boundary faces")
    owners, local=np.divmod(first[count==1],4)
    faces=cells[owners[:,None],_FACE[local]]
    mids=cells[owners[:,None],_FACE_EDGE[local]]
    x0,x1=xyz0[:,0],xyz1[:,0]
    active=np.zeros(len(faces),dtype=bool)
    cap_data=[]
    for op,sign in ((np.min,-1.),(np.max,1.)):
        take=(x0[faces]==op(x0)).all(axis=1)
        if not np.any(take) or not np.array_equal(take,(x1[faces]==op(x1)).all(axis=1)):
            raise ValueError("Matched Stokes states require the same two x cap faces")
        active |= take
        fixed=np.r_[faces[take].ravel(),mids[take].ravel()]
        if not np.array_equal(xyz0[fixed],xyz1[fixed]):
            raise ValueError("Matched Stokes cap geometry must be unchanged")
        corners=xyz0[faces[take]]
        area=np.linalg.norm(np.cross(corners[:,1]-corners[:,0], corners[:,2]-corners[:,0]),axis=1)*.5
        cap_data.append(tuple(sign*fsum(area*u[mids[take],0].mean(axis=1)) for u in (u0,u1)))
    wall=np.r_[faces[~active].ravel(),mids[~active].ravel()]
    if not len(wall):
        raise ValueError("Expected no-slip wall faces")
    if any(np.max(abs(u[wall]))>1e-8*np.max(abs(u)) for u in (u0,u1)):
        raise ValueError("Wall velocity does not satisfy the fixed no-slip condition")
    return cap_data


@dataclass(frozen=True)
class _StokesGeometryPower:
    summary: dict
    cell_ids: np.ndarray
    signed_W: np.ndarray


def _attribute_stokes_geometry(reference, deformed, *, viscosity_Pa_s, pressure_drop_Pa):
    """Compare two native solves at identical pore drive and wall conditions."""
    from fibernet.sim.tet4_open_stokes import _flow_conditions

    viscosity_Pa_s, pressure_drop_Pa = _flow_conditions(viscosity_Pa_s, pressure_drop_Pa)
    a, b = (_validated(_from_solved(result)) for result in (reference, deformed))
    for label in ("cells","node_ids","cell_ids"):
        if not np.array_equal(getattr(a,label),getattr(b,label)):
            raise ValueError("Stokes states must use exactly the same connectivity and stable IDs")
    lower,upper=_caps(a.cells,a.xyz,b.xyz,a.velocity,b.velocity)
    works=[]
    for low,high,result in zip(lower,upper,(reference,deformed)):
        work=-low*pressure_drop_Pa
        if not isfinite(work) or not work>0. or abs((low+high)/low)>1e-8:
            raise ValueError("Stokes cap flow/work does not close")
        if abs(work/result.dissipated_power_W-1.)>1e-8:
            raise ValueError("Stokes archived power does not match the native energy result")
        works.append(work)
    xs=[s.xyz[s.cells[:,:4]] for s in (a,b)]
    us=[s.velocity[s.cells] for s in (a,b)]
    ps=[s.pressure[s.cells[:,:4]] for s in (a,b)]
    for x,u,p,work in zip(xs,us,ps,works):
        v,m=_form_by_tet(x,u,p,u,p,viscosity_Pa_s)
        if abs(fsum(v)/work-1)>1e-8 or abs(fsum(m)/work)>1e-8:
            raise ValueError("Stokes element work does not close")
    terms=[_form_by_tet(x,us[0],ps[0],us[1],ps[1],viscosity_Pa_s) for x in xs]
    dv,dm=[u-v for u,v in zip(*terms)]
    net=dv+dm
    baseline=max(works)
    residual=abs(fsum(net)-(works[1]-works[0]))/baseline
    if not np.isfinite(net).all() or residual>1e-8:
        raise ValueError("Signed Stokes geometry attribution does not close")
    summary = dict(
        before_W=works[0], after_W=works[1], change_W=works[1]-works[0],
        viscous_operator_change_W=fsum(dv), pressure_divergence_change_W=fsum(dm),
        cell_sum_W=fsum(net), closure_relative_to_state_work=residual,
    )
    ids = a.cell_ids.copy()
    ids.setflags(write=False)
    net.setflags(write=False)
    return _StokesGeometryPower(summary, ids, net)


def _from_solved(result):
    from fibernet.sim.tet4_open_stokes import OpenStokesResult

    if not isinstance(result, OpenStokesResult) or result.quadratic_velocity is None:
        raise TypeError("Stokes attribution requires native results with quadratic fields")
    field=result.quadratic_velocity
    if (field.pressure_Pa is None or not isfinite(result.dissipated_power_W)
            or not result.dissipated_power_W>0.):
        raise ValueError("Stokes attribution requires P1 pressure and positive native work")
    return _State(field.points_m, field.tetrahedra10, field.source_node_ids,
                  field.source_cell_ids, field.velocity_m_s, field.pressure_Pa)
