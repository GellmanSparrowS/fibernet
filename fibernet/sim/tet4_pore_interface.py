# SPDX-License-Identifier: MIT
"""Reusable harmonic wall-motion transfer for a conforming Tet4 pore."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Mapping, Optional
from inspect import signature

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, splu

from ..io.tet4_meshio import Tet4Bundle, _integers, _points
from . import tet4
from .tet4_pore import _MIB, _matched_volume_range, _validated_matched_mesh, PeriodicStokesResult

__all__ = ['PoreWallMotion', 'PoreWallLoadResult', 'prepare_conforming_pore_wall', 'PoreRemeshResult', 'remesh_conforming_pore_wall']


def _faces(cells):
    if len(np.unique(np.sort(cells, axis=1), axis=0)) != len(cells):
        raise ValueError('pore wall transfer rejects duplicate tetrahedra')
    cols = tuple(combinations(range(4), 3))
    faces = np.sort(cells[:, cols].reshape(-1, 3), axis=1)
    unique, counts = np.unique(faces, return_counts=True, axis=0)
    if np.any(counts > 2):
        raise ValueError('solid or pore has a nonmanifold face')
    boundary = unique[counts == 1]
    if not len(boundary):
        raise ValueError('pore wall transfer requires a nonempty mesh boundary')
    return boundary


def _mesh(bundle):
    return tet4._validate(bundle.points, bundle.tetrahedra, bundle.node_ids,
                          bundle.cell_ids, bundle.material_ids, bundle.materials,
                          bundle.length_unit)


def _solid_geometry_key(mesh):
    node_order = np.argsort(mesh.node_ids)
    cell_order = np.argsort(mesh.cell_ids)
    corners = np.sort(mesh.node_ids[mesh.tetrahedra[cell_order]], axis=1)
    return (mesh.length_unit, mesh.node_ids[node_order], mesh.points[node_order],
            mesh.cell_ids[cell_order], corners)


class _IterativeHarmonicSolver:
    """Jacobi-preconditioned harmonic extension with a fixed iteration cap."""

    def __init__(self, matrix):
        self._matrix = matrix
        diagonal = matrix.diagonal()
        if not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
            raise ValueError('harmonic pore system must have a finite positive diagonal')
        with np.errstate(over='ignore'):
            inverse = 1. / diagonal
        if not np.isfinite(inverse).all() or np.any(inverse <= 0):
            raise ValueError('harmonic pore inverse diagonal must be finite and positive')
        self._preconditioner = diags(inverse, format='csr')

    def solve(self, rhs):
        result = np.zeros_like(rhs)
        accuracy = {'rtol': 2e-12} if 'rtol' in signature(cg).parameters else {'tol': 2e-12}
        for axis, column in enumerate(rhs.T):
            size = float(np.max(np.abs(column)))
            if size == 0.:
                continue
            scaled = column / size
            solved, status = cg(self._matrix, scaled, M=self._preconditioner,
                                atol=0., maxiter=600, **accuracy)
            residual = self._matrix @ solved - scaled
            if (status != 0 or not np.isfinite(solved).all()
                    or not np.isfinite(residual).all()
                    or np.linalg.norm(residual) > 1e-10 * np.linalg.norm(scaled)):
                raise ValueError('iterative harmonic pore interior motion did not close')
            with np.errstate(over='ignore', invalid='ignore'):
                result[:, axis] = solved * size
            if not np.isfinite(result[:, axis]).all():
                raise ValueError('iterative harmonic pore interior motion is not finite')
        return result


@dataclass(frozen=True)
class PoreWallLoadResult:
    """Fluid load aligned by exact solid node IDs, in newtons.

    forces_N is the total load; driven_forces_N and mean_pressure_forces_N
    preserve the separate signed-flow and constant-pressure contributions.
    Use the components rather than subtracting two large total load fields.
    """
    flow: PeriodicStokesResult
    solid_node_ids: np.ndarray
    forces_N: np.ndarray
    mean_pressure_Pa: float
    total_force_N: np.ndarray
    direct_stress_force_N: np.ndarray
    global_force_relative: float
    virtual_work_relative: float
    force_estimator_relative: float
    off_wall_roundoff_relative: float
    fluid_volume_m3: float
    enclosed_solid_volume_m3: float
    driven_forces_N: np.ndarray
    mean_pressure_forces_N: np.ndarray

class PoreWallMotion:
    """Prepared wall correspondence and harmonic extension, created by
    :func:`prepare_conforming_pore_wall`.

    Input displacement is provided in meters, with an explicit stable solid
    node ID for each row. The returned pore bundle retains its own original
    unit, IDs, connectivity and labels. The outer box stays fixed.
    """

    def __init__(self, reference, solid_ids, solid_rows, pore_rows, free, system, coupling, factor,
                 *, solid_reference=None):
        self._solid_geometry = (None if solid_reference is None else
                                _solid_geometry_key(solid_reference))
        self._reference = reference
        self._solid_ids = solid_ids
        self._solid_rows = solid_rows
        self._pore_rows = pore_rows
        self._free = free
        self._system = system
        self._coupling = coupling
        self._factor = factor

    def _offsets(self, displacement, node_ids, scale):
        count = len(self._solid_ids)
        ids = _integers(node_ids, (count,), 'solid displacement node_ids', unique=True).astype(np.uint64)
        order = np.argsort(ids)
        if not np.array_equal(np.sort(self._solid_ids), ids[order]):
            raise ValueError('solid displacement node IDs must match the prepared wall')
        rows = order[np.searchsorted(ids[order], self._solid_ids)]
        if tet4._row_count(displacement, 'solid displacement_m') != count:
            raise ValueError('solid displacement_m must have one three-component row per solid node')
        u = _points(displacement)
        if u.shape != (count, 3):
            raise ValueError('solid displacement_m must have shape (N, 3)')
        wall = u[rows[self._solid_rows]]
        ref = self._reference
        d = np.zeros_like(ref.points)
        with np.errstate(over='ignore', invalid='ignore'):
            d[self._pore_rows] = wall * scale
        if not np.isfinite(d).all():
            raise ValueError('solid wall motion is not finite in the pore length unit')
        if self._factor is not None:
            rhs = -(self._coupling @ d[self._pore_rows])
            if not np.isfinite(rhs).all():
                raise ValueError('harmonic pore right-hand side must be finite')
            solved = self._factor.solve(rhs)
            residual = np.linalg.norm(self._system @ solved - rhs, axis=0)
            if (not np.isfinite(solved).all() or not np.isfinite(residual).all()
                    or np.any(residual > 1e-10 * np.linalg.norm(rhs, axis=0))):
                raise ValueError('harmonic pore interior motion did not close')
            d[self._free] = solved
        return d

    def solve_static_and_deform(
            self, solid: Tet4Bundle, *, forces_by_id: Mapping, fixed_dofs_by_id: Mapping,
            prescribed_displacements_m_by_id: Optional[Mapping] = None,
            solver: str = "banded",
    ) -> tuple[tet4.Tet4StaticResult, Tet4Bundle]:
        """Solve static elasticity on the prepared solid geometry, then move the pore wall.

        Node and cell row order may change, but stable IDs, reference coordinates,
        connectivity and length unit must match exactly. Geometric tolerances,
        unit conversion and ID renumbering are not applied. Materials may change.
        Returns the mechanical result and deformed pore mesh without solving flow.
        """
        if not isinstance(solid, Tet4Bundle):
            raise TypeError('solid must be a Tet4Bundle')
        ref = self._solid_geometry
        if ref is None:
            raise ValueError('create the pore wall with prepare_conforming_pore_wall')
        message = 'solid reference geometry, connectivity, IDs and length unit must match the prepared wall'
        if (solid.length_unit != ref[0]
                or tet4._row_count(solid.points, 'solid points') != len(ref[1])
                or tet4._row_count(solid.tetrahedra, 'solid tetrahedra') != len(ref[3])):
            raise ValueError(message)
        mesh = _mesh(solid)
        key = _solid_geometry_key(mesh)
        if not all(np.array_equal(a, b) for a, b in zip(ref[1:], key[1:])):
            raise ValueError(message)
        result = tet4.solve_static_tet4(
            mesh, forces_by_id=forces_by_id, fixed_dofs_by_id=fixed_dofs_by_id,
            prescribed_displacements_m_by_id=prescribed_displacements_m_by_id,
            solver=solver,
        )
        return result, self.deform(result.displacement_m, node_ids=result.node_ids)

    def solve_fluid_load(self, pore, *, pressure_gradient_Pa_per_m, viscosity_Pa_s,
                         mean_pressure_Pa, workspace_limit_bytes=512*_MIB, solver="direct"):
        """Solve stationary periodic flow and return its work-conjugate wall load.

        The deformed pore must retain the prepared wall's exact connectivity,
        labels and vertex rows. The physical volume-mean pressure datum (Pa)
        is explicit; axial driver -dp/dx may be signed and nonzero; forces act on the solid and align to stable solid IDs.
        This is one fluid-load evaluation, not a coupled equilibrium or a
        transient moving-fluid model. Direct stress recovery is a separate
        discretization diagnostic.
        """
        from ._tet4_pore_wall_load import solve_wall_load
        return solve_wall_load(self,pore,pressure_gradient_Pa_per_m=pressure_gradient_Pa_per_m,
            viscosity_Pa_s=viscosity_Pa_s,mean_pressure_Pa=mean_pressure_Pa,
            workspace_limit_bytes=workspace_limit_bytes,solver=solver)

    def deform(self, displacement_m, *, node_ids):
        """Return a detached pore mesh after applying one displacement field.

        The prepared correspondence and sparse solver state are reused.
        This transfers wall motion to a fixed fluid geometry, not fluid
        tractions or a moving-mesh fluid time integration.
        """
        ref = self._reference
        d = self._offsets(displacement_m, node_ids, 1. / tet4._LENGTH_TO_M[ref.length_unit])
        with np.errstate(over='ignore', invalid='ignore'):
            points = ref.points + d
        if not np.isfinite(points).all():
            raise ValueError('deformed pore points must be finite')
        moved = replace(ref, points=points, tetrahedra=ref.tetrahedra.copy(),
                        node_ids=ref.node_ids.copy(), cell_ids=ref.cell_ids.copy(),
                        material_ids=ref.material_ids.copy(), materials=deepcopy(ref.materials))
        _matched_volume_range(ref, moved)
        return moved


def prepare_conforming_pore_wall(solid, pore, *, solver="direct", workspace_limit_bytes=None):
    """Prepare one conforming solid/pore pair for repeated wall movements.

    Both Tet4 bundles must use the same length unit. The enclosed solid and
    the pore must share their entire inner triangulated surface exactly. All
    remaining pore boundary vertices must be on the fixed axis-aligned box.
    Distinct solid/pore node IDs are supported. Nonconforming boundaries and
    solids meeting the outer box are outside this transfer model. Matching
    boundary faces is not a certificate against overlapping cells.

    The default direct solve retains the original small-mesh limits.
    Select solver="cg" to use bounded Jacobi-preconditioned conjugate
    gradient for harmonic transfer on up to 8,000 pore vertices and
    22,000 pore tetrahedra, with a solid-side limit of 4,096 vertices
    and 16,000 tetrahedra. Pass an explicit workspace_limit_bytes with CG
    for larger conforming meshes: up to 24,000 solid vertices and 70,000
    solid cells, 35,000 pore vertices and 139,000 pore cells. The estimate
    includes both meshes and sparse wall assembly; actual process memory
    may differ. These are wall-transfer bounds; the solid
    mechanics and downstream flow solvers apply their own checks.
    """
    if not isinstance(solid, Tet4Bundle) or not isinstance(pore, Tet4Bundle):
        raise TypeError('solid and pore must be Tet4Bundle objects')
    if not isinstance(solver, str) or solver not in ('direct', 'cg'):
        raise ValueError('pore wall solver must be direct or cg')
    if solid.length_unit != pore.length_unit:
        raise ValueError('solid and pore must use the same length unit')
    wide = workspace_limit_bytes is not None
    if wide and (solver != 'cg' or type(workspace_limit_bytes) is not int
                 or not 128*_MIB <= workspace_limit_bytes <= 2*1024*_MIB):
        raise ValueError('pore wall workspace_limit_bytes must be an integer 128 MiB..2 GiB with CG')
    sn=tet4._row_count(solid.points,'solid points')
    sc=tet4._row_count(solid.tetrahedra,'solid tetrahedra')
    solid_point_limit, solid_cell_limit = ((24000, 70000) if wide else
                                          (4096, 16000)) if solver == 'cg' else (1800, 8000)
    if not (4 <= sn <= solid_point_limit and 1 <= sc <= solid_cell_limit):
        raise ValueError('solid point/cell admission limit for pore wall transfer')
    if solver == 'direct':
        p = _validated_matched_mesh(pore, 512*_MIB)
    else:
        nv = tet4._row_count(pore.points, 'pore points')
        ne = tet4._row_count(pore.tetrahedra, 'pore tetrahedra')
        pn,pc=(35000,139000) if wide else (8000,22000)
        if not (4 <= nv <= pn and 1 <= ne <= pc):
            raise ValueError('iterative pore wall point/cell admission limit')
        if wide and 128*_MIB+1024*(sn+nv)+2048*(sc+ne)>workspace_limit_bytes:
            raise ValueError('iterative pore wall workspace estimate exceeds budget')
        p = _mesh(pore)
    s = _mesh(solid)
    x, cells = p.points, p.tetrahedra
    lookup = {tuple(xyz): row for row, xyz in enumerate(x)}
    if len(lookup) != len(x) or len(np.unique(s.points, axis=0)) != len(s.points):
        raise ValueError('pore wall transfer requires distinct coordinates within each mesh')
    if len(np.unique(cells)) != len(x):
        raise ValueError('pore wall transfer requires every pore point to belong to a cell')
    solid_faces = _faces(s.tetrahedra)
    solid_rows = np.unique(solid_faces)
    try:
        pore_rows = np.asarray([lookup[tuple(s.points[row])] for row in solid_rows])
    except KeyError as exc:
        raise ValueError('solid boundary vertex has no matching pore point') from exc
    solid_to_pore = np.full(len(s.points), -1, dtype=int)
    solid_to_pore[solid_rows] = pore_rows
    boundary = _faces(cells)
    outer = np.any((x == x.min(axis=0)) | (x == x.max(axis=0)), axis=1)
    wetted = set(map(tuple, np.sort(solid_to_pore[solid_faces], axis=1)))
    inner_faces = boundary[~np.any(outer[boundary], axis=1)]
    if wetted != set(map(tuple, inner_faces)):
        raise ValueError('solid and pore must share the complete inner triangulated interface')
    fixed_rows = np.unique(boundary)
    if np.any(outer[pore_rows]) or not np.array_equal(np.sort(np.r_[pore_rows, np.flatnonzero(outer)]), fixed_rows):
        raise ValueError('solid wall and fixed outer box must partition the pore boundary')
    boundary_on_box = boundary[np.any(outer[boundary], axis=1)]
    if (not len(boundary_on_box)
            or np.any(~np.any(np.all(x[boundary_on_box] == x.min(axis=0), axis=1)
                             | np.all(x[boundary_on_box] == x.max(axis=0), axis=1), axis=1))):
        raise ValueError('remaining pore boundary faces must lie on the fixed axis-aligned box')
    fixed = np.zeros(len(x), dtype=bool)
    fixed[fixed_rows] = True
    free = np.flatnonzero(~fixed)
    if not len(free):
        return PoreWallMotion(p, s.node_ids.astype(np.uint64), solid_rows, pore_rows, free, None, None, None,
                              solid_reference=s)
    cols = tuple(combinations(range(4), 2))
    edges = np.unique(np.sort(cells[:, cols].reshape(-1, 2), axis=1), axis=0)
    a, b = edges.T
    lengths = np.linalg.norm(x[a] - x[b], axis=1)
    if np.any(lengths == 0) or not np.isfinite(lengths).all():
        raise ValueError('harmonic pore edge lengths must be finite and positive')
    weights = 1. / lengths
    if not np.isfinite(weights).all():
        raise ValueError('harmonic pore edge weights must be finite')
    adjacency = coo_matrix((np.tile(weights, 2), (np.r_[a, b], np.r_[b, a])),
                           shape=(len(x), len(x))).tocsr()
    laplace = diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency
    system = laplace[free][:, free].tocsr()
    if solver == 'cg':
        components, labels = connected_components(adjacency, directed=False)
        if len(np.unique(labels[fixed_rows])) != components:
            raise ValueError('pore interior must be connected to the prepared boundary')
        factor = _IterativeHarmonicSolver(system)
    else:
        try:
            factor = splu(system.tocsc())
        except RuntimeError as exc:
            raise ValueError('pore interior must be connected to the prepared boundary') from exc
    coupling = laplace[free][:, pore_rows].tocsr()
    return PoreWallMotion(p, s.node_ids.astype(np.uint64), solid_rows, pore_rows, free, system, coupling, factor,
                          solid_reference=s)


# Optional native remesh is separate from the original harmonic ALE path.
from ._tet4_pore_remesh import PoreRemeshResult, remesh_conforming_pore_wall
