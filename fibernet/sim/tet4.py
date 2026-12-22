"""Bounded small-strain static elasticity on a conforming Tet4Bundle.

Import explicitly from this module. This solver does not accept a
StructureGraph and does not require the optional Meshio file I/O dependency.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations
from typing import Union
import math

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

from fibernet.core.material import Material

from fibernet.io.tet4_meshio import (
    Tet4Bundle, _binary64_ratio, _float64, _integer, _row_count, _unmasked_field, _validate,
)

__all__ = ['Tet4CellFields', 'Tet4StaticAdmission', 'Tet4StaticResult', 'Tet4HomogeneousTensorResult',
           'inspect_static_tet4_admission', 'solve_static_tet4', 'solve_static_tet4_load_cases',
           'static_tet4_strain_energy_by_material']

_LENGTH_TO_M = {'m': 1., 'cm': 1e-2, 'mm': 1e-3, 'um': 1e-6, 'nm': 1e-9}
_AXIS = {'x': 0, 'y': 1, 'z': 2}
_MAX_POINTS = 1800
_MAX_TETS, _MAX_AMG_TETS = 8000, 200_000
_MAX_FACTOR_ENTRIES = 3_000_000
_MAX_ELEMENT_CONDITION = 1e10
_MIN_NORMAL_BITS = 1 << 52
_FIELD_FAST_PRODUCT_MIN_BITS = (1023 - 900) << 52  # binary64 encoding of 2**-900
_MIN_NORMAL_EXACT = Fraction(1, 1 << 1022)
_RIGID_RANK_TOLERANCE = 128. * np.finfo(np.float64).eps

@dataclass(frozen=True)
class Tet4CellFields:
    """Detached SI tensors, constant in each cell and ordered by cell_ids.

    Strain is dimensionless tensor strain (not engineering shear). Cauchy
    stress is tensile-positive, and both tensors are in global x/y/z axes.
    """

    cell_ids: np.ndarray
    material_ids: np.ndarray
    strain: np.ndarray
    stress_Pa: np.ndarray
    volume_m3: np.ndarray


@dataclass(frozen=True)
class Tet4StaticResult:
    """Nodal arrays follow the returned stable node_ids; all physical values in SI."""

    node_ids: np.ndarray
    displacement_m: np.ndarray
    reaction_N: np.ndarray
    fixed_mask: np.ndarray
    strain_energy_J: float
    half_external_work_J: float
    free_residual_inf_N: float
    normalized_backward_error: float
    relative_energy_work_error: float
    cell_fields: Tet4CellFields | None = None


@dataclass(frozen=True)
class Tet4HomogeneousTensorResult(Tet4StaticResult):
    # Keep legacy isotropic result shape unchanged, while binding the actual
    # constitutive law to results of the new opt-in solver path.
    stiffness_tensor_Pa: np.ndarray | None = None
    stiffness_voigt_order: tuple[str, ...] = ("xx","yy","zz","yz","xz","xy")


def static_tet4_strain_energy_by_material(result: Tet4StaticResult) -> dict[int, float]:
    """Return elastic Joules keyed by exact material IDs, in ascending ID order.

    Use up to 200,000 cells from a static solve with return_cell_fields=True.
    The strain and Cauchy stress tensors contribute both off-diagonal entries.
    Neither thermoelastic total strain nor viscoelastic loss is accepted.
    All material groups are retained, even with zero energy. Reject fields
    whose integrated energy disagrees with the solve instead of normalizing.
    """
    if not isinstance(result, Tet4StaticResult):
        raise TypeError("expected a static mechanical Tet4 result")
    f = result.cell_fields
    if not isinstance(f, Tet4CellFields):
        raise ValueError("solve with return_cell_fields=True")
    ids = f.cell_ids
    mids = f.material_ids
    if not isinstance(ids, np.ndarray) or ids.ndim != 1 or not 0 < len(ids) <= _MAX_AMG_TETS:
        raise ValueError("expected bounded one-dimensional cell IDs")
    n = len(ids)
    for a in (ids, mids):
        if (not isinstance(a, np.ndarray) or np.ma.isMaskedArray(a)
                or a.shape != (n,) or a.dtype.kind not in "iu" or np.any(a < 0)):
            raise ValueError("expected aligned exact nonnegative integer IDs")
    if np.unique(ids).size != n:
        raise ValueError("cell IDs must be unique")
    for a, shape in zip((f.volume_m3, f.strain, f.stress_Pa), ((n,), (n, 3, 3), (n, 3, 3))):
        if (not isinstance(a, np.ndarray) or np.ma.isMaskedArray(a) or a.shape != shape
                or a.dtype.kind != "f" or a.dtype.itemsize != 8 or not np.isfinite(a).all()):
            raise ValueError("invalid aligned binary64 cell fields")
    if np.any(f.volume_m3 <= 0):
        raise ValueError("cell volumes must be strictly positive")
    if not all(np.array_equal(a, a.swapaxes(1, 2)) for a in (f.strain, f.stress_Pa)):
        raise ValueError("cell stress and strain tensors must be symmetric")
    total = result.strain_energy_J
    if isinstance(total, (bool, np.bool_)) or not isinstance(total, (float, np.floating)) or not math.isfinite(total) or total < 0:
        raise ValueError("invalid total mechanical strain energy")

    groups = {}
    try:
        for mid, vol, e, s in zip(mids, f.volume_m3, f.strain, f.stress_Pa):
            # Count both entries per shear term after exact symmetry
            # validation. Round the per-cell result before grouping, not
            # each product, preserving rounding and energy checks.
            energy = _tet4_cell_strain_energy(
                vol, e, s,
            )
            material_energy = groups.setdefault(int(mid), [])
            material_energy.append(energy)
        out = {k: math.fsum(groups[k]) for k in sorted(groups)}
        summed = math.fsum(out.values())
    except OverflowError as exc:
        raise ValueError("cell energy outside binary64 range") from exc
    if not math.isclose(summed, total, rel_tol=2e-8, abs_tol=0.0):
        raise ValueError("integrated cell energy disagrees with reported strain energy")
    return out


@dataclass(frozen=True)
class Tet4StaticAdmission:
    """Structural workload estimate for this mesh and held-axis set.

    Counts are entries, not bytes: factor_entries is the conservative L+U
    envelope and padded_factor_entries is the LAPACK band buffer's size.
    Neither is a measurement of actual fill or process memory.
    """

    points: int
    tetrahedra: int
    free_dofs: int
    topology_half_bandwidth: int
    factor_entries: int
    padded_factor_entries: int
    factor_entry_limit: int
    within_factor_budget: bool


@dataclass(frozen=True)
class _BandPlan:
    """Pure symbolic plan on the full-to-free DOF map; no stiffness values."""

    free: np.ndarray
    permutation: np.ndarray
    topology_half_bandwidth: int
    L_plus_U_capacity: int
    padded_factor_entries: int


class _BandBudgetExceeded(ValueError):
    """The structural envelope exceeded the frozen budget, before factorization."""

    def __init__(self, plan):
        self.plan = plan
        super().__init__(f'Tet4 topology band exceeds unchanged factor-entry budget '
                         f'({plan.L_plus_U_capacity} > {_MAX_FACTOR_ENTRIES}; '
                         f'free DOFs={len(plan.free)}, h={plan.topology_half_bandwidth})')

def _row_lookup(by_id, id_to_row, label):
    if not isinstance(by_id, Mapping) or len(by_id) > len(id_to_row):
        raise ValueError(f'{label} must be a mapping of mesh node IDs')
    _unmasked_field(by_id, label)
    seen = set()
    for key, value in by_id.items():
        key = _integer(key, label)
        if key not in id_to_row or key in seen:
            raise ValueError(f'{label}: foreign or duplicate stable node ID {key}')
        seen.add(key)
        yield id_to_row[key], value


def _nodal_forces(rows, forces_by_id):
    force = np.zeros((len(rows), 3), dtype=np.float64)
    for row, value in _row_lookup(forces_by_id, rows, 'forces_by_id'):
        if isinstance(value, np.ndarray):
            if value.shape != (3,) or value.dtype.kind not in 'fiu':
                raise ValueError('nodal force must be a finite real (Fx, Fy, Fz) in N')
        elif not isinstance(value, (tuple, list)) or len(value) != 3:
            raise ValueError('nodal force must be a finite real (Fx, Fy, Fz) in N')
        # Check exactness on the original scalar values, before either array
        # promotion of a mixed sequence or assignment to binary64 can round.
        force[row] = [_float64(component, 'nodal force in N') for component in value]
    return force


def _loads_and_constraints(mesh, forces_by_id, fixed_dofs_by_id, prescribed_displacements_m_by_id):
    rows = {int(key): row for row, key in enumerate(mesh.node_ids)}
    force = _nodal_forces(rows, forces_by_id)
    fixed, prescribed = _constraint_axes(rows, fixed_dofs_by_id, prescribed_displacements_m_by_id)
    _check_normal_or_zero(force, 'nodal force')
    return force, fixed, prescribed


def _fixed_axes(rows, fixed_dofs_by_id, *, require_support=True):
    fixed = np.zeros((len(rows), 3), dtype=bool)
    for row, axes in _row_lookup(fixed_dofs_by_id, rows, 'fixed_dofs_by_id'):
        if not isinstance(axes, (tuple, list)) or not 1 <= len(axes) <= 3:
            raise ValueError('fixed DOF entries must list x, y, or z')
        for axis in axes:
            if not isinstance(axis, str) or axis not in _AXIS or fixed[row, _AXIS[axis]]:
                raise ValueError('fixed DOFs must be distinct Cartesian axes x, y, or z')
            fixed[row, _AXIS[axis]] = True
    if require_support and not fixed.any():
        raise ValueError('underconstrained Tet4 system: no fixed Cartesian DOFs')
    return fixed


def _constraint_axes(rows, fixed_dofs_by_id, prescribed_by_id):
    if prescribed_by_id is None:
        return _fixed_axes(rows, fixed_dofs_by_id), None
    fixed = _fixed_axes(rows, fixed_dofs_by_id, require_support=False)
    values = np.zeros(fixed.size)
    for row, axes in _row_lookup(prescribed_by_id, rows, 'prescribed_displacements_m_by_id'):
        if not isinstance(axes, Mapping) or not 1 <= len(axes) <= 3:
            raise ValueError('prescribed displacement entries must map distinct Cartesian axes to metres')
        _unmasked_field(axes, 'prescribed displacement axes')
        for axis, value in axes.items():
            if not isinstance(axis, str) or axis not in _AXIS:
                raise ValueError('prescribed displacement axis must be x, y, or z')
            col = _AXIS[axis]
            if fixed[row, col]:
                raise ValueError('overlapping or duplicate Tet4 held Cartesian axis')
            fixed[row, col] = True
            values[row*3+col] = _float64(value, 'prescribed displacement in m')
    if not fixed.any():
        raise ValueError('underconstrained Tet4 system: no fixed Cartesian DOFs')
    _check_normal_or_zero(values, 'prescribed displacement')
    return fixed, values if np.any(_magnitude_bits(values)) else None


def _magnitude_bits(values):
    # Reject represented subnormals even if the current runtime treats
    # subnormal inputs as zero in a floating-point comparison.
    return np.asarray(values, dtype=np.float64).view(np.uint64) & np.uint64((1 << 63) - 1)


def _check_normal_or_zero(values, label):
    bits = _magnitude_bits(values)
    if np.any((bits != 0) & (bits < np.uint64(1 << 52))):
        raise ValueError(f'{label} outside supported normal binary64 range')


def _validate_topology(cells):
    seen, faces = set(), Counter()
    for row, tet in enumerate(cells.tolist()):
        key = tuple(sorted(tet))
        if key in seen:
            raise ValueError(f'duplicate Tet4 connectivity at row {row}')
        seen.add(key)
        for face in combinations(key, 3):
            faces[face] += 1
            if faces[face] > 2:
                raise ValueError(f'non-manifold Tet4 face with more than two cells at row {row}')
    return faces


def _packed_topology_face_keys(cells):
    """Pack faces for a validated mesh whose point rows are below 60000."""
    a, b, c, d = np.sort(cells.astype(np.uint64), axis=1).T
    keys = (a << 48) | (b << 32) | (c << 16) | d
    keys.sort()
    if np.any(keys[:-1] == keys[1:]):
        # Preserve the reference error and first invalid input row.
        _validate_topology(cells)
    return np.column_stack(((a << 32) | (b << 16) | c,
                            (a << 32) | (b << 16) | d,
                            (a << 32) | (c << 16) | d,
                            (b << 32) | (c << 16) | d)).ravel()


def _packed_topology_shared_faces(sorted_faces, cells):
    shared = sorted_faces[:-1] == sorted_faces[1:]
    if np.any(shared[:-1] & shared[1:]):
        _validate_topology(cells)
    return shared


def _validate_packed_topology(cells):
    # A count-only caller does not need face owners or a union forest.
    faces = _packed_topology_face_keys(cells)
    faces.sort()
    _packed_topology_shared_faces(faces, cells)


def _check_rigid_modes(mesh, fixed, *, parent=None):
    cells = mesh.tetrahedra.tolist()
    build_parents = parent is None
    if build_parents:
        parent = list(range(len(cells)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if build_parents:
        faces = {}
        for i, tet in enumerate(cells):
            for face in combinations(sorted(tet), 3):
                if face in faces:
                    parent[find(i)] = find(faces[face])
                else:
                    faces[face] = i
    node_components = {}
    rows = defaultdict(list)
    for i, tet in enumerate(cells):
        component = find(i)
        for row in tet:
            if row not in node_components:
                node_components[row] = component
                rows[component].append(row)
            elif node_components[row] != component:
                raise ValueError('Tet4 bodies joined only at a point or edge are outside solver scope')
    if len(node_components) != len(mesh.points):
        raise ValueError('solver refuses unused point rows')
    for component, listing in rows.items():
        coords = mesh.points[listing] - mesh.points[listing[0]]
        scale = np.max(np.abs(coords))
        if not scale > 0. or not np.isfinite(scale):
            raise ValueError('Tet4 component rigid modes could not be evaluated')
        p = coords / scale
        p -= p.mean(axis=0)
        basis = np.zeros((len(p), 3, 6), dtype=np.float64)
        basis[:, :, :3] = np.eye(3)
        x, y, z = p.T
        basis[:, 0, 4], basis[:, 0, 5] = z, -y
        basis[:, 1, 3], basis[:, 1, 5] = -z, x
        basis[:, 2, 3], basis[:, 2, 4] = y, -x
        restraint = basis[fixed[listing]]
        sv = np.linalg.svd(restraint, compute_uv=False)
        if len(sv) < 6 or not sv[-1] > _RIGID_RANK_TOLERANCE * max(restraint.shape) * sv[0]:
            raise ValueError(f'underconstrained Tet4 component {component}: restraints do not suppress six rigid modes')
    return len(rows)

def _free_node_topology(cells, n_points, occupied):
    # Contract tetrahedra to their complete node-pair topology, ignoring
    # held-only nodes. Any physical K free entry must lie in this graph.
    row_group = np.full(n_points, -1, np.int32)
    row_group[occupied] = np.arange(len(occupied), dtype=np.int32)
    t = row_group[cells]
    ii = np.broadcast_to(t[:, :, None], (len(cells), 4, 4)).ravel()
    jj = np.broadcast_to(t[:, None, :], (len(cells), 4, 4)).ravel()
    valid = (ii >= 0) & (jj >= 0)
    graph = sparse.coo_matrix((np.ones(np.count_nonzero(valid), dtype=np.int32),
                              (ii[valid], jj[valid])),
                             shape=(len(occupied), len(occupied))).tocsr()
    graph.data[:] = 1
    return graph


def _canonical_node_order(graph, points, ids):
    # Canonical base-storage order is distinct from canonical hint order.
    # Sorting the hinted storage would alter the RCM tie behavior.
    x, y, z = points.T
    base = np.lexsort((ids, z, y, x))
    hint = np.lexsort((ids, x, y, -z))
    within_base = np.argsort(base)[hint]
    canonical = graph[base, :][:, base]
    canonical.setdiag(0)
    canonical.eliminate_zeros()
    canonical.sort_indices()
    hinted = canonical[within_base, :][:, within_base]
    return hint[reverse_cuthill_mckee(hinted, symmetric_mode=True)]


def _plan_band(mesh, fixed):
    """Plan from a validated Tet4Bundle and its Boolean held-axis mask."""
    if fixed.shape != mesh.points.shape or fixed.dtype != np.bool_:
        raise ValueError('band planning requires a Cartesian Boolean restraint mask')
    free = np.flatnonzero(~fixed.ravel())
    n = len(free)
    if not n:
        order = np.empty(0, dtype=np.int64)
        free.setflags(write=False)
        order.setflags(write=False)
        return _BandPlan(free, order, 0, 0, 0)

    occupied, group = np.unique(free // 3, return_inverse=True)
    graph = _free_node_topology(mesh.tetrahedra, len(mesh.points), occupied)
    node_order = _canonical_node_order(graph, mesh.points[occupied], mesh.node_ids[occupied])
    node_rank = np.empty_like(node_order)
    node_rank[node_order] = np.arange(len(node_order))
    order = np.lexsort((free % 3, node_rank[group]))
    # Each node's retained axes are contiguous. The largest index separation
    # in a complete allowed pair of node blocks occurs at an endpoint.
    first = np.full(len(occupied), n, dtype=np.int64)
    last = np.full(len(occupied), -1, dtype=np.int64)
    np.minimum.at(first, group[order], np.arange(n))
    np.maximum.at(last, group[order], np.arange(n))
    i, j = graph.nonzero()  # including each node's diagonal block
    h = int(np.max(last[i] - first[j], initial=0))
    L_plus_U = (2 * n - h) * (h + 1)
    padded = n * (h + 1)
    free.setflags(write=False)
    order.setflags(write=False)
    plan = _BandPlan(free, order, h, L_plus_U, padded)
    if max(L_plus_U, padded) > _MAX_FACTOR_ENTRIES:
        raise _BandBudgetExceeded(plan)
    return plan


def _pack_lower_band(lower, n, h, shift):
    """Represent the provided triangle exactly in LAPACK lower-band layout."""
    diagonal = lower.row - lower.col
    if int(np.max(diagonal, initial=0)) > h:
        raise ValueError('assembled matrix exceeds its predicted topology band')
    band = np.zeros((h + 1, n), dtype=np.float64, order='F')
    band[diagonal, lower.col] = lower.data
    band[0] -= shift
    return band

def _strain_matrix(grad):
    # Engineering shear, C44=C55=C66=mu. Vector order xx, yy, zz, xy, yz, zx.
    b = np.zeros((6, 12))
    x, y, z = grad.T
    b[0, 0::3], b[1, 1::3], b[2, 2::3] = x, y, z
    b[3, 0::3], b[3, 1::3] = y, x
    b[4, 1::3], b[4, 2::3] = z, y
    b[5, 2::3], b[5, 0::3] = x, z
    return b


def _material_tensor(record):
    e, nu = record['young_modulus_pa'], record['poisson_ratio']
    mu = e / (2. * (1. + nu))
    lam = 2. * mu * nu / (1. - 2. * nu)
    c = np.zeros((6, 6))
    c[:3, :3] = lam
    c[np.arange(3), np.arange(3)] += 2. * mu
    c[np.arange(3, 6), np.arange(3, 6)] = mu
    if not np.isfinite(c).all() or mu <= 0.:
        raise ValueError('material stiffness is outside supported numerical range')
    return c


def _shape_gradients_and_volume_m(x, tet, k):
    """Scalar Tet4 gradient rows (1/m) and unsigned cell volume (m³).

    Requires owned geometry already converted to finite metres.
    """
    d = (x[tet[1:]] - x[tet[0]]).T
    scale = np.max(np.abs(d))
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError(f'Tet4 row {k}: invalid geometry after conversion to m')
    d = d / scale
    if np.linalg.cond(d) > _MAX_ELEMENT_CONDITION:
        raise ValueError(f'Tet4 row {k}: element is too ill-conditioned for this solver')
    volume = abs(np.linalg.det(d)) * (scale ** 3) / 6.
    if not np.isfinite(volume) or volume <= 0.:
        raise ValueError(f'Tet4 row {k}: volume is outside supported numerical range')
    corner = np.linalg.inv(d) / scale
    return np.vstack([-corner.sum(axis=0), corner]), volume


@dataclass
class _HomogeneousStaticElasticMesh(Tet4Bundle):
    elastic_tensor_pa: np.ndarray
    elastic_factor: np.ndarray


def _apply_homogeneous_static_material(mesh, material):
    from fibernet.core.material import Material
    if type(material) is not Material or material.stiffness_tensor is None:
        raise ValueError('material_override must be a Material with stiffness_tensor')
    if len(mesh.materials) != 1:
        raise ValueError('stiffness_tensor override requires exactly one material tag')
    raw = np.asarray(material.stiffness_tensor)
    if (np.ma.isMaskedArray(material.stiffness_tensor) or raw.shape != (6, 6)
            or raw.dtype.kind not in 'fiu'):
        raise ValueError('stiffness_tensor must be a real 6x6 array')
    c = np.array(raw, dtype=np.float64, copy=True)
    if raw.dtype.kind in 'iu' and any(int(v)!=int(w) for v,w in zip(raw.flat,c.flat)):
        raise ValueError('stiffness_tensor integers must be exactly representable as binary64')
    if raw.dtype.kind=='f' and raw.dtype.itemsize>8 and not np.array_equal(raw,c.astype(raw.dtype)):
        raise ValueError('stiffness_tensor must be explicitly converted to binary64')
    if not np.isfinite(c).all() or not np.array_equal(c, c.T):
        raise ValueError('stiffness_tensor must be finite and exactly symmetric')
    _check_normal_or_zero(c, 'stiffness_tensor')
    p = [0, 1, 2, 5, 3, 4]
    c = c[np.ix_(p, p)]
    scale=float(np.max(abs(c)))
    if not np.isfinite(scale) or scale<=0:raise ValueError('stiffness_tensor must be positive definite')
    normalized=c/scale
    try:
        factor = np.linalg.cholesky(normalized).T.copy()*math.sqrt(scale)
    except np.linalg.LinAlgError as exc:
        raise ValueError('stiffness_tensor must be positive definite') from exc
    # Normalized spectrum avoids huge finite coefficients being mistaken for
    # meaningful resolved stiffness. The assembly performs its own scale checks.
    lo, hi = np.linalg.eigvalsh(normalized)[[0, -1]]
    if not 0 < hi or lo <= 1e-10 * hi:
        raise ValueError('stiffness_tensor must be positive definite and well conditioned')
    c.setflags(write=False)
    factor.setflags(write=False)
    return _HomogeneousStaticElasticMesh(**vars(mesh), elastic_tensor_pa=c,
                                         elastic_factor=factor)


def _element_kinematics(mesh):
    x = mesh.points * _LENGTH_TO_M[mesh.length_unit]
    if not np.isfinite(x).all():
        raise ValueError('point coordinates in m are outside supported range')
    tensors = (dict.fromkeys(mesh.materials, mesh.elastic_tensor_pa)
               if isinstance(mesh, _HomogeneousStaticElasticMesh) else
               {mid: _material_tensor(record) for mid, record in mesh.materials.items()})
    for k, (tet, mid) in enumerate(zip(mesh.tetrahedra, mesh.material_ids)):
        gradients, volume = _shape_gradients_and_volume_m(x, tet, k)
        b = _strain_matrix(gradients)
        yield tet, b, tensors[int(mid)], volume

def _element_blocks(mesh):
    for tet, b, tensor, volume in _element_kinematics(mesh):
        dofs = (3 * tet[:, None] + np.arange(3)).ravel()
        kc = volume * (b.T @ tensor @ b)
        # Symmetrize once at the numerical boundary; physical operator is symmetric.
        yield dofs, 0.5 * kc + 0.5 * kc.T

def _exact_field_vector(items):
    return [Fraction(*_binary64_ratio(word)) for word in items.view(np.uint64).tolist()]


def _field_products(matrix, vector):
    """Reduce over the last axis and flag products that need exact evaluation."""
    with np.errstate(under='ignore', over='ignore', invalid='ignore'):
        products = matrix * vector
        result = products.sum(axis=-1)
    mag = _magnitude_bits(products)
    nonzero_inputs = (_magnitude_bits(matrix) != 0) & (_magnitude_bits(vector) != 0)
    # Even two exact binary64 significands have at most 106 significant
    # product bits. Cancellation of products >= 2**-900 cannot leave a
    # nonzero subnormal residual, but can produce ordinary rounded zero.
    risky = np.any(nonzero_inputs & (mag < _FIELD_FAST_PRODUCT_MIN_BITS), axis=-1) | ~np.isfinite(result)
    return result, risky


def _field_dot(matrix, vector, exact_vector=None):
    """Small dense products, with exact fallback near under/overflow."""
    result, risky = _field_products(matrix, vector)
    if exact_vector is not None:
        risky[:] = True
    if np.any(risky):
        values = _exact_field_vector(vector) if exact_vector is None else exact_vector
        for i in np.flatnonzero(risky):
            exact = sum(a * v for a, v in zip(_exact_field_vector(matrix[i]), values))
            if 0 < abs(exact) < _MIN_NORMAL_EXACT:
                raise ValueError('nonzero Tet4 cell component outside supported normal binary64 range')
            result[i] = float(exact)
    return result


def _tensor_rows(rows):
    return rows[:, [[0, 3, 5], [3, 1, 4], [5, 4, 2]]]


def _strain_delta(u):
    # Local displacement differences improve translation cancellation.
    with np.errstate(under='ignore', over='ignore'):
        delta = u[..., 1:, :] - u[..., :1, :]
    mag = _magnitude_bits(delta)
    lost = np.any((mag == 0) & (u[..., 1:, :] != u[..., :1, :]))
    risky = (lost or np.any((mag != 0) & (mag < _MIN_NORMAL_BITS))
             or not np.isfinite(delta).all())
    return delta.reshape(u.shape[:-2] + (9,)), risky


def _engineering_strain(b, u):
    delta, risky = _strain_delta(u)
    exact_delta = None
    if risky:
        exact_u = _exact_field_vector(u.ravel())
        exact_delta = [value - exact_u[k % 3]
                       for k, value in enumerate(exact_u[3:])]
    return _field_dot(b[:, 3:], delta, exact_delta)


def _recover_cell_fields(mesh, displacement_m):
    n = len(mesh.cell_ids)
    strain, stress = np.empty((n, 6)), np.empty((n, 6))
    volume = np.empty(n)
    for i, (tet, b, tensor, cell_volume) in enumerate(_element_kinematics(mesh)):
        volume[i] = cell_volume
        engineering = _engineering_strain(b, displacement_m[tet])
        stress[i] = _field_dot(tensor, engineering)
        strain[i] = engineering
    _check_normal_or_zero(volume, 'Tet4 cell volume')
    # Use the same checked tensor conversion as multi-case recovery.
    # The stress is already evaluated from engineering strain, so only
    # the strain shear entries are halved when forming the output tensor.
    # Do not multiply in _tensor_rows: it also lays out stress, whose
    # off-diagonal entries are already physical tensor components.
    _halve_engineering_shear(strain)
    arrays = (mesh.cell_ids, mesh.material_ids, _tensor_rows(strain),
              _tensor_rows(stress), volume)
    for a in arrays:
        a.setflags(write=False)
    return Tet4CellFields(*arrays)


def _assemble(mesh):
    n = len(mesh.tetrahedra)
    # The explicit cap keeps assembly bounded; row/column indexes fit int32.
    rr = np.empty((n, 12, 12), dtype=np.int32)
    cc = np.empty_like(rr)
    vv = np.empty((n, 12, 12), dtype=np.float64)
    for i, (dof, block) in enumerate(_element_blocks(mesh)):
        rr[i], cc[i], vv[i] = dof[:, None], dof[None, :], block
    k = sparse.coo_matrix((vv.ravel(), (rr.ravel(), cc.ravel())),
                          shape=(mesh.points.size, mesh.points.size)).tocsr()
    # COO sums duplicated entries independently; their floating reduction
    # order need not agree in transpose pairs. Re-establish bitwise symmetry
    # for the no-pivot symmetric shifted factorization.
    k = 0.5 * k + 0.5 * k.T
    k.eliminate_zeros()
    if not np.isfinite(k.data).all():
        raise ValueError('assembled sparse stiffness is outside supported numerical range')
    return k

def _checked_normal_rescale(value, mantissa, exponent, label):
    physical = np.ldexp(value * mantissa, exponent)
    _check_normal_or_zero(physical, label)
    if (not np.isfinite(physical).all() or
            np.any((_magnitude_bits(value) != 0) & (_magnitude_bits(physical) == 0))):
        raise ValueError(f'{label} outside supported normal binary64 range')
    return physical

def _factor_band(a, floor, plan):
    order = plan.permutation
    n = len(order)
    h = plan.topology_half_bandwidth
    if n == 0 or not 0 <= h < n:
        raise ValueError('invalid factor band dimensions in structural plan')
    capacity, padded = (2 * n - h) * (h + 1), n * (h + 1)
    if capacity != plan.L_plus_U_capacity or padded != plan.padded_factor_entries:
        raise ValueError('inconsistent structural band capacity')
    if max(capacity, padded) > _MAX_FACTOR_ENTRIES:
        raise _BandBudgetExceeded(plan)
    if a.shape != (n, n) or n != len(plan.free):
        raise ValueError('free equations do not match structural band plan')
    ordered = a[order, :][:, order]
    if (ordered - ordered.T).nnz:
        raise ValueError('banded Tet4 requires exact numerical symmetry')
    lower = sparse.tril(ordered, format='coo')

    def run(shift):
        ab = _pack_lower_band(lower, n, h, shift)
        result = linalg.cholesky_banded(ab, lower=True, overwrite_ab=True, check_finite=True)
        diag = result[0]
        if not np.isfinite(diag).all() or np.min(diag) <= 0.:
            raise ValueError('unsafe banded Tet4 Cholesky diagonal')
        return result

    try:
        test = run(floor)
    except np.linalg.LinAlgError as exc:
        raise ValueError('underconstrained or ill-conditioned Tet4: shifted band floor rejected') from exc
    del test
    try:
        actual = run(0.)
    except np.linalg.LinAlgError as exc:
        raise ValueError('unshifted Tet4 band factorization failed') from exc

    def apply(rhs):
        answer = np.empty_like(rhs)
        answer[order] = linalg.cho_solve_banded((actual, True), rhs[order], check_finite=True)
        return answer

    return apply

def _prepare_fixed_solve(stiffness, plan, *, iterative_factor=None):
    free = plan.free
    if not len(free):
        return None
    reduced = stiffness[free, :][:, free]
    # Scale by a stiffness norm first, then test the spectrum even if all
    # loads are constrained, so a zero RHS cannot conceal a rigid mode.
    kscale = float(np.max(np.abs(reduced.data), initial=0.))
    if not np.isfinite(kscale) or kscale <= 0.:
        raise ValueError('underconstrained Tet4 system: free stiffness has zero scale')
    _check_normal_or_zero(kscale, 'free stiffness scale')
    khat = reduced / kscale
    norm_khat = float(np.asarray(abs(khat).sum(axis=1)).max(initial=0.))
    eps = np.finfo(np.float64).eps
    tolerance = 64. * eps * len(free)
    factor = _factor_band if iterative_factor is None else iterative_factor
    solve = factor(khat, tolerance, plan)
    return kscale, khat, norm_khat, eps, tolerance, solve


def _fixed_solve(stiffness, force, plan, prepared=None, *, iterative_factor=None):
    free = plan.free
    u = np.zeros(force.size)
    if not len(free):
        return u, free, 0., 0., 0., 0.
    rhs = force.ravel()[free]
    if prepared is None:
        factor_kwargs = {} if iterative_factor is None else {"iterative_factor": iterative_factor}
        prepared = _prepare_fixed_solve(stiffness, plan, **factor_kwargs)
    kscale, khat, norm_khat, eps, tolerance, solve = prepared
    fscale = float(np.max(np.abs(rhs)))
    if fscale == 0.:
        return u, free, 0., 0., 0., 0.
    fhat = rhs / fscale
    # A normalized RHS with nonzero components erased by scaling is outside
    # this deliberately bounded solver's supported dynamic range.
    _check_normal_or_zero(fhat, 'normalized free force')
    if np.any((_magnitude_bits(rhs) != 0) & (_magnitude_bits(fhat) == 0)):
        raise ValueError('normalized free force outside supported normal binary64 range')
    uhat = solve(fhat)
    fm, fe = math.frexp(fscale)
    km, ke = math.frexp(kscale)
    u[free] = _checked_normal_rescale(uhat, fm / km, fe - ke, 'displacement')

    # Certify the returned, rescaled displacement, not the ideal internal one.
    actual_uhat = np.ldexp(u[free], ke - fe) * (km / fm)
    internal_hat = khat @ actual_uhat
    residual_hat = internal_hat - fhat
    denominator = norm_khat * np.linalg.norm(actual_uhat, ord=np.inf) + 1.
    backward = float(np.linalg.norm(residual_hat, ord=np.inf) / denominator)
    if not 0. <= backward <= tolerance:
        raise ValueError('Tet4 solve did not meet normalized backward residual criterion')

    # This branch has a represented nonzero free load on an SPD operator,
    # so its work and energy must be strictly positive and agree. A load on
    # supported axes contributes reactions but zero work and is not tested here.
    energy_hat = float(.5 * (actual_uhat @ internal_hat))
    work_hat = float(.5 * (actual_uhat @ fhat))
    if not min(energy_hat, work_hat) > 0.:
        raise ValueError('nonzero free load did not produce positive work and energy')
    relative = abs(energy_hat - work_hat) / max(energy_hat, work_hat)
    if not 0. <= relative <= 4096. * eps * len(free):
        raise ValueError('Tet4 strain energy and half external work do not agree')
    energy, half_work = _checked_normal_rescale(np.array([energy_hat, work_hat]), fm ** 2 / km,
                                          2 * fe - ke, 'positive work/energy')
    return u, free, float(energy), float(half_work), backward, relative

def _checked_products(a, b, label):
    products = a * b
    mag = _magnitude_bits(products)
    if (not np.isfinite(products).all() or np.any((mag != 0) & (mag < _MIN_NORMAL_BITS))
            or np.any((_magnitude_bits(a) != 0) & (_magnitude_bits(b) != 0) & (mag == 0))):
        raise ValueError(f'{label} outside supported normal binary64 range')
    return products


def _checked_action(matrix, vector):
    # Check represented products before SciPy's CSR reduction, whose BLAS/C++
    # operations do not necessarily follow NumPy's Python error state.
    _checked_products(matrix.data, vector[matrix.indices], 'prescribed stiffness action')
    action = matrix @ vector
    _check_normal_or_zero(action, 'prescribed stiffness action')
    if not np.isfinite(action).all():
        raise ValueError('prescribed stiffness action is outside supported numerical range')
    return action


def _prescribed_element_response(mesh, u):
    """Integrate physical cell strain/energy and independently recover Ku."""
    terms = []
    internal = np.zeros(u.shape)
    for row, (tet, b, c, volume) in enumerate(_element_kinematics(mesh)):
        engineering = _engineering_strain(b, u[tet])
        if not np.any(_magnitude_bits(engineering)):
            continue
        stress = _field_dot(c, engineering)
        force = _checked_products(_field_dot(b.T, stress).reshape(4, 3),
                                  volume, 'prescribed internal force')
        internal[tet] += force
        # Independent of assembled K. Sum volumetric/deviatoric squares,
        # avoiding cancellation for the supported negative Poisson ratios.
        if isinstance(mesh, _HomogeneousStaticElasticMesh):
            factor_strain = _field_dot(mesh.elastic_factor, engineering)
            for amplitude in factor_strain:
                if amplitude:
                    a, e = math.frexp(float(amplitude))
                    v, f = math.frexp(float(volume))
                    terms.append(float(_checked_normal_rescale(
                        np.array([a*a*v]), 1., 2*e+f-1,
                        'prescribed anisotropic strain energy')[0]))
            continue
        mu = float(c[3, 3])
        material = mesh.materials[int(mesh.material_ids[row])]
        kappa = material['young_modulus_pa'] / (3.*(1.-2.*material['poisson_ratio']))
        trace = math.fsum(engineering[:3])
        dev = engineering[:3] - trace / 3.
        dev_norm = math.hypot(*dev, *(engineering[3:] / math.sqrt(2.)))
        # Positive weights and amplitudes checked in normalized form.
        for modulus, amplitude in ((mu, dev_norm), (kappa, abs(trace)/math.sqrt(2.))):
            if amplitude:
                if not modulus > 0.:
                    raise ValueError('invalid modulus in prescribed strain energy')
                m1,e1 = math.frexp(modulus)
                m2,e2 = math.frexp(amplitude)
                m3,e3 = math.frexp(float(volume))
                term = float(_checked_normal_rescale(np.array([m1*m2*m2*m3]),
                                                      1.,e1+2*e2+e3,'prescribed strain energy')[0])
                terms.append(term)
    _check_normal_or_zero(internal, 'prescribed internal force')
    return internal.ravel(), math.fsum(terms)


def _prescribed_solve(mesh, k, force, fixed, values, plan, *, prepared=None,
                      iterative_factor=None, recovery=None):
    u = values.copy()
    free = plan.free
    eps = np.finfo(np.float64).eps
    tolerance = 64. * eps * max(1,len(free))
    backward = 0.
    if len(free):
        kf = k[free, :].tocsr()
        coupling = _checked_action(kf, values)
        rhs = force[free] - coupling
        _check_normal_or_zero(rhs, 'prescribed effective free force')
        if prepared is None:
            reduced = kf[:, free]
            kscale = float(np.max(np.abs(reduced.data), initial=0.))
            if not np.isfinite(kscale) or kscale <= 0.:
                raise ValueError('underconstrained Tet4 system: free stiffness has zero scale')
            _check_normal_or_zero(kscale, 'free stiffness scale')
            factor = _factor_band if iterative_factor is None else iterative_factor
            scaled = reduced / kscale
            del reduced
            solve = factor(scaled, tolerance, plan)
            del scaled
        else:
            # Only batch setup with the same owned stiffness and held axes
            # supplies this preparation; each RHS retains the normal checks.
            kscale, _, _, _, _, solve = prepared
        scale = float(np.max(np.abs(rhs), initial=0.))
        if scale:
            fhat = rhs / scale
            _check_normal_or_zero(fhat, 'normalized prescribed effective free force')
            if np.any((_magnitude_bits(rhs) != 0) & (_magnitude_bits(fhat) == 0)):
                raise ValueError('normalized prescribed effective free force outside supported normal binary64 range')
            fm, fe = math.frexp(scale)
            km, ke = math.frexp(kscale)
            u[free] = _checked_normal_rescale(solve(fhat), fm/km, fe-ke, 'displacement')
        del solve
        model_free = _checked_action(kf, u)
        scale = max(float(np.max(np.abs(force[free]), initial=0.)),
                    float(np.max(_checked_action(abs(kf), abs(u)), initial=0.)))
        if scale:
            backward = float(np.max(np.abs(model_free - force[free]), initial=0.) / scale)
        if not 0. <= backward <= tolerance:
            raise ValueError('Tet4 prescribed solve did not meet normalized backward residual criterion')
        # Recovery uses element matrices, not the residual's sparse slice.
        del kf
    displacement = u.reshape(-1, 3)

    def certify(response):
        internal, energy = response
        element_checked = backward
        if len(free) and scale:
            element_backward = float(np.max(np.abs(internal[free] - force[free]), initial=0.) / scale)
            if not 0. <= element_backward <= tolerance:
                raise ValueError('Tet4 prescribed cell forces did not meet normalized backward residual criterion')
            element_checked = max(backward, element_backward)
        # On a driven axis F_c and (Ku-F)_c share the same displacement. Combine
        # them into (Ku)_c * u_c before multiplying; adding independently rounded
        # reaction and load work can erase the real mechanical work.
        terms = [*_checked_products(force[free], u[free], 'prescribed free-force work'),
                 *_checked_products(internal[fixed], u[fixed], 'prescribed held-axis work')]
        # Sum signed contributions first, then halve the combined work.
        work = math.fsum(terms)
        half_work = float(_checked_normal_rescale(np.array([work]), 1., -1,
                                                 'prescribed half external work')[0])
        denominator = max(energy, abs(half_work))
        relative = abs(energy-half_work)/denominator if denominator else 0.
        if not (0. <= relative <= 4096. * eps * u.size and half_work >= 0.):
            raise ValueError('Tet4 prescribed energy and half external work do not agree')
        return u, internal, energy, half_work, element_checked, relative

    if isinstance(mesh, _HomogeneousStaticElasticMesh):
        return certify(_prescribed_element_response(mesh, displacement))
    if recovery is not None:
        return certify(recovery(mesh, displacement))
    from ._tet4_recovery import guarded_banded_response
    try:
        candidate = guarded_banded_response(mesh, displacement)
        if candidate is not None:
            return certify(candidate)
    except (FloatingPointError, ValueError):
        # Unexpected numerical trouble in the vector estimate cannot change
        # banded admission. Certify a new independent scalar recovery.
        pass
    return certify(_prescribed_element_response(mesh, displacement))


def inspect_static_tet4_admission(bundle: Tet4Bundle, *, fixed_dofs_by_id: Mapping,
                                  prescribed_displacements_m_by_id: Mapping | None = None
                                  ) -> Tet4StaticAdmission:
    """Check topology, held axes and factor-entry budget without solving.

    Use the solver's stable-node-ID hold mapping. Returns the same symbolic
    plan's aggregate size and budget even if that plan exceeds the limit.
    Invalid mesh, point/cell counts, or unsupported constraints raise as
    in the solver. No loads are taken, and no stiffness matrix is assembled
    or factored.

    This verifies the input schema and structural checks, not element
    conditioning, material stiffness, or numerical solvability. The
    solver still validates its own inputs when called.
    """
    mesh = _validate_static_mesh(bundle)
    rows = {int(key): row for row, key in enumerate(mesh.node_ids)}
    fixed, _ = _constraint_axes(rows, fixed_dofs_by_id, prescribed_displacements_m_by_id)
    admitted = True
    try:
        with np.errstate(divide='raise', over='raise', invalid='raise'):
            plan = _static_topology_plan(mesh, fixed)
    except _BandBudgetExceeded as exc:
        plan, admitted = exc.plan, False
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
        raise ValueError('Tet4 structural admission could not be safely evaluated') from exc
    return Tet4StaticAdmission(len(mesh.points), len(mesh.tetrahedra), len(plan.free),
                               plan.topology_half_bandwidth, plan.L_plus_U_capacity,
                               plan.padded_factor_entries, _MAX_FACTOR_ENTRIES, admitted)


def solve_static_tet4(bundle: Tet4Bundle, *, forces_by_id: Mapping,
                      fixed_dofs_by_id: Mapping,
                      return_cell_fields: bool = False,
                      prescribed_displacements_m_by_id: Mapping | None = None,
                      solver: str = "banded",
                      material_override: Material | None = None) -> Tet4StaticResult:
    """Solve first-order static elasticity with Cartesian displacement constraints.

    Only the banded single-solve path accepts a homogeneous Material override.
    Its stiffness_tensor in Pa uses order (xx, yy, zz, yz, xz, xy), with
    engineering shear strain and physical shear stress, in global axes.
    For one material tag it replaces only the elastic law, not the metadata.
    The override is not serialized in the mesh bundle; the result includes
    its detached stiffness tensor and ordering. Other solvers do not accept this argument.

    Supply nodal forces in N as three-component vectors keyed by stable node
    ID. Holds map stable node IDs to sequences of distinct 'x', 'y' or 'z'
    axes. Optionally prescribe signed global xyz components in metres as
    {node_id: {axis: value}}. The two mappings cannot hold the same axis.
    Unlisted forces are zero and unlisted axes are free. Geometry
    follows the bundle's length unit; its elastic moduli are in Pa.

    Returns SI displacement, reaction, and energy in a detached result, in
    the order of the bundle's node IDs. Unsupported geometry, singular or
    poorly conditioned equations, or an exceeded resource limit raise
    ValueError. Does not solve beam, nonlinear, or time-dependent mechanics.

    The default solver="banded" preserves the direct solver and its limits.
    Choose solver="amg-cg" for one larger face-connected solid with the
    optional solid-iterative extra. This path checks the restraints,
    residual and work/energy, including independent cell-force recovery
    for prescribed motion. It does not use the direct solver's
    shifted-band conditioning test.

    With return_cell_fields=True, also recover one constant strain tensor,
    tensile-positive Cauchy stress tensor (Pa) and volume (m³) per validated
    cell. This is an element-wise diagnostic, not a peak stress estimate.
    """
    if not isinstance(return_cell_fields, bool):
        raise TypeError('return_cell_fields must be a bool')
    if not isinstance(solver, str) or solver not in ('banded','amg-cg'):
        raise ValueError('Tet4 static solver must be banded or amg-cg')
    if solver == 'amg-cg':
        if material_override is not None:
            raise ValueError('stiffness_tensor override is unavailable for amg-cg')
        return _solve_static_amg(bundle, forces_by_id, fixed_dofs_by_id,
                                 return_cell_fields, prescribed_displacements_m_by_id)
    mesh = _validate_static_mesh(bundle)
    if material_override is not None:
        mesh = _apply_homogeneous_static_material(mesh, material_override)
        result = _solve_static_validated(mesh, forces_by_id, fixed_dofs_by_id,
                                         return_cell_fields, prescribed_displacements_m_by_id)
        inv = [0,1,2,4,5,3]
        c = mesh.elastic_tensor_pa[np.ix_(inv,inv)]
        owned = np.frombuffer(c.tobytes(), dtype=np.float64).reshape((6,6))
        return Tet4HomogeneousTensorResult(**vars(result), stiffness_tensor_Pa=owned)
    return _solve_static_validated(mesh, forces_by_id, fixed_dofs_by_id,
                                   return_cell_fields, prescribed_displacements_m_by_id)


def _owned_amg_mesh(bundle):
    from fibernet.sim._tet4_amg import topology_parents
    if not isinstance(bundle, Tet4Bundle):
        raise TypeError('expected a Tet4Bundle')
    if (_row_count(bundle.points, 'points') > 60_000 or
            _row_count(bundle.tetrahedra, 'tetrahedra') > _MAX_AMG_TETS):
        raise ValueError('iterative Tet4 mechanics mesh limits')
    mesh = _validate(bundle.points, bundle.tetrahedra, bundle.node_ids, bundle.cell_ids,
                     bundle.material_ids, bundle.materials, bundle.length_unit)
    return mesh, topology_parents(mesh.tetrahedra)


def _assemble_amg_system(mesh, fixed, parent):
    from fibernet.sim._tet4_amg import IterativePlan, chunked_assembly, factor_constructor
    if _check_rigid_modes(mesh, fixed, parent=parent) != 1:
        raise ValueError('iterative Tet4 mechanics requires one face-connected solid')
    if any(not (1e3 <= m['young_modulus_pa'] <= 1e13 and -.95 <= m['poisson_ratio'] <= .495)
           for m in mesh.materials.values()):
        raise ValueError('material is outside the iterative Tet4 mechanics range')
    plan = IterativePlan(np.flatnonzero(~fixed.ravel()))
    try:
        with np.errstate(divide='raise', over='raise', invalid='raise'):
            factor = factor_constructor(mesh.points, plan.free)
            stiffness = chunked_assembly(mesh)
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
        raise ValueError('could not safely prepare iterative Tet4 mechanics') from exc
    return plan, stiffness, factor


def _solve_static_amg(bundle, forces, fixed_axes, return_cell_fields, prescribed):
    from fibernet.sim._tet4_amg import batched_response
    mesh, parent = _owned_amg_mesh(bundle)
    force, fixed, imposed = _loads_and_constraints(mesh, forces, fixed_axes, prescribed)
    plan, stiffness, factor = _assemble_amg_system(mesh, fixed, parent)
    return _solve_assembled_static(
        mesh, force, fixed, imposed, return_cell_fields, plan, stiffness,
        iteration_options={'iterative_factor': factor, 'recovery': batched_response})


def _owned_static_mesh(bundle):
    # _validate creates an owned snapshot of the geometry, IDs and materials.
    if not isinstance(bundle, Tet4Bundle):
        raise TypeError('expected a Tet4Bundle')
    if (_row_count(bundle.points, 'points') > _MAX_POINTS or
            _row_count(bundle.tetrahedra, 'tetrahedra') > _MAX_TETS):
        raise ValueError(f'Tet4 solve is limited to {_MAX_POINTS} nodes and {_MAX_TETS} cells')
    return _validate(bundle.points, bundle.tetrahedra, bundle.node_ids, bundle.cell_ids,
                     bundle.material_ids, bundle.materials, bundle.length_unit)


def _validate_static_mesh(bundle):
    mesh = _owned_static_mesh(bundle)
    _validate_topology(mesh.tetrahedra)
    return mesh


def _static_topology_plan(mesh, fixed):
    _check_rigid_modes(mesh, fixed)
    return _plan_band(mesh, fixed)


def _solve_static_validated(mesh, forces_by_id, fixed_dofs_by_id, return_cell_fields,
                            prescribed_displacements_m_by_id=None):
    force, fixed, prescribed = _loads_and_constraints(
        mesh, forces_by_id, fixed_dofs_by_id, prescribed_displacements_m_by_id)
    try:
        with np.errstate(divide='raise', over='raise', invalid='raise'):
            plan = _static_topology_plan(mesh, fixed)
            k = _assemble(mesh)
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
        raise ValueError('Tet4 numerical solve could not be safely evaluated') from exc
    return _solve_assembled_static(mesh, force, fixed, prescribed, return_cell_fields, plan, k)


def _solve_assembled_static(mesh, force, fixed, prescribed, return_cell_fields, plan, k,
                            *, prepared=None, detach_shared=False, iteration_options=None):
    iteration_options = {} if iteration_options is None else iteration_options
    factor_kwargs = ({'iterative_factor': iteration_options['iterative_factor']}
                     if iteration_options else {})
    try:
        with np.errstate(divide='raise', over='raise', invalid='raise'):
            if prescribed is None:
                u, free, energy, half_work, backward, relative = _fixed_solve(k, force, plan, prepared, **factor_kwargs)
                internal = k @ u
            else:
                u, internal, energy, half_work, backward, relative = _prescribed_solve(
                    mesh, k, force.ravel(), fixed.ravel(), prescribed, plan,
                    prepared=prepared, **iteration_options)
                free = plan.free
            if not np.isfinite(internal).all():
                raise ValueError('internal nodal forces are outside supported numerical range')
            residual = internal.reshape(fixed.shape) - force
            reactions = np.where(fixed, residual, 0.)
            worst_residual = float(np.max(np.abs(residual.ravel()[free]), initial=0.))
            _check_normal_or_zero(reactions, 'support reaction')
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
        raise ValueError('Tet4 numerical solve could not be safely evaluated') from exc
    if not np.isfinite([energy, half_work, worst_residual, backward, relative]).all() or energy < 0.:
        raise ValueError('Tet4 energy state is outside supported numerical range')
    u = u.reshape(fixed.shape)
    fields = None
    if return_cell_fields:
        try:
            with np.errstate(divide='raise', over='raise', invalid='raise'):
                fields = _recover_cell_fields(mesh, u)
        except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            raise ValueError('Tet4 cell fields could not be safely evaluated') from exc
    node_ids = mesh.node_ids
    if detach_shared:
        node_ids = node_ids.copy()
        fixed = fixed.copy()
        if fields is not None:
            cell_ids = fields.cell_ids.copy()
            material_ids = fields.material_ids.copy()
            for ids in (cell_ids, material_ids):
                ids.setflags(write=False)
            fields = replace(fields, cell_ids=cell_ids, material_ids=material_ids)
    for array in (node_ids, u, reactions, fixed):
        array.setflags(write=False)
    return Tet4StaticResult(node_ids, u, reactions, fixed, energy, half_work,
                            worst_residual, backward, relative, fields)


def solve_static_tet4_load_cases(bundle: Tet4Bundle, *, force_cases: Union[list, tuple],
                                fixed_dofs_by_id: Mapping,
                                solver: str = 'banded',
                                return_cell_fields: bool = False,
                                prescribed_displacement_cases_m_by_id: Union[list, tuple, None] = None,
                                ) -> tuple[Tet4StaticResult, ...]:
    """Solve ordered load cases on one unchanged elastic Tet4 system.

    Without prescribed motion, supply 1–8 force cases as before. Each case
    is a stable-node-ID mapping of Cartesian (Fx, Fy, Fz) in N; unlisted
    loads are zero. Geometry follows the bundle length unit; moduli are Pa.

    With the banded solver, optionally supply 1–48 prescribed displacement
    maps in metres, in the same order and with the same length as force_cases.
    Each map follows solve_static_tet4; use an empty force map for a pure
    motion case. The union of prescribed axes and shared zero-fixed axes
    must be identical in all cases, including held axes prescribed as zero.
    Empty displacement maps do not raise the force-only limit of eight.
    Geometry and material do not vary with the case.

    Return a tuple of detached results in case order. Validate every force
    mapping before assembly, and return no partial results on failure.
    Perform one system setup, with no retained factor or cache. The default
    banded solver keeps its single-case limits. Opt in to solver="amg-cg"
    for larger solids with the solid-iterative extra; all nonzero free-load
    cases have individual CG and numerical checks with one shared hierarchy.
    With return_cell_fields=True, also return detached element strain,
    tensile-positive Cauchy stress (Pa) and volume (m³) per case. Across all
    cases a combined limit of 600,000 cell results applies to this option.
    No file export, AMG prescribed batches, or persistent factor cache.
    """
    if not isinstance(return_cell_fields, bool):
        raise TypeError('return_cell_fields must be a bool')
    if not isinstance(solver, str) or solver not in ('banded','amg-cg'):
        raise ValueError('Tet4 static solver must be banded or amg-cg')
    use_motion = prescribed_displacement_cases_m_by_id is not None
    maximum = 48 if use_motion else 8
    if type(force_cases) not in (tuple, list) or not 1 <= len(force_cases) <= maximum:
        raise ValueError(f'force_cases must be an ordered list or tuple of 1 to {maximum} mappings')
    cases = tuple(force_cases)
    iterative = solver == 'amg-cg'
    if use_motion:
        if iterative:
            raise ValueError('Tet4 prescribed displacement batches require the banded solver')
        if (type(prescribed_displacement_cases_m_by_id) not in (tuple, list)
                or len(prescribed_displacement_cases_m_by_id) != len(cases)):
            raise ValueError('prescribed displacement cases must match force_cases in count')
        motions = tuple(prescribed_displacement_cases_m_by_id)
        if any(not isinstance(case, Mapping) for case in motions):
            raise ValueError('each prescribed displacement case must be a stable-node-ID mapping')
    else:
        motions = (None,) * len(cases)
    if iterative:
        mesh, parent = _owned_amg_mesh(bundle)
    else:
        mesh = _validate_static_mesh(bundle)
    if return_cell_fields and len(cases) * len(mesh.cell_ids) > 600_000:
        raise ValueError('Tet4 load cases are limited to 600,000 combined cell results')
    rows = {int(key): row for row, key in enumerate(mesh.node_ids)}
    if use_motion:
        constraints = [_constraint_axes(rows, fixed_dofs_by_id, motion) for motion in motions]
        fixed = constraints[0][0]
        if any(not np.array_equal(mask, fixed) for mask, _ in constraints[1:]):
            raise ValueError('Tet4 prescribed displacement cases must hold identical Cartesian axes')
        if len(cases) > 8 and np.array_equal(
                fixed, _fixed_axes(rows, fixed_dofs_by_id, require_support=False)):
            raise ValueError('force_cases must contain 1 to 8 mappings without prescribed axes')
        values = [value for _, value in constraints]
    else:
        fixed = _fixed_axes(rows, fixed_dofs_by_id)
        values = motions
    forces = []
    for mapping in cases:
        force = _nodal_forces(rows, mapping)
        _check_normal_or_zero(force, 'nodal force')
        forces.append(force)
    if iterative:
        plan, k, factor = _assemble_amg_system(mesh, fixed, parent)
    try:
        with np.errstate(divide='raise', over='raise', invalid='raise'):
            if iterative:
                prepared = _prepare_fixed_solve(k, plan, iterative_factor=factor)
            else:
                plan = _static_topology_plan(mesh, fixed)
                k = _assemble(mesh)
                prepared = _prepare_fixed_solve(k, plan)
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
        raise ValueError('Tet4 numerical solve could not be safely evaluated') from exc
    shared_fields = return_cell_fields and len(forces) > 1
    results = tuple(_solve_assembled_static(mesh, force, fixed, prescribed,
                                            return_cell_fields and not shared_fields, plan, k,
                                            prepared=prepared, detach_shared=True)
                    for force, prescribed in zip(forces, values))
    if not shared_fields:
        return results
    try:
        with np.errstate(divide='raise', over='raise', invalid='raise'):
            fields = _recover_load_case_fields(mesh, results)
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
        raise ValueError('Tet4 cell fields could not be safely evaluated') from exc
    return tuple(replace(result, cell_fields=value) for result, value in zip(results, fields))


def _recover_load_case_fields(mesh, results):
    # Never cache the element matrices for the whole mesh. Each matrix is used
    # on every displacement once, and scratch is at most 256 cells per case.
    count, n = len(results), len(mesh.cell_ids)
    strain = tuple(np.empty((n, 3, 3)) for _ in results)
    stress = tuple(np.empty((n, 3, 3)) for _ in results)
    volume = np.empty(n)
    displacements = tuple(result.displacement_m for result in results)
    chunk = min(256, n)
    local_strain = np.empty((count, chunk, 6))
    local_stress = np.empty_like(local_strain)
    for cell, (tet, b, tensor, cell_volume) in enumerate(_element_kinematics(mesh)):
        volume[cell] = cell_volume
        i = cell % chunk
        local = np.stack([u[tet] for u in displacements])
        delta, risky = _strain_delta(local)
        if not risky:
            engineering, need_exact = _field_products(b[None, :, 3:], delta[:, None, :])
            risky = np.any(need_exact)
        if not risky:
            physical, need_exact = _field_products(tensor[None, :, :], engineering[:, None, :])
            risky = np.any(need_exact)
        if risky:
            # Reuse scalar exact arithmetic and original case order.
            for k, u in enumerate(local):
                engineering = _engineering_strain(b, u)
                local_stress[k, i] = _field_dot(tensor, engineering)
                local_strain[k, i] = engineering
        else:
            local_strain[:, i], local_stress[:, i] = engineering, physical
        if i + 1 == chunk or cell + 1 == n:
            sl = slice(cell - i, cell + 1)
            for k in range(count):
                part = local_strain[k, :i + 1]
                _halve_engineering_shear(part)
                strain[k][sl] = _tensor_rows(part)
                stress[k][sl] = _tensor_rows(local_stress[k, :i + 1])
    _check_normal_or_zero(volume, 'Tet4 cell volume')
    fields = []
    for strain_case, stress_case in zip(strain, stress):
        arrays = (mesh.cell_ids.copy(), mesh.material_ids.copy(), strain_case,
                  stress_case, volume.copy())
        for array in arrays:
            array.setflags(write=False)
        fields.append(Tet4CellFields(*arrays))
    return tuple(fields)


def _halve_engineering_shear(rows):
    # A nonzero shear may underflow when halved, including with FTZ enabled.
    bits = _magnitude_bits(rows[:, 3:])
    if np.any((bits != 0) & (bits < 2 * _MIN_NORMAL_BITS)):
        raise ValueError('nonzero Tet4 cell strain outside supported normal binary64 range')
    rows[:, 3:] *= 0.5


_SYMMETRIC_ENERGY_TERMS = ((0, 0, 0), (1, 1, 0), (2, 2, 0),
                           (0, 1, 1), (0, 2, 1), (1, 2, 1))


def _tet4_cell_strain_energy(volume, strain, stress):
    """Evaluate validated symmetric binary64 tensors with one final rounding."""
    total = power = 0
    for row, column, extra in _SYMMETRIC_ENERGY_TERMS:
        a, b = float(strain[row, column]), float(stress[row, column])
        if not a or not b:
            continue
        na, da = a.as_integer_ratio()
        nb, db = b.as_integer_ratio()
        shift = da.bit_length() + db.bit_length() - 2
        numerator = (na * nb) << extra  # Count both off-diagonal entries.
        if shift > power:
            total <<= shift - power
            power = shift
        total += numerator << (power - shift)
    # Denominators are powers of two; the bit length also accounts for /2.
    numerator, denominator = float(volume).as_integer_ratio()
    total *= numerator
    power += denominator.bit_length()
    # Check against the smallest normal binary64 before rounding.
    if total < 0 or (total and total.bit_length() <= power - 1022):
        raise ValueError("nonphysical or nonnormal cell strain energy")
    return total / (1 << power)
