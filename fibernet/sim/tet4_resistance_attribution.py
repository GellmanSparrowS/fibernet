# SPDX-License-Identifier: MIT
"""Separate shape and scalar conductivity changes in two-terminal DC."""
from dataclasses import dataclass, replace
from math import fsum, isfinite, log, log1p

import numpy as np

from ..io.tet4_meshio import Tet4Bundle, _integers, _points, _validate
from . import tet4
from .tet4_dc import _table, solve_dc_tet4

__all__ = [
    "Tet4ResistanceAttribution", "compare_tet4_resistance",
    "Tet4GeometricResistanceSensitivity", "tet4_geometric_resistance_sensitivity",
    "Tet4ResistanceSensitivity", "tet4_resistance_sensitivity",
]


@dataclass(frozen=True)
class Tet4ResistanceAttribution:
    """Two-terminal resistances for four cases and their log-ratio attribution."""

    reference_ohm: float
    shape_only_ohm: float
    material_only_ohm: float
    combined_ohm: float
    shape_log_ratio: float
    material_log_ratio: float
    interaction_log_ratio: float
    combined_log_ratio: float


def _log_ratio(value, base):
    difference = value - base
    if abs(difference) <= .5 * base:
        return log1p(difference / base)
    return log(value) - log(base)


def _orientations(points, cells):
    for start in range(0, len(cells), 4096):
        c = cells[start:start + 4096]
        edges = points[c[:, 1:]] - points[c[:, :1]]
        scale = np.max(np.abs(edges), axis=(1, 2))
        if np.any(scale == 0.):
            raise ValueError("DC geometry contains a collapsed cell")
        sign = np.linalg.slogdet(edges / scale[:, None, None])[0]
        if not np.all((sign == 1.) | (sign == -1.)):
            raise ValueError("DC geometry contains a collapsed cell")
        yield sign


def _aligned_displacements_m(mesh, displacement_m, node_ids, n, *, name="displacement_m"):
    ids = _integers(node_ids, (n,), "displacement node_ids", unique=True).astype(np.uint64)
    # Validated IDs are nonnegative. Keep both lookup operands integral:
    # mixing uint64 with int64 promotes some NumPy comparisons to binary64.
    mesh_ids = mesh.node_ids.astype(np.uint64, copy=False)
    order = np.argsort(ids)
    sorted_ids = ids[order]
    if not np.array_equal(sorted_ids, np.sort(mesh_ids)):
        raise ValueError("displacement node IDs must match the Tet4 mesh")
    if tet4._row_count(displacement_m, name) != n:
        raise ValueError(f"{name} must contain one row per node")
    return _points(displacement_m)[order[np.searchsorted(sorted_ids, mesh_ids)]]


def compare_tet4_resistance(
    bundle, displacement_m, *, node_ids, reference_conductivity_S_per_m_by_material,
    changed_conductivity_S_per_m_by_material, electrode_voltage_V_by_id, solver="banded",
):
    """Compare DC on one Tet4 topology across shape and conductivity changes.

    Displacements are in metres and may be supplied in any order with matching
    stable node IDs. Each conductivity table supplies a positive isotropic
    S/m value for every material. Exactly two electrode voltages are required.
    The geometry and material input can come from a mechanics solver and a
    constitutive law; neither is inferred or solved here. The interaction is
    the finite joint log change minus the separate shape and material changes.
    Contact topology and electrode membership remain fixed. The orientation
    check does not certify absence of intersections between different cells.
    """
    if not isinstance(bundle, Tet4Bundle):
        raise TypeError("expected a Tet4Bundle")
    if not isinstance(solver, str) or solver not in ("banded", "cg"):
        raise ValueError("DC solver must be banded or cg")
    n = tet4._row_count(bundle.points, "points")
    e = tet4._row_count(bundle.tetrahedra, "tetrahedra")
    max_n, max_e = (1024, 8000) if solver == "banded" else (60_000, 200_000)
    if not (4 <= n <= max_n and 1 <= e <= max_e):
        raise ValueError("DC attribution mesh limits")
    mesh = _validate(bundle.points, bundle.tetrahedra, bundle.node_ids,
                     bundle.cell_ids, bundle.material_ids, bundle.materials, bundle.length_unit)
    u = _aligned_displacements_m(mesh, displacement_m, node_ids, n)
    ref_sig = _table(reference_conductivity_S_per_m_by_material, set(mesh.materials),
                     1e-6, 1e6, "reference conductivity", True)
    new_sig = _table(changed_conductivity_S_per_m_by_material, set(mesh.materials),
                     1e-6, 1e6, "changed conductivity", True)
    electrodes = _table(electrode_voltage_V_by_id, set(map(int, mesh.node_ids)),
                        -100., 100., "electrode voltage")
    levels = sorted(set(electrodes.values()))
    if len(levels) != 2 or levels[1] - levels[0] < 1e-6:
        raise ValueError("DC attribution needs exactly two distinct electrode voltages")
    span = levels[1] - levels[0]
    high = np.asarray([electrodes.get(int(key)) == levels[1] for key in mesh.node_ids])
    scale = tet4._LENGTH_TO_M[mesh.length_unit]
    with np.errstate(over="ignore", invalid="ignore"):
        moved = mesh.points + u / scale
    if not np.isfinite(moved).all() or np.max(np.abs(moved * scale), initial=0.) > 1.:
        raise ValueError("deformed DC geometry exceeds the finite coordinate limit")
    shape_changed = not np.array_equal(moved, mesh.points)
    material_changed = ref_sig != new_sig
    if shape_changed:
        for a, b in zip(_orientations(mesh.points, mesh.tetrahedra),
                        _orientations(moved, mesh.tetrahedra)):
            if not np.array_equal(a, b):
                raise ValueError("deformation reverses a tetrahedron")
    deformed = replace(mesh, points=moved) if shape_changed else mesh

    def resistance(m, conductivity):
        dc = solve_dc_tet4(m, conductivity_S_per_m_by_material=conductivity,
                           electrode_voltage_V_by_id=electrodes, solver=solver)
        if not np.array_equal(dc.node_ids, mesh.node_ids):
            raise ValueError("DC output must preserve the mesh node IDs")
        current = fsum(dc.electrode_current_into_solid_A[high])
        if not current > 0.:
            raise ValueError("the two terminal levels do not carry a positive current")
        value = span / current
        if not isfinite(value) or value <= 0.:
            raise ValueError("terminal resistance is outside the finite range")
        return value

    r0 = resistance(mesh, ref_sig)
    rg = resistance(deformed, ref_sig) if shape_changed else r0
    rm = resistance(mesh, new_sig) if material_changed else r0
    rj = resistance(deformed, new_sig) if shape_changed and material_changed else (
        rg if shape_changed else rm
    )
    a, b, c = (_log_ratio(v, r0) for v in (rg, rm, rj))
    return Tet4ResistanceAttribution(r0, rg, rm, rj, a, b, fsum((c, -a, -b)), c)


def _power_weighted_strain(points_m, cells, displacement_m, current, power_w,
                           *, strict_weighting=False):
    """Return bounded, power-weighted strain terms on verified reference rows."""
    stretch = []
    contraction = []
    if not (np.isfinite(current).all() and np.isfinite(power_w).all() and
            np.all(power_w >= 0.)):
        raise ValueError("Expected finite current and nonnegative cell power")
    for start in range(0, len(cells), 4096):
        sl = slice(start, start + 4096)
        tet = cells[sl]
        x = points_m[tet[:, 1:]] - points_m[tet[:, :1]]
        scale = np.max(np.abs(x), axis=(1, 2))
        if np.any(scale < 1e-12):
            raise ValueError("Cell is outside the reference geometry scale")
        shape = x / scale[:, None, None]
        if np.any(np.linalg.cond(shape) > 1e6):
            raise ValueError("Cell shape is outside the reference geometry range")
        du = displacement_m[tet[:, 1:]] - displacement_m[tet[:, :1]]
        gradient_transpose = np.linalg.solve(shape, du / scale[:, None, None])
        # For trace and n^T * grad(u) * n, the antisymmetric part vanishes.
        j = current[sl]
        magnitude_scale = np.max(np.abs(j), axis=1, keepdims=True)
        q = np.divide(j, magnitude_scale, out=np.zeros_like(j), where=magnitude_scale > 0.)
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        direction = np.divide(q, norm, out=np.zeros_like(q), where=norm > 0.)
        w = power_w[sl]
        if np.any(w[norm[:, 0] == 0.] != 0.):
            raise ValueError("Zero-current cells must have zero Joule power")
        along = np.einsum("ni,nij,nj->n", direction, gradient_transpose, direction)
        across = np.trace(gradient_transpose, axis1=1, axis2=2) - along
        weighted_along, weighted_across = w * along, w * across
        if strict_weighting and (
            np.any((w != 0.) & (along != 0.) & (weighted_along == 0.))
            or np.any((w != 0.) & (across != 0.) & (weighted_across == 0.))
        ):
            raise ValueError("geometry weight product underflow")
        stretch.append(fsum(weighted_along))
        contraction.append(-fsum(weighted_across))
    return fsum(stretch), fsum(contraction)


@dataclass(frozen=True)
class Tet4GeometricResistanceSensitivity:
    """Reference resistance and directional derivatives of log(R)."""

    reference_ohm: float
    current_aligned_log_derivative: float
    transverse_log_derivative: float

    @property
    def log_derivative(self):
        return fsum((self.current_aligned_log_derivative, self.transverse_log_derivative))


def tet4_geometric_resistance_sensitivity(
    bundle, displacement_direction_m, *, node_ids, conductivity_S_per_m_by_material,
    electrode_voltage_V_by_id, solver="banded",
):
    """Differentiate log(R) at x(t)=x(0)+t*u for a dimensionless parameter t.

    Supply u in metres, matched by exact stable node IDs in any order. This
    fixed-voltage, two-terminal derivative isolates geometry; conductivities
    and electrode membership do not change. Reference cells must have local
    geometry condition number at most 1e6. No load equilibrium, finite
    deformed mesh, or material response is inferred by this calculation.
    """
    geometry, _ = _resistance_sensitivity(
        bundle, displacement_direction_m, node_ids, conductivity_S_per_m_by_material,
        electrode_voltage_V_by_id, solver, None,
    )
    return geometry


@dataclass(frozen=True)
class Tet4ResistanceSensitivity:
    """Geometry and per-material contributions to the derivative of log(R)."""

    geometry: Tet4GeometricResistanceSensitivity
    material_log_derivatives: tuple[tuple[int, float], ...]

    @property
    def material_log_derivative(self):
        return fsum(value for _, value in self.material_log_derivatives)

    @property
    def log_derivative(self):
        return fsum((self.geometry.current_aligned_log_derivative,
                     self.geometry.transverse_log_derivative,
                     *(value for _, value in self.material_log_derivatives)))


def tet4_resistance_sensitivity(
    bundle, displacement_direction_m, *, node_ids, conductivity_S_per_m_by_material,
    log_conductivity_derivative_by_material, electrode_voltage_V_by_id, solver="banded",
):
    """Return the shape and conductivity contributions from one reference DC solve.

    Displacement directions in metres are aligned by stable node ID. For the
    same dimensionless path parameter, provide d(log(sigma))/dt for each
    material (finite values between -1e6 and +1e6). Positive rates decrease
    terminal resistance, weighted by
    each material's reference Joule-power share. The result lists
    (material ID, log-resistance derivative) in ascending ID order. Electrode
    membership and voltages stay fixed; no constitutive law is inferred.
    """
    if log_conductivity_derivative_by_material is None:
        raise ValueError("expected log conductivity derivative mapping")
    geometry, material = _resistance_sensitivity(
        bundle, displacement_direction_m, node_ids, conductivity_S_per_m_by_material,
        electrode_voltage_V_by_id, solver, log_conductivity_derivative_by_material,
    )
    return Tet4ResistanceSensitivity(geometry, material)


def _resistance_sensitivity(bundle, displacement_direction_m, node_ids, conductivity_S_per_m_by_material,
                            electrode_voltage_V_by_id, solver, material_rate):
    if not isinstance(bundle, Tet4Bundle):
        raise TypeError("expected a Tet4Bundle")
    if not isinstance(solver, str) or solver not in ("banded", "cg"):
        raise ValueError("DC solver must be banded or cg")
    n = tet4._row_count(bundle.points, "points")
    e = tet4._row_count(bundle.tetrahedra, "tetrahedra")
    max_n, max_e = (1024, 8000) if solver == "banded" else (60_000, 200_000)
    if not (4 <= n <= max_n and 1 <= e <= max_e):
        raise ValueError("DC sensitivity mesh limits")
    mesh = _validate(bundle.points, bundle.tetrahedra, bundle.node_ids,
                     bundle.cell_ids, bundle.material_ids, bundle.materials, bundle.length_unit)
    u = _aligned_displacements_m(mesh, displacement_direction_m, node_ids, n,
                                 name="displacement_direction_m")
    conductivity = _table(conductivity_S_per_m_by_material, set(mesh.materials),
                          1e-6, 1e6, "DC conductivity", True)
    rates = None if material_rate is None else _table(
        material_rate, set(mesh.materials), -1e6, 1e6,
        "log conductivity derivative", True,
    )
    electrodes = _table(electrode_voltage_V_by_id, set(map(int, mesh.node_ids)),
                        -100., 100., "electrode voltage")
    levels = sorted(set(electrodes.values()))
    if len(levels) != 2 or levels[1] - levels[0] < 1e-6:
        raise ValueError("DC sensitivity needs exactly two distinct electrode voltages")
    span = levels[1] - levels[0]
    high = np.asarray([electrodes.get(int(key)) == levels[1] for key in mesh.node_ids])
    dc = solve_dc_tet4(mesh, conductivity_S_per_m_by_material=conductivity,
                       electrode_voltage_V_by_id=electrodes, solver=solver)
    if not (np.array_equal(dc.node_ids, mesh.node_ids) and np.array_equal(dc.cell_ids, mesh.cell_ids)):
        raise ValueError("DC output must preserve the mesh node and cell IDs")
    current = fsum(dc.electrode_current_into_solid_A[high])
    power = fsum(dc.joule_power_W_by_cell)
    if current <= 0. or power <= 0. or not np.isclose(power, current * span, rtol=3e-8, atol=0.):
        raise ValueError("reference electrode current and cell power disagree")
    resistance = span / current
    if not isfinite(resistance) or resistance <= 0.:
        raise ValueError("terminal resistance is outside the finite range")
    points_m = mesh.points * tet4._LENGTH_TO_M[mesh.length_unit]
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        try:
            # Normalize before multiplying by strain. Small but normal
            # directions can otherwise underflow when weighted in watts.
            cell_power = dc.joule_power_W_by_cell
            weights = cell_power / power
            if np.any((cell_power > 0.) & (weights < np.finfo(np.float64).tiny)):
                raise ValueError("reference power weights outside the normal range")
            normalized = _power_weighted_strain(
                points_m, mesh.tetrahedra, u, dc.current_density_A_per_m2, weights,
                strict_weighting=True,
            )
            total = fsum(normalized)
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("geometry derivative outside the finite range") from exc
    if not all(map(isfinite, (*normalized, total))):
        raise ValueError("geometry derivative outside the finite range")
    geom = Tet4GeometricResistanceSensitivity(resistance, *normalized)
    if rates is None:
        return geom, ()
    order = np.argsort(mesh.material_ids, kind="stable")
    mids, begin = np.unique(mesh.material_ids[order], return_index=True)
    end = np.r_[begin[1:], len(order)]
    terms = []
    for mid, a, b in zip(mids, begin, end):
        mid = int(mid)
        share = fsum(weights[order[a:b]])
        rate = rates[mid]
        term = -share * rate
        if not isfinite(term) or (share > 0. and rate != 0. and term == 0.):
            raise ValueError("material derivative outside the finite range")
        terms.append((mid, term))
    try:
        total = fsum((*normalized, *(value for _, value in terms)))
    except OverflowError as exc:
        raise ValueError("combined derivative outside the finite range") from exc
    if not isfinite(total):
        raise ValueError("combined derivative outside the finite range")
    return geom, tuple(terms)

def _finite_geometry_power_distribution(points0_m, points1_m, cells, before, after, conductivity):
    """Cellwise v1ᵀ(K1−K0)v0 for two states of one verified, matched DC solve."""
    if not np.array_equal(before.electrode_mask, after.electrode_mask) or not np.array_equal(
        before.voltage_V[before.electrode_mask], after.voltage_V[after.electrode_mask]
    ):
        raise ValueError("Finite power attribution requires unchanged electrodes")
    conductivity = np.asarray(conductivity, dtype=float)
    if (conductivity.shape not in ((), (len(cells),)) or
            not np.isfinite(conductivity).all() or np.any(conductivity <= 0)):
        raise ValueError("Expected positive finite scalar or cell-aligned conductivity")
    emit = np.empty(len(cells), dtype=float)
    u0, u1 = before.centered_voltage_V, after.centered_voltage_V
    for start in range(0, len(cells), 4096):
        span = slice(start, start + 4096)
        c = cells[span]
        sigma = conductivity[span] if conductivity.ndim else conductivity
        volt = np.stack((u0[c], u1[c]), axis=2)
        differences = volt[:, 1:] - volt[:, :1]
        q = []
        signs = []
        for points in (points0_m, points1_m):
            xyz = points[c]
            edge = xyz[:, 1:] - xyz[:, :1]
            signed_volume = np.linalg.det(edge) / 6.
            sign = np.sign(signed_volume)
            signs.append(sign)
            if np.any(sign == 0.):
                raise ValueError("Finite power attribution found a collapsed cell")
            field = np.linalg.solve(edge, differences)
            q.append(sigma * abs(signed_volume) *
                     np.einsum("ij,ij->i", field[:, :, 0], field[:, :, 1]))
        if not np.array_equal(*signs):
            raise ValueError("Finite power attribution found a reversed cell")
        emit[span] = q[1] - q[0]
    if not np.isfinite(emit).all():
        raise ValueError("Finite power attribution is outside the numeric range")
    return emit
