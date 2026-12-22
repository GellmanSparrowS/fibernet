# SPDX-License-Identifier: MIT
"""Optional geometrically exact static 3D beam frames."""
from __future__ import annotations

from typing import Optional

from dataclasses import dataclass, field

import numpy as np

__all__ = ["GeometricallyExactEdgeGeometry", "GeometricallyExactFrameResult", "solve_geometrically_exact_frame_3d"]


@dataclass(frozen=True)
class GeometricallyExactEdgeGeometry:
    """Native stations and continuous screw-segment arclengths, in meters.

    Station director matrices, when present, store absolute world directors
    as columns, not relative node rotations. Neighboring station poses define
    an oriented native screw segment. In shear, its tangent need not coincide
    with the first director. Reversing the stored edge direction can change
    material frames; it does not prescribe reversal invariance of the
    individual director columns.
    """

    centerline_nodes_relative_m: np.ndarray
    initial_segment_arc_lengths_m: np.ndarray
    deformed_segment_arc_lengths_m: np.ndarray
    reference_position_error_estimate_m: float
    reference_relative_arc_error: float
    station_director_matrices: Optional[np.ndarray] = None


@dataclass(frozen=True)
class GeometricallyExactFrameResult:
    """Stable-ID aligned static equilibrium with SI results.

    node_rotation_matrices, when returned by the solver, are proper rotations
    of reference world vectors into their current world orientation, one per
    node ID. They are not absolute element frames or rotation histories and
    do not encode the number of complete turns.
    """

    node_ids: tuple[int, ...]
    displacements_m: np.ndarray
    reaction_forces_N: np.ndarray
    reaction_moments_Nm: np.ndarray
    strain_energy_J: float
    maximum_weld_gap_m: float
    maximum_weld_rotation_error: float
    force_residual_N: float
    moment_residual_Nm: float
    minimum_chart_margin: float
    translation_resolution_m: float
    translation_above_roundoff_floor: bool
    stability_checked: bool
    edge_geometry: dict[int, GeometricallyExactEdgeGeometry] = field(default_factory=dict)
    geometry_origin_m: np.ndarray = field(default_factory=lambda: np.zeros(3))
    node_rotation_matrices: Optional[np.ndarray] = None


def _load_native_solver():
    try:
        import exudyn
    except ModuleNotFoundError as exc:
        if exc.name != "exudyn":
            raise
        raise ImportError("Install FiberNet's optional exudyn extra on Python >=3.10.") from exc
    if getattr(exudyn, "__version__", None) != "1.14.6":
        raise ImportError("The geometrically exact frame backend requires Exudyn 1.14.6.")
    from ._native_geometrically_exact import solve
    return solve


def solve_geometrically_exact_frame_3d(
    graph, *, length_unit, fixed_node_ids, forces_by_id=None,
    moments_by_id=None, material_override=None, subdivisions=4, load_steps=40,
    reference_tolerance_m=None,
):
    """Solve static equilibrium of a fully welded 3D frame.

    Use an explicit graph length unit, stable node IDs for fully clamped
    supports, and spatially fixed forces (N) and moments (N m).
    A single Material overrides every edge; a stable edge-ID mapping overrides
    selected edges; otherwise the edge's Graph material is used. This does
    not modify the graph. Only circular sections and isotropic elastic
    materials are admitted. The solver uses optional Exudyn 1.14.6, with
    geometric nonlinearity but no contact, fracture or nonlinear material law.

    By default only straight edges are accepted. A positive SI
    reference_tolerance_m opts in to chord-parameterized not-a-knot cubic
    interpolation of internal points; this is a smooth reference model, not
    a piecewise-linear corner model. Native screw segments adapt to a
    floating-point interpolation-error estimate and relative arc error.
    The reference estimate is not an interval certificate or a contact
    resolution bound. Returned edge geometry distinguishes sampled
    centerline nodes relative to geometry_origin_m from continuous native
    segment arclengths. The detached edge mapping is a standard dict, and its
    geometry arrays are backed by immutable bytes. Adding a large world origin may lose small details;
    translation_resolution_m indicates world-coordinate precision.

    This bounded pilot admits 1–64 edges and at most 256 native beam
    subdivisions. It rejects unsupported inputs, unresolved equilibrium and
    accepted steps near Euler-chart or element screw-log singularities,
    and unresolved relative-rotation jumps. Convergence indicates
    equilibrium, not stability or successful post-buckling tracking.
    The translation floor is a numerical resolution diagnostic, not an error
    bound. Reactions act on the structure at fixed supports.
    """
    solve = _load_native_solver()

    result = solve(
        graph, length_unit=length_unit, fixed_node_ids=fixed_node_ids,
        forces_by_id=forces_by_id, moments_by_id=moments_by_id,
        material_override=material_override, subdivisions=subdivisions,
        load_steps=load_steps, reference_tolerance_m=reference_tolerance_m,
    )
    displacement = result["displacements_m"]
    reaction = result["reactions"]
    forces = reaction[:, :3].copy()
    moments = reaction[:, 3:].copy()
    for arr in (displacement, forces, moments):
        arr.setflags(write=False)
    def frozen_array(a):
        return np.frombuffer(a.tobytes(order="C"),dtype=a.dtype).reshape(a.shape)
    geometry={}
    for eid,(points,initial,current,error,arc_error,directors) in result['edge_geometry'].items():
        geometry[eid]=GeometricallyExactEdgeGeometry(
            frozen_array(points),frozen_array(initial),frozen_array(current),
            error,arc_error,frozen_array(directors),
        )
    origin=frozen_array(result["geometry_origin_m"])
    return GeometricallyExactFrameResult(
        result["node_ids"], displacement, forces, moments,
        result["strain_energy_J"], result["joint_gap_m"], result["joint_rotation_error"],
        result["force_residual_N"], result["moment_residual_Nm"],
        result["accepted_chart_margin"], result["translation_resolution_m"],
        result["translation_above_roundoff_floor"], result["stability_checked"], geometry, origin,
        frozen_array(result["node_rotation_matrices"]),
    )
