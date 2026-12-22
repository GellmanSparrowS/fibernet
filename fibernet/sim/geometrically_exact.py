# SPDX-License-Identifier: MIT
"""Optional geometrically exact static 3D beam frames."""
from dataclasses import dataclass

import numpy as np

__all__ = ["GeometricallyExactFrameResult", "solve_geometrically_exact_frame_3d"]


@dataclass(frozen=True)
class GeometricallyExactFrameResult:
    """Stable-ID aligned static equilibrium with SI results."""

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


def solve_geometrically_exact_frame_3d(
    graph, *, length_unit, fixed_node_ids, forces_by_id=None,
    moments_by_id=None, material_override=None, subdivisions=4, load_steps=40,
):
    """Solve static equilibrium of an initially straight, fully welded 3D frame.

    Use an explicit graph length unit, stable node IDs for fully clamped
    supports, and spatially fixed forces (N) and moments (N m).
    A single Material overrides every edge; a stable edge-ID mapping overrides
    selected edges; otherwise the edge's Graph material is used. This does
    not modify the graph. Only circular sections and isotropic elastic
    materials are admitted. The solver uses optional Exudyn 1.14.6, with
    geometric nonlinearity but no contact, fracture or nonlinear material law.

    This bounded pilot admits 1–64 edges and at most 256 native beam
    subdivisions. It rejects unsupported inputs, unresolved equilibrium and
    accepted steps near Euler-chart singularities. Convergence indicates
    equilibrium, not stability or successful post-buckling tracking.
    The translation floor is a numerical resolution diagnostic, not an error
    bound. Reactions act on the structure at fixed supports.
    """
    try:
        import exudyn
    except ModuleNotFoundError as exc:
        if exc.name != "exudyn":
            raise
        raise ImportError("Install FiberNet's optional exudyn extra on Python >=3.10.") from exc
    if getattr(exudyn, "__version__", None) != "1.14.6":
        raise ImportError("The geometrically exact frame backend requires Exudyn 1.14.6.")
    from ._native_geometrically_exact import solve

    result = solve(
        graph, length_unit=length_unit, fixed_node_ids=fixed_node_ids,
        forces_by_id=forces_by_id, moments_by_id=moments_by_id,
        material_override=material_override, subdivisions=subdivisions,
        load_steps=load_steps,
    )
    displacement = result["displacements_m"]
    reaction = result["reactions"]
    forces = reaction[:, :3].copy()
    moments = reaction[:, 3:].copy()
    for arr in (displacement, forces, moments):
        arr.setflags(write=False)
    return GeometricallyExactFrameResult(
        result["node_ids"], displacement, forces, moments,
        result["strain_energy_J"], result["joint_gap_m"], result["joint_rotation_error"],
        result["force_residual_N"], result["moment_residual_Nm"],
        result["accepted_chart_margin"], result["translation_resolution_m"],
        result["translation_above_roundoff_floor"], result["stability_checked"],
    )
