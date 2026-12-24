# SPDX-License-Identifier: MIT
"""Optional geometrically exact static 3D beam frames."""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

__all__ = ["GeometricallyExactEdgeGeometry", "GeometricallyExactStrainEnergy", "GeometricallyExactSectionFields", "GeometricallyExactFrameResult", "GeometricallyExactTangentDiagnostic", "solve_geometrically_exact_frame_3d"]


@dataclass(frozen=True)
class GeometricallyExactEdgeGeometry:
    """Native stations and continuous screw-segment arclengths, in meters."""

    centerline_nodes_relative_m: np.ndarray
    initial_segment_arc_lengths_m: np.ndarray
    deformed_segment_arc_lengths_m: np.ndarray
    reference_position_error_estimate_m: float
    reference_relative_arc_error: float


@dataclass(frozen=True)
class GeometricallyExactStrainEnergy:
    """Elastic section energy components in joules."""
    axial_J: float
    shear_J: float
    torsion_J: float
    bending_J: float

    @property
    def total_J(self):
        return self.axial_J+self.shear_J+self.torsion_J+self.bending_J


@dataclass(frozen=True)
class GeometricallyExactSectionFields:
    """Detached native-section response in stored edge direction.

    Each row corresponds to one geometry segment. Strain columns are
    axial, engineering xy and xz shear. Curvature-change and moment columns
    are local x (twist), y and z (bending); force columns are local x,y,z.
    Resultants are expressed in each native section's local frame, not one
    global basis. The reference length is the beam's integration parameter
    and may differ from both initial and current continuous centerline arcs.
    Resultants are not pointwise 3D stresses.
    """
    reference_length_m: np.ndarray
    strain_local: np.ndarray
    curvature_change_local_per_m: np.ndarray
    force_local_N: np.ndarray
    moment_local_Nm: np.ndarray


@dataclass(frozen=True)
class GeometricallyExactTangentDiagnostic:
    """Two-step numerical sign evidence for computed finite-difference matrices.

    Positive or negative means both stored symmetric approximations passed a
    numerical algebraic sign check. It does not certify the exact physical
    Hessian. Step differences are dimensionless relative matrix norms, not
    truncation-error bounds. No free coordinates or unresolved analysis is
    reported as unresolved. Applied spatial moments are not admitted.
    """
    status: str
    free_dofs: Optional[int]
    relative_step_difference: Optional[float]
    coarse_sign: Optional[str]
    fine_sign: Optional[str]
    reason: Optional[str]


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
    edge_geometry: dict[int, GeometricallyExactEdgeGeometry] = field(default_factory=dict)
    geometry_origin_m: np.ndarray = field(default_factory=lambda: np.zeros(3))
    edge_strain_energy: dict[int, GeometricallyExactStrainEnergy] = field(default_factory=dict)
    edge_section_fields: dict[int, GeometricallyExactSectionFields] = field(default_factory=dict)
    prescribed_work_J: Optional[float] = None
    applied_force_work_J: Optional[float] = None
    tangent_diagnostic: Optional[GeometricallyExactTangentDiagnostic] = None


def solve_geometrically_exact_frame_3d(
    graph, *, length_unit, fixed_node_ids, forces_by_id=None,
    moments_by_id=None, material_override=None, subdivisions=4, load_steps=40,
    reference_tolerance_m=None, prescribed_displacements_m_by_id=None, fixed_rotation_node_ids=None,
    tangent_diagnostic=False,
):
    """Solve static equilibrium of a fully welded 3D frame.

    Use an explicit graph length unit, stable node IDs for fully clamped
    supports, and spatially fixed forces (N) and moments (N m).
    A single Material overrides every edge; a stable edge-ID mapping overrides
    selected edges; otherwise the edge's Graph material is used. This does
    not modify the graph. Only circular sections and isotropic elastic
    materials are admitted. The solver uses optional Exudyn 1.14.6, with
    geometric nonlinearity but no contact, fracture or nonlinear material law.

    Optional prescribed_displacements_m_by_id provides a full spatial SI
    translation vector for each selected stable node ID, ramped from zero.
    Selected nodes retain free rotations unless listed in fixed_rotation_node_ids,
    which holds their original orientation. Do not overlap fully clamped nodes. The bounded pilot admits prescribed
    vector norms up to 0.15 times the median reference member length.
    Applied forces can be ramped proportionally at other nodes; loads on
    prescribed translations and simultaneous nonzero applied moments are
    rejected. Reactions include imposed-translation constraints.
    `prescribed_work_J` and `applied_force_work_J` are separate trapezoidal
    work integrals over accepted increments, or None when absent. The latter
    counts translational loads only, not applied moment work. Neither implies
    a convergence or stability guarantee.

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

    The stable edge-ID energy mapping exposes axial, transverse shear,
    torsional and bending elastic energy in J, checked against native
    element potential energy. Curvature and strain are measured from
    the stress-free reference, not simply from the chord geometry.
    This is stored elastic energy, not dissipation or external work.
    Section fields expose local strain, curvature change, force and moment
    by native segment for custom failure criteria or mechanism analysis.
    They are element-average beam resultants, not resolved junction stresses.

    This bounded pilot admits 1–160 edges and at most 1024 native beam
    segments. These are resource guards, not a convergence or memory guarantee. It rejects unsupported inputs, unresolved equilibrium and
    accepted steps near Euler-chart or element screw-log singularities,
    and unresolved relative-rotation jumps. Convergence indicates
    equilibrium, not stability or successful post-buckling tracking.
    Optional tangent_diagnostic=True computes two finite-difference matrices
    in compatible welded-pose coordinates for conservative loading. Their
    numerical sign evidence does not certify physical stability;
    stability_checked remains False. Unresolved diagnostics preserve the solve.
    The translation floor is a numerical resolution diagnostic, not an error
    bound. Reactions act on the structure at fixed supports.
    """
    if type(tangent_diagnostic) is not bool:
        raise ValueError("tangent_diagnostic must be bool")
    try:
        import exudyn
    except ModuleNotFoundError as exc:
        if exc.name != "exudyn":
            raise
        raise ImportError("Install FiberNet's optional exudyn extra on Python >=3.10.") from exc
    if getattr(exudyn, "__version__", None) != "1.14.6":
        raise ImportError("The geometrically exact frame backend requires Exudyn 1.14.6.")
    from ._native_geometrically_exact import solve

    extra = {}
    if tangent_diagnostic:extra["_tangent_diagnostic"]=True
    if prescribed_displacements_m_by_id is not None:extra["_disp"]=prescribed_displacements_m_by_id
    if fixed_rotation_node_ids is not None:extra["_rotation_fixed"]=fixed_rotation_node_ids
    result = solve(
        graph, length_unit=length_unit, fixed_node_ids=fixed_node_ids,
        forces_by_id=forces_by_id, moments_by_id=moments_by_id,
        material_override=material_override, subdivisions=subdivisions,
        load_steps=load_steps, reference_tolerance_m=reference_tolerance_m, **extra,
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
    for eid,(points,initial,current,error,arc_error) in result['edge_geometry'].items():
        geometry[eid]=GeometricallyExactEdgeGeometry(frozen_array(points),frozen_array(initial),frozen_array(current),error,arc_error)
    origin=frozen_array(result["geometry_origin_m"])
    energy={eid:GeometricallyExactStrainEnergy(*map(float,values))
            for eid,values in result["edge_strain_energy"].items()}
    fields={eid:GeometricallyExactSectionFields(*map(frozen_array,values))
            for eid,values in result["edge_section_fields"].items()}
    diagnostic=result.get("tangent_diagnostic")
    return GeometricallyExactFrameResult(
        result["node_ids"], displacement, forces, moments,
        result["strain_energy_J"], result["joint_gap_m"], result["joint_rotation_error"],
        result["force_residual_N"], result["moment_residual_Nm"],
        result["accepted_chart_margin"], result["translation_resolution_m"],
        result["translation_above_roundoff_floor"], result["stability_checked"], geometry, origin,energy,fields,result.get("imposed_work_J"),result.get("applied_force_work_J"),
        GeometricallyExactTangentDiagnostic(**diagnostic) if diagnostic is not None else None,
    )
