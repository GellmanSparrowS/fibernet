# SPDX-License-Identifier: MIT
"""Optional geometrically exact static 3D beam frames."""
from dataclasses import dataclass, field
from typing import Optional
from collections.abc import Mapping

import numpy as np

__all__ = ["GeometricallyExactEdgeGeometry", "GeometricallyExactStrainEnergy", "GeometricallyExactSectionFields", "GeometricallyExactFrameResult", "GeometricallyExactTangentDiagnostic", "solve_geometrically_exact_frame_3d", "PeriodicGeometricallyExactFrameResult", "solve_periodic_geometrically_exact_frame_3d"]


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
    """Elastic section energy components in joules.

    shear_kind records the definition of the shear slot. Historical
    records without that information are unknown, not physical shear
    energy by default. The total is the unchanged sum of the four terms.
    """
    axial_J: float
    shear_J: float
    torsion_J: float
    bending_J: float
    shear_kind: str = "unknown"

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
    minimum_chart_margin: Optional[float]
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
    backend: str = "exudyn"
    shear_formulation: str = "screw"
    minimum_screw_rotation_margin_rad: Optional[float] = None
    globalization: Optional[str] = None
    trust_region_trial_negative_curvature_count: int = 0
    trust_region_rejected_trials: int = 0
    edge_physical_strain_energy: dict[int, GeometricallyExactStrainEnergy] = field(default_factory=dict)
    physical_energy_definition: Optional[str] = None
    physical_energy_unavailable_reason: Optional[str] = None


def solve_geometrically_exact_frame_3d(
    graph, *, length_unit, fixed_node_ids, forces_by_id=None,
    moments_by_id=None, material_override=None, subdivisions=4, load_steps=40,
    reference_tolerance_m=None, prescribed_displacements_m_by_id=None, fixed_rotation_node_ids=None,
    section_override=None,
    tangent_diagnostic=False, backend="exudyn", shear_formulation="screw", globalization="line-search",
    checkpoint_dir=None, workspace_limit_bytes=None,
):
    """Solve static equilibrium of a fully welded 3D frame.

    Use an explicit graph length unit, stable node IDs for fully clamped
    supports, and spatially fixed forces (N) and moments (N m).
    A single Material overrides every edge; a stable edge-ID mapping overrides
    selected edges; otherwise the edge's Graph material is used. This does
    not modify the graph. Isotropic elastic materials are admitted. Circular
    edge radii are the default. An optional stable edge-ID mapping
    section_override selects RectangularBeamSection for straight or smooth
    curved edges; for curved edges the supplied y direction is projected
    at the stored start and transported along sampled tangents with minimal
    rotation. Reversing a curved edge requires its transported end direction.
    A conservative spline curvature bound must admit the section corner
    radius; native screw segments also require positive swept-section
    Jacobians. This does not establish global nonintersection or contact.
    dimensions and orientation override the mechanical section, not the
    graph radius or any other solver. Section shear uses the engineering
    approximation 5/6 in both principal directions, and torsion uses the
    Saint-Venant rectangular series. A radial dimension is not inferred
    or changed. A signed principal-axis permutation can resolve an initial
    native chart while preserving physical stiffness and returned section axes.
    Unresolvable deformed rotation charts are rejected. The solver uses optional Exudyn 1.14.6, with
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
    The original shear_J is an elastic discrete-mode energy. For the
    compatible consistent-shear formulation it includes span-bending
    flexibility and is labelled effective_including_span_bending.
    For all-straight circular sections in that finite formulation, a
    separate edge_physical_strain_energy mapping partitions the two
    compliances using the actual solved section properties and segment
    resultants. It preserves total energy; it is not a continuous stress
    integration or supported for rectangular sections. The original
    fields are never overwritten. Missing physical partitions have an
    explicit reason.

    The default Exudyn backend admits 1–160 edges and at most 1024 native beam
    segments. These are resource guards, not a convergence or memory guarantee. It rejects unsupported inputs, unresolved equilibrium and
    accepted steps near Euler-chart or element screw-log singularities,
    and unresolved relative-rotation jumps. Convergence indicates
    equilibrium, not stability or successful post-buckling tracking.
    Optional tangent_diagnostic=True computes two finite-difference matrices
    in compatible welded-pose coordinates for conservative loading. Their
    numerical sign evidence does not certify physical stability;
    stability_checked remains False. Unresolved diagnostics preserve the solve.
    The opt-in backend="compatible" uses the same compatible screw energy
    as the periodic solver for straight welded finite frames, up to 46,000
    segments and 83,000 total pose coordinates. It requires CPU Torch, and
    larger systems require PyAMG. No applied moments, curved edges or optional
    tangent diagnostic are admitted. shear_formulation="timoshenko_consistent"
    uses the reference-linear consistent assumed-shear model; its conjugate
    shear forces are not pointwise shear stresses. Opt-in globalization="trust-region"
    uses the same energy-descending trust region as periodic compatible frames,
    with the finite force/moment and external work checks unchanged. It needs
    PyAMG even for a small solve. Negative curvature trials are numerical search
    events, not stability certificates. Default globalization is unchanged.
    With compatible trust-region, checkpoint_dir saves accepted fixed load
    states and replays their physical equilibrium and work before continuation.
    An explicit workspace_limit_bytes admits a larger sparse solve within its
    resource envelope. Use subdivisions as a stable original edge-ID mapping
    of integers 1–8 for selective spatial refinement. The greatest resource
    tier also requires checkpoint_dir. These options do not certify stability
    or mesh convergence.
    The compatible result
    reports minimum_screw_rotation_margin_rad, the distance to the relative
    principal rotation logarithm branch; minimum_chart_margin is None because
    no Exudyn Euler chart is used. Both backends return equilibrium, not stability.
    The translation floor is a numerical resolution diagnostic, not an error
    bound. Reactions act on the structure at fixed supports.
    """
    if type(tangent_diagnostic) is not bool:
        raise ValueError("tangent_diagnostic must be bool")
    if not isinstance(backend,str) or backend not in ("exudyn", "compatible"):
        raise ValueError("backend must be exudyn or compatible")
    if not isinstance(shear_formulation,str) or shear_formulation not in ("screw", "timoshenko_consistent"):
        raise ValueError("unsupported shear formulation")
    if not isinstance(globalization,str) or globalization not in ("line-search","trust-region"):
        raise ValueError("globalization must be line-search or trust-region")
    if globalization!="line-search" and backend!="compatible":
        raise ValueError("trust-region globalization requires compatible backend")
    if (checkpoint_dir is not None or workspace_limit_bytes is not None) and (backend!="compatible" or globalization!="trust-region"):
        raise ValueError("finite checkpoint and workspace budget require compatible trust-region")
    if backend == "compatible":
        _require_compatible_provider()
        from ._compatible_finite_geometrically_exact import solve
        result = solve(graph,length_unit=length_unit,fixed_node_ids=fixed_node_ids,
            forces_by_id=forces_by_id,moments_by_id=moments_by_id,material_override=material_override,
            subdivisions=subdivisions,load_steps=load_steps,reference_tolerance_m=reference_tolerance_m,
            prescribed_displacements_m_by_id=prescribed_displacements_m_by_id,
            fixed_rotation_node_ids=fixed_rotation_node_ids,section_override=section_override,
            tangent_diagnostic=tangent_diagnostic,shear_formulation=shear_formulation,globalization=globalization,
            checkpoint_dir=checkpoint_dir,workspace_limit_bytes=workspace_limit_bytes)
    else:
        if shear_formulation != "screw":
            raise ValueError("consistent shear requires compatible backend")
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
        if section_override is not None:extra["section_override"]=section_override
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
    shear_kind = ("effective_including_span_bending" if shear_formulation == "timoshenko_consistent"
                  else "native_section_shear_mode")
    energy={eid:GeometricallyExactStrainEnergy(*map(float,values),shear_kind=shear_kind)
            for eid,values in result["edge_strain_energy"].items()}
    physical_definition = result.get("physical_energy_definition")
    physical={eid:GeometricallyExactStrainEnergy(*map(float,values),
                                                shear_kind="physical_circular_flexibility_partition_v1")
              for eid,values in result.get("edge_physical_strain_energy", {}).items()}
    fields={eid:GeometricallyExactSectionFields(*map(frozen_array,values))
            for eid,values in result["edge_section_fields"].items()}
    diagnostic=result.get("tangent_diagnostic")
    return GeometricallyExactFrameResult(
        result["node_ids"], displacement, forces, moments,
        result["strain_energy_J"], result["joint_gap_m"], result["joint_rotation_error"],
        result["force_residual_N"], result["moment_residual_Nm"],
        result["accepted_chart_margin"] if backend == "exudyn" else None, result["translation_resolution_m"],
        result["translation_above_roundoff_floor"], result["stability_checked"], geometry, origin,energy,fields,result.get("imposed_work_J"),result.get("applied_force_work_J"),
        GeometricallyExactTangentDiagnostic(**diagnostic) if diagnostic is not None else None,
        backend=backend, shear_formulation=shear_formulation,
        minimum_screw_rotation_margin_rad=result["accepted_chart_margin"] if backend == "compatible" else None,
        globalization=globalization if backend=="compatible" else None,
        trust_region_trial_negative_curvature_count=result.get("trust_negative_trials",0),
        trust_region_rejected_trials=result.get("trust_rejected_trials",0),
        edge_physical_strain_energy=physical,
        physical_energy_definition=physical_definition,
        physical_energy_unavailable_reason=(None if physical_definition is not None else
            result.get("physical_energy_unavailable_reason", "unsupported formulation or backend")),
    )



@dataclass(frozen=True)
class PeriodicGeometricallyExactFrameResult:
    """Bounded nonlinear periodic equilibrium, not a linear stiffness model.

    Arrays use SI and stable node IDs. Coordinates are relative to the
    geometry origin; the cell columns and edge image shifts use the input
    convention. The six stress coefficients are conjugate to the symmetric
    displacement gradient (engineering shear), not Cauchy stress.
    """

    node_ids: tuple[int, ...]
    periodic_positions_relative_m: np.ndarray
    geometry_origin_m: np.ndarray
    reference_cell_m: np.ndarray
    deformed_cell_m: np.ndarray
    macro_strain: np.ndarray
    macro_stress_Pa: np.ndarray
    voigt_order: tuple[str, ...]
    strain_energy_J: float
    prescribed_work_J: float
    work_relative_error: Optional[float]
    force_residual_N: float
    moment_residual_Nm: float
    equilibrium_relative: float
    energy_stress_relative: Optional[float]
    maximum_edge_endpoint_relative_error: float
    equilibrium_force_relative: float
    equilibrium_moment_relative: float
    maximum_periodic_gap_m: float
    maximum_periodic_rotation_error: float
    minimum_chart_margin: Optional[float]
    edge_geometry: dict[int, GeometricallyExactEdgeGeometry]
    tangent_diagnostic: Optional[GeometricallyExactTangentDiagnostic] = None
    tangent_stiffness_Pa: Optional[np.ndarray] = None
    tangent_relative_step_difference: Optional[float] = None
    stability_checked: bool = False
    backend: str = "exudyn"
    reference_only: bool = False
    shear_formulation: str = "screw"
    globalization: Optional[str] = None
    trust_region_trial_negative_curvature_count: int = 0
    trust_region_rejected_trials: int = 0
    edge_strain_energy: dict[int, GeometricallyExactStrainEnergy] = field(default_factory=dict)
    accepted_load_fractions: tuple[float, ...] = ()


def solve_periodic_geometrically_exact_frame_3d(
    graph, cell, image_shift, *, length_unit, macro_strain,
    material_override=None, section_override=None, subdivisions=4, load_steps=24,
    tangent_diagnostic=False, backend="exudyn", shear_formulation="screw", globalization="line-search",
    adaptive_load=False, checkpoint_dir=None,
):
    """Solve one bounded straight, connected, full-winding welded 3D cell.

    The prescribed gradient is symmetric, in engineering Voigt order
    (xx, yy, zz, yz, xz, xy); shear entries are twice the off-diagonal
    gradient components. The native solve follows a proportional ramp,
    with macro-gradient norm at most 0.02. Internally the rotations
    and translations are geometrically nonlinear. Cell columns, exact
    edge-ID image shifts, circular sections and material overrides follow
    the existing periodic-frame conventions. The optional stable edge-ID
    section_override uses the same RectangularBeamSection and local reference
    direction as the finite frame, relative to each lifted straight edge.
    The section changes only mechanical response, not the graph radius. Only one full-winding
    connected component is admitted. This is a resource-bounded native
    equilibrium, not a guarantee of convergence, physical stability or
    postbuckling branch selection. No contact, nonlinear material law,
    or finite-wavevector stability guarantee.

    The default backend="exudyn" preserves the native solver and its
    Euler-chart diagnostics. Experimental backend="compatible" uses the
    same straight-section screw strain energy and exact periodic input with
    compatible displacement/rotation coordinates, sparse Newton steps and
    optional PyTorch 2.7.1 CPU automatic differentiation. It follows the same
    proportional load ramp and independently checks equilibrium, energy and
    work. It raises on unresolved increments rather than implicitly changing
    models or tolerances. Its rotation-vector domain is bounded by 1.3 rad;
    minimum_chart_margin is None because there is no native Euler chart.
    Install the supported PyTorch provider separately (CPU builds are
    sufficient). Beyond the small compatible frame budget, the same backend
    uses batched assembly and sparse AMG-preconditioned iterations (install
    the solid-iterative extra); up to 165,000 discretized segments, with
    180,000 free coordinates for line-search or 560,000 for trust-region.
    Resource limits do not guarantee convergence. The optional condensed tangent
    diagnostic is not admitted.
    It raises on unresolved equilibrium; this is not a stability certificate.
    The default core installation imports neither provider.
    The compatible backend accepts shear_formulation="timoshenko_consistent":
    an assumed-shear compliance with the exact two-node linear Timoshenko
    reference tangent, reducing coarse-mesh shear locking. The finite-rotation
    extension is approximate and requires discretization checks. The legacy
    "screw" formulation remains the default; Exudyn supports only that value.

    For the compatible periodic backend, subdivisions also accepts a complete
    stable edge-ID mapping of integers from 1 to 8. This assigns internal
    stations without changing the original StructureGraph, materials, or
    periodic shifts. The same total segment and coordinate limits apply.
    The native Exudyn backend retains a uniform integer subdivision count.

    The compatible backend optionally accepts globalization="trust-region",
    using a bounded truncated-CG trust step on the same energy and exact
    compatible Hessian, including non-descent trial curvature. The default
    line-search is unchanged. Trust-region requires the solid-iterative
    extra for a fixed positive-reference preconditioner. Counters refer
    to trial directions and rejected steps, not physical stability.

    Set adaptive_load=True with the compatible trust-region backend to
    bisect unresolved increments and refine local work quadrature without
    relaxing equilibrium. The original proportional target and nominal
    load_steps are preserved; at most four times load_steps extra increments
    and six nested bisections are admitted. Accepted nonzero load fractions
    are returned for adaptive solves. This is not an arc-length or stability
    method. The default fixed-step behavior is unchanged.
    An optional `checkpoint_dir` for this adaptive route enables local
    atomic continuation records, including verified replay of each accepted
    state. Supply a dedicated directory on a local filesystem with one
    writer; do not edit it while running. Changing prepared inputs, solver
    implementation or dependency versions requires a new directory. Trial
    counters describe committed transitions, not every interrupted attempt.
    The checkpoint is not a cryptographic authenticity certificate.
    Local POSIX interruption recovery has been tested; cross-platform
    filesystem locking still requires platform qualification.

    An exactly zero macro strain returns the stress-free discrete reference,
    with zero energy, stress and work, and an optional reference tangent.
    No load iteration is performed (reference_only=True). Ratios of zero
    work or stress are undefined and returned as None; reference equilibrium
    is exact by construction. The requested backend is retained and no
    Euler chart was traversed.

    Optional tangent diagnostics compare two compatible numerical
    microscopic Hessians. The condensed tangent is provided only when
    both stored micro matrices pass a positive sign check, the macroscopic
    Schur solve is resolved, and the two condensed matrices agree within
    a relative numerical threshold. No exact physical Hessian or
    continuum stability is certified; a finite cell may miss long-wave
    instabilities. All returned coordinates and stresses are SI.
    The stable edge-ID edge_strain_energy mapping uses the same axial,
    transverse shear, torsion and bending elastic components in J as the
    finite frame, with their sum checked against the solved potential.
    """
    if type(tangent_diagnostic) is not bool:
        raise ValueError("tangent_diagnostic must be bool")
    if not isinstance(backend,str) or backend not in ("exudyn","compatible"):
        raise ValueError("backend must be exudyn or compatible")
    if not isinstance(shear_formulation,str) or shear_formulation not in ("screw","timoshenko_consistent"):
        raise ValueError("shear_formulation must be screw or timoshenko_consistent")
    if type(globalization) is not str or globalization not in ("line-search","trust-region"):
        raise ValueError("globalization must be line-search or trust-region")
    if type(adaptive_load) is not bool or (adaptive_load and (backend!="compatible" or globalization!="trust-region")):
        raise ValueError("adaptive load requires compatible trust-region equilibrium")
    if backend!="compatible" and isinstance(subdivisions,Mapping):
        raise ValueError("per-edge subdivisions require the compatible periodic backend")
    if backend!="compatible" and globalization!="line-search":
        raise ValueError("trust-region requires the compatible backend")
    if backend!="compatible" and shear_formulation!="screw":
        raise ValueError("timoshenko_consistent requires the compatible backend")
    if checkpoint_dir is not None:
        import os
        if not adaptive_load:
            raise ValueError("checkpoint requires adaptive compatible equilibrium")
        try:
            checkpoint_dir = os.fspath(checkpoint_dir)
        except TypeError as exc:
            raise ValueError("checkpoint requires a local directory path") from exc
        if not isinstance(checkpoint_dir, str) or not checkpoint_dir:
            raise ValueError("checkpoint requires a local directory path")
    # Reject masked geometry in the public periodic admission path even
    # without an optional solver. The shared preparation independently
    # validates every value, ID, unit and shape before assembly.
    if np.ma.isMaskedArray(cell) or (isinstance(cell,(list,tuple)) and any(np.ma.isMaskedArray(row) for row in cell)):
        raise ValueError("unmasked periods or 3-by-3 cell required")
    if isinstance(image_shift,Mapping) and any(np.ma.isMaskedArray(v) for v in image_shift.values()):
        raise ValueError("unmasked image shift required")
    if backend == "compatible":
        _require_compatible_provider()
        from ._compatible_periodic_geometrically_exact import solve
    else:
        try:
            import exudyn
        except ModuleNotFoundError as exc:
            if exc.name != "exudyn":raise
            raise ImportError("Install FiberNet's optional exudyn extra on Python >=3.10.") from exc
        if getattr(exudyn,"__version__",None) != "1.14.6":
            raise ImportError("The geometrically exact frame backend requires Exudyn 1.14.6.")
        from ._native_periodic_geometrically_exact import solve

    compatible_options={"shear_formulation":shear_formulation} if backend=="compatible" else {}
    if globalization!="line-search":compatible_options["globalization"]=globalization
    if adaptive_load:compatible_options["adaptive_load"]=True
    if checkpoint_dir is not None:compatible_options["checkpoint_dir"]=checkpoint_dir
    result = solve(
        graph, cell, image_shift, length_unit=length_unit, macro_strain=macro_strain,
        material_override=material_override, section_override=section_override, subdivisions=subdivisions,
        load_steps=load_steps, tangent_diagnostic=tangent_diagnostic, **compatible_options,
    )
    def frozen_array(a):
        a = np.asarray(a)
        return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)
    geometry = {
        eid: GeometricallyExactEdgeGeometry(frozen_array(p), frozen_array(l0),
            frozen_array(l), err, arc_err)
        for eid, (p, l0, l, err, arc_err) in result["edge_geometry"].items()
    }
    tangent = result.get("tangent_result")
    matrix = None
    step_difference = None
    diagnostic = None
    if tangent is not None:
        if tangent.get("tangent_stiffness_Pa") is not None:
            matrix = frozen_array(tangent["tangent_stiffness_Pa"])
        step_difference = tangent.get("condensed_relative_step_difference")
        diagnostic = GeometricallyExactTangentDiagnostic(**{
            k: tangent[k] for k in ("status", "free_dofs", "relative_step_difference",
                                   "coarse_sign", "fine_sign", "reason")
        })
    return PeriodicGeometricallyExactFrameResult(
        node_ids=result["node_ids"],
        periodic_positions_relative_m=frozen_array(result["periodic_positions_relative_m"]),
        geometry_origin_m=frozen_array(result["geometry_origin_m"]),
        reference_cell_m=frozen_array(result["reference_cell_m"]),
        deformed_cell_m=frozen_array(result["deformed_cell_m"]),
        macro_strain=frozen_array(result["macro_strain"]),
        macro_stress_Pa=frozen_array(result["macro_stress_Pa"]),
        voigt_order=("xx", "yy", "zz", "yz", "xz", "xy"),
        strain_energy_J=result["strain_energy_J"],
        prescribed_work_J=result["prescribed_work_J"],
        work_relative_error=result["work_relative_error"],
        force_residual_N=result["force_residual_N"],
        moment_residual_Nm=result["moment_residual_Nm"],
        equilibrium_relative=result["equilibrium_relative"],
        energy_stress_relative=result["energy_stress_relative"],
        maximum_edge_endpoint_relative_error=result["maximum_edge_endpoint_relative_error"],
        equilibrium_force_relative=result["equilibrium_force_relative"],
        equilibrium_moment_relative=result["equilibrium_moment_relative"],
        maximum_periodic_gap_m=result["maximum_periodic_gap_m"],
        maximum_periodic_rotation_error=result["maximum_periodic_rotation_error"],
        minimum_chart_margin=result["minimum_chart_margin"],
        edge_geometry=geometry,
        tangent_diagnostic=diagnostic,
        tangent_stiffness_Pa=matrix,
        tangent_relative_step_difference=step_difference,
        backend=backend,
        reference_only=result.get("reference_only",False),
        shear_formulation=shear_formulation, globalization=(globalization if backend=="compatible" else None),
        trust_region_trial_negative_curvature_count=result.get("trust_region_trial_negative_curvature_count",0),
        trust_region_rejected_trials=result.get("trust_region_rejected_trials",0),
        edge_strain_energy={eid:GeometricallyExactStrainEnergy(
                                *map(float,values),
                                shear_kind=("effective_including_span_bending" if shear_formulation=="timoshenko_consistent"
                                            else "native_section_shear_mode"))
                            for eid,values in result["edge_strain_energy"].items()},
        accepted_load_fractions=tuple(result.get("accepted_load_fractions",())),
    )

def _require_compatible_provider():
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name!="torch":raise
        raise ImportError("The compatible periodic frame requires PyTorch 2.7.1 (CPU supported).") from exc
    if str(getattr(torch,"__version__","")).split("+")[0]!="2.7.1":
        raise ImportError("The compatible periodic frame requires PyTorch 2.7.1.")
