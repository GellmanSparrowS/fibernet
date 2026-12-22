# Finite-deformation periodic frame response

Use **fibernet.sim.homogenization.solve_periodic_frame_response** for the
response at a specified deformation gradient **F**. For small-strain
tangent stiffness use **homogenize_periodic_frame** instead. Install the
optional **fibernet[exudyn]** extra; the backend requires Exudyn 1.14.6.

    from fibernet.sim.homogenization import solve_periodic_frame_response

    response = solve_periodic_frame_response(
        graph, cell, image_shift, deformation_gradient=F, length_unit="mm",
        material_override=material_by_edge_id,
    )
    P = response.first_piola_Pa

The right-handed cell matrix uses lattice vectors as columns. Image shifts
are signed integer triples keyed by stable edge ID and apply to the end of
the directed edge. Unlisted shifts are zero. Edge station positions already
include these lifts. Node and edge arrays are relative to the reported
geometry origin. Node rotations act on reference world vectors; station
director matrices are absolute native frames for their screw segments.

The finite solve follows a straight path from I to F. Only one connected
network of circular welded beams, at least two independent winding
directions, isotropic elastic materials, shifts in [-16, 16], and
‖F − I‖₂ ≤ 0.15 are supported. Caps are 64 source edges and 256 native beam
elements. In rank two, P is zero on the direction perpendicular to the
physical winding span, which need not be a Cartesian axis. The volume in
P is the original three-dimensional cell volume, even for rank-two winding.

Numerical checks include periodic pose mismatch, residual translation gauge
reaction, and angular balance of P Fᵀ. Accepted-step trapezoidal macro work
is supplied separately from strain energy. Their difference includes load
step error; refine the path and mesh for quantitative use. Equilibrium does
not certify stability or establish uniqueness. This solver does not include
nonlinear material, contact, or fracture.

## Smooth periodic reference curves

Straight members need no reference tolerance. For a curved member, store
its ordered `internal_points` as absolute positions in the graph's units,
in the **unwrapped** chart of that directed edge. If its start is `p_i`, its
end representative is `p_j`, and its integer shift is `s`, the spline runs
from `p_i` through those points to `p_j + cell @ s`. Do not wrap each
internal point into the primary cell. Pass an explicit
`reference_tolerance_m` in metres, even if graph coordinates use millimetres:

    response = solve_periodic_frame_response(
        graph, cell, image_shift, deformation_gradient=F, length_unit="mm",
        material_override=material_by_edge_id, subdivisions=4,
        reference_tolerance_m=1e-6,
    )

If the node representatives are shifted by integer vectors `k_i` and
`k_j`, update the edge shift to `s + k_i - k_j` and translate every
interior point by `cell @ k_i`. To reverse the directed edge without first
rebasing its nodes, negate `s`, reverse the interior-point order and
translate those points by `-cell @ s` (using the original shift).

The tolerance is a reference geometry check, not a force, stress or
response-error bound. The solver may refine the curved reference within
the existing element budget or reject it if it cannot meet the check.
For quantitative results, monitor the full first Piola tensor and strain
energy while refining the mechanical discretization of both curved and
straight members and the load steps. The returned edge positions,
director matrices and reference/current segment arc lengths belong to
the **discrete native screw segments**; they are not an exact continuous
deformed spline.

## Experimental finite-F tangent

Opt in with **return_tangent=True** for straight-reference frames only.
Curved references are rejected on this path. The resulting 9×9 **tangent_Pa** is the
derivative d vec(P) / d vec(F), in row-major order for both matrices. It is not
a six-component Voigt tensor. The default does not import JAX and returns no
tangent. The experiment uses optional JAX/JAXlib 0.4.35 in float64 on CPU; no
additional package dependency is required for the default equilibrium solve.
Use the optional `fibernet[periodic-tangent]` extra on a supported CPU wheel
combination (Python 3.10–3.13).

The tangent differentiates the same native segment energy and eliminates
admissible periodic micro degrees of freedom about the accepted endpoint.
It checks the independently differentiated energy, force stationarity,
and Piola reaction before condensation. The micro Hessian must be positive
and numerically resolved. Negative or weak modes, unresolved screw logarithms,
and loss of resolution during condensation raise an error instead of being
regularized. This check does not establish global branch stability, tangent
validity at a bifurcation, contact response, or mesh convergence.

JAX CPU 0.4.35 requires Python 3.10 or newer. Its distribution offers
platform-specific wheels for Linux, Windows x86-64, and macOS; supported
architecture/CPython combinations differ. Only Linux CPython 3.12 is
validated by this prototype. See the [0.4.35 wheel list](https://pypi.org/project/jaxlib/0.4.35/#files).
