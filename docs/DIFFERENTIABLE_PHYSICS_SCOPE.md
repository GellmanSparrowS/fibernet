# Differentiable linear network mechanics

`fibernet.ml.DifferentiableSpringNetwork`,
`DifferentiableBeamNetwork`, and `DifferentiableFEA` assemble stiffness
from the supplied reference coordinates and solve a linear equilibrium
problem. The beam has axial and Euler–Bernoulli bending stiffness in 2D,
with infinitesimal nodal rotations. It does not update member directions or
solve geometrically nonlinear equilibrium.

`DifferentiableFEA.from_structure_graph` returns float64 reference coordinates
so that short members retain their length away from the coordinate origin.
Use the returned coordinate dtype for coupled radii and loads; explicit
narrowing to float32 is a caller choice and may lose geometric precision.

The signed `stresses` output is cross-section-average axial stress, N/A.
`DifferentiableFEA` exposes `max_abs_axial_stress`, the largest absolute
value of that stress across elements. Its historical `max_stress` key
returns the identical tensor. For the optimizer, `objective="stress"` and
`history["max_stress"]` retain the same axial-only meaning and numerical
behavior. They are not maximum outer-fiber normal stress or a fracture criterion.
Beam bending stiffness is included in displacement calculations even though the
stress output excludes bending. For circular sections, bending normal stress
would instead require recovering the section moment and evaluating N/A ± Mr/I.

For illustration, a straight cantilever of length 10 mm, circular radius
0.1 mm, modulus 1 GPa, with a transverse tip force of 2.35619 µN, has
zero mean axial stress and about 30 kPa bending normal stress at the fixed
outer fiber. Optimizing the axial measure alone cannot bound the latter.

Under a pure end moment giving total rotation θ, the linear beam tip is
(1, θ/2), normalized by reference length; the inextensible finite-rotation
circular arc tip is (sin(θ)/θ, (1−cos(θ))/θ). They agree asymptotically for
small θ but differ at π/2: (1, 0.785398) versus (0.636620, 0.636620).
Neither numerical regularization nor a rotation DOF makes this linear model
a finite-rotation solver.

For a separate, non-differentiable solver with explicit finite-translation
and rotation capabilities and its own limits, see
[Geometrically exact static frames](GEOMETRICALLY_EXACT_FRAME.md).
