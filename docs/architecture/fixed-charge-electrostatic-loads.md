# Fixed-charge electrostatic loads

The internal load evaluator maps prescribed charge on straight 3-D graph edges to translational nodal loads. A caller can pass those loads into the existing 3-D beam frame solver without changing structure, material, or prescribed constraints. These are snapshot loads: reevaluate at the deformed geometry for a coupled calculation.

- Charge is total coulombs per material edge. Stable edge IDs and explicit parent-fiber IDs identify the charged segments; direct same-parent interactions are omitted.
- The optional finite collector is a uniformly charged insulating rectangle in XY at z = 0. Its half extents and surface charge density are in SI; graph geometry uses the explicit length unit.
- The load result is aligned by stable node ID in newtons, with electrostatic potential energy in joules. Distinct charged edges must not interpenetrate. Subdivide curved fibers explicitly.

This model does not move charge, resolve an electrode potential, or integrate contact, deposition, or thermal bonding.

The evaluator rejects unsupported float64 scales. The 1 pm minimum modeled radii and segment lengths, and 1000 km coordinate bound, are numerical limits rather than material assumptions. Touching is distinguished from penetration using roundoff at the input scale.
For difficult close pairs with an edge-length ratio above one million, subdivide the longer edge. The adaptive quadrature fails explicitly if its subdivision budget cannot meet the tolerance.

## Grounded collector

Use `grounded_slab=(thickness_m, relative_permittivity)` for a planar dielectric backed by an infinite grounded conductor. Zero thickness is bare ground. Its surface is at `z = 0`. This boundary is distinct from a prescribed surface-charge sheet. Same-fiber image terms are retained even though direct same-parent interactions are omitted.

Run `python -m examples.fixed_charge_suspended_fiber` to compare bare and dielectric-covered ground on a single-mode, synthetic suspended fiber. The example traces the stable branch connected to gravity-only sag; it does not predict contact or deposition.
