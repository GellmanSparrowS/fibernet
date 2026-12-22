# Compressible hyperelastic Tet4

`fibernet.sim.tet4_hyperelastic.solve_hyperelastic_tet4` is an optional static
solver for straight, four-node tetrahedra. Importing it does not import NGSolve.
Install the optional provider separately (`pip install ngsolve==6.2.2608`).
The native backend uses Netgen and NGSolve's variation, Newton and UMFPACK.

```python
from fibernet.sim.tet4_hyperelastic import solve_hyperelastic_tet4

# bundle is an existing Tet4Bundle; the mapping keys are its stable IDs.
result = solve_hyperelastic_tet4(
    bundle,
    forces_by_id={tip_node_id: (0.0, 0.0, 2e-3)},
    fixed_dofs_by_id={clamp_node_id: ("x", "y", "z") for clamp_node_id in clamp_ids},
    gent_jm_by_material_id={fiber_material_id: 0.65},
    load_steps=12,
)
```

Geometry uses the bundle's declared length unit. Forces are in N and prescribed
displacements are in m, independent of geometry units; the optional
`prescribed_displacements_m_by_id` maps a stable node ID to its held Cartesian
components. Every connected body needs enough constraints to remove rigid
motions. A fixed component cannot also be prescribed through the displacement
map. Point loads are dead loads, not follower forces.

Each material retains its bundle Young modulus `E` in Pa and Poisson ratio
`nu`; missing Gent entries use compressible Neo-Hookean. With
`q = J**(-2/3) * tr(F.T @ F) - 3`, the reference-volume energy density is
`mu*q/2 + K*(J-1)**2/2` for Neo-Hookean; Gent replaces the first term with
`-mu*Jm*log(1-q/Jm)/2`. The Gent parameter `Jm` is dimensionless.

The result holds read-only displacement and constrained reaction rows keyed by
node ID, and deformation Jacobian and first Piola stress rows keyed by cell ID.
The `first_piola_Pa_by_cell` field is in Pa. A constrained reaction excludes any applied point
force at that component. Angular balance is checked using current positions.
The work field is a trapezoidal external-work diagnostic in J, not an exact
energy identity at finite load-step size.

Forces and prescribed nodal components ramp together from zero. A failed trial
is rolled back and retried at a smaller increment; unresolved failure returns
no state. A straight interpolation between accepted states must pass a
conservative deformation-domain screen. A final end rotation imposed by nodal
displacements does not make that proportional ramp a rigid rotation path.

**Scope:** small-to-medium conforming meshes (up to 6,000 nodes and 30,000
cells), bounded material contrast, and compressible P1 response
(`0.1 <= K/mu <= 10`, as an admission bound, not a mesh-accuracy guarantee).
Near-incompressible P1 volumetric locking can resemble artificial hardening;
it is not modeled here. No contact, plasticity, material failure, post-buckling
or stability claim. Check geometry and load-step convergence for each problem.
