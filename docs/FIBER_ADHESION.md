# Fiber–sphere adhesion

The Python solver `fibernet.sim.fiber_adhesion.simulate_fiber_sphere_adhesion`
advances an axial `StructureGraph` and a free sphere. Node positions, fiber
radii and all controls use SI. The solver preserves stable node and edge IDs
and returns saved fiber positions plus per-step sphere position, velocity,
contact force, minimum surface gap and energy.

Use `work_per_length_J_per_m=0` for the repulsive control. Positive values
add a reversible, finite-range cohesive potential. The axial springs
carry tension and compression. The model does not include bending,
fiber–fiber contact, friction or fracture. A negative gap denotes soft
contact overlap, not an impenetrability constraint.

## Fiber dissipation

To dissipate energy through the fibers, set either or both optional controls
on `simulate_fiber_sphere_adhesion`:

- `fiber_drag_rate_per_s` adds mass-proportional drag to fiber nodes.
- `fiber_axial_eta_A_N_s` sets the axial viscosity times area. The dashpot
  coefficient on a straight segment is this value divided by its rest length.

Both default to zero and neither acts directly on the sphere. The returned
`fiber_dissipation_J` gives cumulative drag and axial losses in that order.
Add both columns to the mechanical total for the energy balance.

## Optional contact quadrature

Set contact_integration="checked_gauss" to try two Gauss rules for
well-resolved adhesive contact. Difficult poses use the reference evaluator.
Rule agreement is a numerical diagnostic, not an error bound. The default
remains the reference, and zero adhesion always uses the existing repulsive
path. Dense contact is checked in bounded tiles. The result counts each
contact evaluation route.

## Different coatings on one network

Pass `edge_work_overrides_J_per_m={edge_id: work}` to
`simulate_fiber_sphere_adhesion`. Keys are stable edge IDs from the input
`StructureGraph`; omitted edges use `work_per_length_J_per_m`. A zero
override removes attraction on that edge, not repulsion or fiber stiffness.
The interaction range is shared. For a mixed field the solver uses reference
quadrature (reported as `native:edge-material` when checked Gauss was requested).

On the generated web below, compare a uniform coating with spiral-only
coating at the same length-integrated nominal work:

```sh
python -m fibernet.examples.fiber_adhesion_web --output coating-pair --until 0.006 --compare-coatings
```

The comparison writes `uniform.npz`, `spiral_only.npz` and `summary.json`.
Equal nominal work is a material-budget control, not equal force or actual
energy transferred during impact.

## Generated benchmark

```sh
python -m fibernet.examples.fiber_adhesion_web --output web-6us
python -m fibernet.examples.fiber_adhesion_web --output web-3us --time-step 0.000003
```

The 16 anchored radial paths and continuous spiral share 97 junctions.
Both runs generate the same 897-node, 992-edge synthetic web, changing
only adhesion strength within each pair. Each saves two NPZ files and a
summary; `--until 0.006` runs the shorter impact-onset case.

Interpret the signed energy trace as kinetic, axial, contact and total
energy. The force and motion are advanced with an explicit timestep;
compare gap events and energy drift when refining it. Runs exceeding
0.1% ledger drift relative to the sum of absolute initial energy components are
refused; reduce the timestep. Large per-step motion relative to the
contact radius or adhesive range is also refused. This is not continuous
collision detection; check grazing events with a smaller step. A transient
positive gap followed by recontact is not escape.

Run the example in a fresh Python process if another native backend has
enabled flush-to-zero arithmetic. The solver does not change thread
arithmetic settings.
