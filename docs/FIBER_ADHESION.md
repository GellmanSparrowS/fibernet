# Fiber–sphere adhesion

The Python solver `fibernet.sim.fiber_adhesion.simulate_fiber_sphere_adhesion`
advances an axial `StructureGraph` and a free sphere. Node positions, fiber
radii and all controls use SI. The solver preserves stable node and edge IDs
and returns saved fiber positions plus per-step sphere position, velocity,
contact force, minimum surface gap and energy.

Use `work_per_length_J_per_m=0` for the repulsive control. Positive values
add a reversible, finite-range cohesive potential. The axial springs
carry tension and compression. The default fibers remain intact. Optional
[breakable crossings](#breakable-crossings) and
[breakable strand seams](#breakable-strands) can fail at preselected sites.
The model has no bending, fiber–fiber contact or friction. A negative gap
denotes soft contact overlap, not an impenetrability constraint.

## Fiber dissipation

To dissipate energy through the fibers, set either or both optional controls
on `simulate_fiber_sphere_adhesion`:

- `fiber_drag_rate_per_s` adds mass-proportional drag to fiber nodes.
- `fiber_axial_eta_A_N_s` sets the axial viscosity times area. The dashpot
  coefficient on a straight segment is this value divided by its rest length.

Both default to zero and neither acts directly on the sphere. The returned
`fiber_dissipation_J` gives cumulative drag and axial losses in that order.
Use `result.energy_ledger_J` for the full energy balance. It is a read-only
Python view in joules with one entry per step, including the initial state.
Subtract its first value to check drift. The serialized arrays are unchanged.

## Optional contact quadrature

Set contact_integration="checked_gauss" to try two Gauss rules for
well-resolved adhesive contact. Difficult poses use the reference evaluator.
Rule agreement is a numerical diagnostic, not an error bound. The default
remains the reference, and zero adhesion always uses the existing repulsive
path. Dense contact is checked in bounded tiles. For an initially resting,
uniformly coated web, a certified clear flight interval uses the
`certified-free-flight` route without dropping saved states.

## Different coatings on one network

Pass `edge_work_overrides_J_per_m={edge_id: work}` to
`simulate_fiber_sphere_adhesion`. Keys are stable edge IDs from the input
`StructureGraph`; omitted edges use `work_per_length_J_per_m`. A zero
override removes attraction on that edge, not repulsion or fiber stiffness.
The interaction range is shared. The checked Gauss option accounts for
each edge's coating and uses the reference solver for poses outside its
supported domain. Route counts report the actual fast or fallback route,
replacing the old `native:edge-material` label for mixed coatings.

`minimum_coated_surface_gap_m` is the signed minimum surface gap to an
edge with positive adhesion work, at each of the `steps + 1` states. A value below the
interaction range means a coated edge is inside the cohesive potential's
geometric support, not that the sphere is captured. The trace is `None`
when no edge is coated.

To separate attraction from the combined sphere contact force, set
`record_cohesive_force=True`. The read-only `sphere_cohesive_force_N`
array holds the signed cohesive force vector for every state. Subtract it
from `sphere_contact_force_N` for the repulsive part. A dry network
reports a zero vector; the optional field is otherwise `None` when
recording is off. Checked quadrature can fall back when the component
itself fails the numerical agreement check. A force trace does not
classify permanent capture. Opposing cohesive forces can also cancel
without removing the underlying interaction.
The strand-web CLI saves the same array to `trajectory.npz` when
`--record-cohesive-force` is passed.

On the generated web below, compare a uniform coating with spiral-only
coating at the same length-integrated nominal work:

```sh
python -m fibernet.examples.fiber_adhesion_web --output coating-pair --until 0.006 --compare-coatings
```

The comparison writes `uniform.npz`, `spiral_only.npz` and `summary.json`.
Equal nominal work is a material-budget control, not equal force or actual
energy transferred during impact.

## Breakable crossings

Use two distinct, coincident graph nodes (add the second with `merge=False`)
and pass their stable IDs in `junction_pairs=[(node_a, node_b)]`. Set
`junction_material=BilinearPointJunction(stiffness_N_per_m=..., peak_N=...,
fracture_work_J=...)` from `fibernet.sim.fiber_adhesion`. Opening is the
distance between the two nodes. The isotropic point bond softens
irreversibly, and after failure it neither carries force nor reattaches.
It is separate from sphere adhesion and does not break the strands.

`junction_pairs` in the result gives the entry order for
`junction_failure_steps` (-1 means not fully failed). The two
`junction_energy_J` columns are stored energy and cumulative rupture work.
The ledger includes both terms. These traces are absent without point bonds.
Point-junction dynamics is experimental. Failure steps, event counts and event times in the examples are raw numerical diagnostics, not quantitative fracture labels. For a point-junction-only run, set
`verify_junction_fracture=True` to compare the same physical duration at half
the time step. Use `verified_junction_failure_mask` for classification:
it refuses unverified or disagreeing results. Two-grid agreement
does not certify failure timing.

```sh
python -m fibernet.examples.fiber_junction_web --output crossing-dry
python -m fibernet.examples.fiber_junction_web --output crossing-fine --time-step 0.000001
```

The synthetic example separates 97 crossings in the generated orb web.
Choose a new output directory. Add `--coating spiral` to turn on sphere
attraction to spiral strands.

## Breakable strands

`fibernet.sim.fiber_strand.split_straight_spans(graph, {edge_id: fraction})`
copies straight spans into two physical halves. Pass each returned
`stencil` as a four-node entry in `body_seam_stencils`, and set
`body_seam_material` with a separate bilinear stiffness, peak force, and
fracture work. Transfer edge fields and recompute nodal masses on the new
graph. Both halves stay in sphere contact after the seam fails.

The seam opens in tension and weighted shear. Optional compression is
elastic; the example disables it. This is a model for declared rupture
sites, not automatic crack nucleation or fiber–fiber self-contact.
`body_seam_energy_J` stores reversible energy and cumulative fracture
work. The ledger includes both terms.

```sh
python -m fibernet.examples.fiber_strand_web --output strand-dry
python -m fibernet.examples.fiber_strand_web --output strand-coated --coating uniform-high
```

The synthetic 1,090-node web has 48 declared strand seams and 97
separable crossings. The two files record both rupture types and the
retained pieces. Use `--time-step 0.00000075` to check the same 9 ms
impact at finer resolution. For an 18 ms comparison with guarded
quadrature, run:

```sh
python -m fibernet.examples.fiber_strand_web --output strand-long --coating uniform-high --duration 0.018 --contact-integration checked_gauss
```

The reference remains the default. The summary records the evaluation routes.
A sphere still in contact at the last frame is not necessarily captured.

From the source checkout, `python -m examples.grazing_contact_timestep`
compares impulse over matched coarse and fine runs for a brief grazing contact.

### Same coating budget, different placement

Compare `uniform-low`, `spiral-matched` and `radial-matched` with the same
length-integrated nominal coating work. Hold the duration, time step and
integration method fixed across the three runs. For example:

```sh
python -m fibernet.examples.fiber_strand_web --output strand-radial --coating radial-matched --contact-integration checked_gauss
```

The two regional modes record the work per edge and the gap to coated
fibers in `trajectory.npz`. Nominal coating work is a property of the
assigned field, not the work done in the impact.

## Compare fixed and compliant web rims

```sh
python -m fibernet.examples.fiber_adhesion_web --output anchor-pair --compare-anchors --time-step 0.000003
```

The four runs use the same 913-node web and assigned nodal masses. The tips
of the 16 nonadhesive tails are fixed. The fixed case also pins the web rim;
the compliant case leaves it free. Both boundary conditions run dry and
coated, with the same 0.25 m/s initial sphere speed. Each trajectory records
the fixed node IDs and cohesive force separately from total contact force.
Force traces are indexed by solver step; `saved_steps` indexes the saved
fiber frames.

In this intact, undamped model, with the web coated, the sphere center reaches about
0.41 mm below the initial web plane with a fixed rim and 1.75 mm with a
compliant rim. The dry compliant case briefly develops a positive gap and
then recontacts. The coated compliant case shows no geometric gap above
0.1 µm lasting at least three steps in the 24 ms run; the sphere is still
moving downward at the end. These observations describe the finite window,
not permanent capture.

In the coated fixed-rim run, the geometric gap exceeds 0.1 µm for about
0.43 ms before recontact. During that interval, the cohesive force peaks at
8.4 µN and the repulsive force is negligible.

To include both strand rupture and junction failure, run the
[breakable web support comparison](../examples/fiber_strand_support_comparison.py):

```sh
python -m examples.fiber_strand_support_comparison
```

Both cases use identical dry tails and the same impact, changing only whether
the rim is fixed. Add `--time-step 1.5e-6` to check the 18 ms result.

## Generated benchmark

```sh
python -m fibernet.examples.fiber_adhesion_web --output web-6us
python -m fibernet.examples.fiber_adhesion_web --output web-3us --time-step 0.000003
```

The 16 anchored radial paths and continuous spiral share 97 junctions.
Both runs generate the same 897-node, 992-edge synthetic web, changing
only adhesion strength within each pair. Each saves two NPZ files and a
summary; `--until 0.006` runs the shorter impact-onset case.

The `energy_J` columns are kinetic, axial, contact and their mechanical
subtotal. The force and motion are advanced with an explicit timestep;
compare gap events and energy drift when refining it. Runs exceeding
0.1% ledger drift relative to the sum of absolute initial energy components are
refused; reduce the timestep. Large per-step motion relative to the
contact radius or adhesive range is also refused. This is not continuous
collision detection; check grazing events with a smaller step. A transient
positive gap followed by recontact is not escape.

Run the example in a fresh Python process if another native backend has
enabled flush-to-zero arithmetic. The solver does not change thread
arithmetic settings.

### One-way thermal replay of an impact

Run `python -m examples.impact_thermal_replay` from the source checkout to pass
a simulated three-dimensional impact trajectory to the transient thermal solver.
The two synthetic cases use the same total conductance at each sampled pose but
distribute it differently. They compare signed heat transfer and the sampled
local temperature peak without feeding heat back into the mechanical solve.
