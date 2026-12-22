# Open pressure-end Stokes flow on a Tet4 pore

The experimental `solve_open_pressure_stokes` method accepts the existing
FiberNet `Tet4Bundle`, with one face-connected fluid domain and planar
x-min/x-max open faces. Remaining exterior surfaces are no-slip. Use SI
viscosity (Pa·s) and pressure difference (Pa); positive difference drives
positive x flow. The elastic placeholders in the fluid bundle are not used
by this calculation. Each cap must have an unconstrained pressure-work velocity
trace; refine triangular caps whose vertices and edges all touch no-slip walls.

This is a gradient-form Taylor–Hood P2/P1 Stokes solve with natural pressure
loads at fixed open caps, not a periodic body-force method, a prescribed
velocity inlet, or a fully coupled fluid–structure solution. The outlet
pressure load defines the reference, rather than enforcing its recovered
nodal pressure. Vertex arrays of the native P2 velocity are samples, not the
complete quadratic field. Use the integrated terminal flux for quantitative
flow comparisons.

Install the optional NGSolve 6.2.2608 native runtime separately on CPython
3.12, together with FiberNet's `solid-iterative` extra for the default
PyAMG-preconditioned solver. Use `solver="direct"` to compare with native
UMFPACK when available. The API is bounded by mesh counts and raw operator
size; the direct option admits at most 8,000 cells. These caps do not
guarantee a peak-memory limit. This does not change
existing periodic-flow or core dependency behavior.

## Start from a voxel mask

Run the [voxel duct example](../examples/open_stokes_voxel_import.py) from the source checkout:

```sh
python -m examples.open_stokes_voxel_import
```

The example uses `True` for pore and voxel pitches in metres. Add `--solve`
to compute the flux. In this synthetic duct, the 96-tetrahedron mesh was 5.8%
below the analytical flux; 6,144 tetrahedra reduced the error to 0.049% at the
same physical dimensions. Check mesh refinement before using flux quantitatively.

## Sweep pressure and viscosity on a fixed pore

```python
from fibernet.examples.tet4_solid_to_pore_flow import bundle
from fibernet.sim.tet4_open_stokes import sweep_open_pressure_stokes

pore_bundle = bundle()
# Each pair is (pressure drop in Pa, dynamic viscosity in Pa·s).
for case in sweep_open_pressure_stokes(pore_bundle, [(0.0035, 0.001), (-0.007, 0.002)]):
    print(case.pressure_drop_Pa, case.axial_flow_m3_s, case.dissipated_power_W)
```

One native solve supplies the integral flow rates and dissipated power for
up to 32 cases. Cap flow is outward-positive, in `(x_min, x_max)` order.
On an unchanged Stokes domain, flow scales as Δp/μ and
power as Δp²/μ; reversing Δp reverses flow, not dissipation. Use a separate
solve for each new geometry or wall condition and use the single-case API
if you need the velocity field.

## Recompute flow after solid loading

For a conforming solid and pore mesh, transfer the solid displacement to a
new pore geometry before solving the open-pressure flow.

When using FiberNet static elasticity, let the prepared wall verify the solid
reference before solving:

```python
from fibernet.sim.tet4_open_stokes import solve_open_pressure_stokes
from fibernet.sim.tet4_pore_interface import prepare_conforming_pore_wall

wall = prepare_conforming_pore_wall(solid_bundle, pore_bundle, solver="cg")
mechanics, loaded = wall.solve_static_and_deform(
    solid_bundle, forces_by_id=forces, fixed_dofs_by_id=supports,
)
flow = solve_open_pressure_stokes(loaded, viscosity_Pa_s=1e-3, pressure_drop_Pa=0.8)
```

The checked path accepts reordered rows and different materials on the same
reference. It requires exact coordinates, connectivity, stable node and cell
IDs, and the original length unit.

For displacements from a separate solve, use `wall.deform` directly.
Compute the displacements on the same solid reference mesh used to prepare the
wall. Rows can be reordered if paired with the corresponding node IDs, but
matching IDs alone do not verify reference coordinates or connectivity. You can
reuse the prepared wall when only the material changes on the same solid mesh.

```python
from fibernet.sim.tet4_open_stokes import solve_open_pressure_stokes
from fibernet.sim.tet4_pore_interface import prepare_conforming_pore_wall

wall = prepare_conforming_pore_wall(solid_bundle, pore_bundle, solver="cg")
loaded = wall.deform(mechanics.displacement_m, node_ids=mechanics.node_ids)
flow = solve_open_pressure_stokes(loaded, viscosity_Pa_s=1e-3, pressure_drop_Pa=0.8)
```

CG transfers wall motion for up to 8,000 pore vertices and 22,000 pore
tetrahedra, from solids with up to 4,096 vertices and 16,000 tetrahedra.
The outer box stays fixed. Keep the same pressure drop when comparing
geometries. The fluid does not load the solid.

### Compare several loaded pore geometries

Use `solve_matched_open_pressure_stokes_cases(reference, loaded_cases, viscosity_Pa_s=..., pressure_drop_Pa=...)`
when several material choices share the same unloaded pore and fluid drive.
It returns one reference result and an ordered tuple of case results (1–8).
Each loaded pore is solved separately; eligible small displacements can use the
same checked reference solution as an initial guess.

### Move a grip transverse to the flow

The pressure still drives flow along x. To move the right grip along
y without moving it along x or z, prescribe all three components. The
example below uses the left and right face node IDs of the bonded scaffold
and compares the two moves at the same pressure drop.

```python
# Reuse solid_bundle, pore_bundle and wall from the checked setup above.
options = dict(viscosity_Pa_s=1e-3, pressure_drop_Pa=3.5e-3, solver="amg")
reference = solve_open_pressure_stokes(pore_bundle, **options).axial_flow_m3_s
clamp = dict.fromkeys(left_ids, ("x", "y", "z"))
right_ids = set(right_ids)

for stroke_m in (-8e-6, 8e-6):
    grip = {node: {"x": 0.0, "y": stroke_m, "z": 0.0} for node in right_ids}
    mechanics, loaded = wall.solve_static_and_deform(
        solid_bundle, forces_by_id={}, fixed_dofs_by_id=clamp,
        prescribed_displacements_m_by_id=grip,
    )
    rows = [i for i, node in enumerate(mechanics.node_ids) if int(node) in right_ids]
    grip_reaction_N = mechanics.reaction_N[rows, 1].sum()
    flow = solve_open_pressure_stokes(loaded, **options).axial_flow_m3_s
    print(stroke_m, grip_reaction_N, flow / reference - 1.0)
```

On the synthetic three-path scaffold, +8 µm reduced flow and −8 µm
increased it, both by about 0.2% on the two tested grids (2,268 and 18,144
pore tetrahedra). At +8 µm the summed y reaction was 0.285 N on the coarse
grid and 0.192 N on the finer grid. To compare meshes at equal force,
keep the grip constraints and adjust the stroke on each mesh until the
net y reaction matches. A fixed-displacement mesh check does not establish
a fixed-force result.

For larger solids, pass `solver="amg-cg"` to
`wall.solve_static_and_deform` if the default banded elasticity factor exceeds
its budget. This chooses the **solid** solver; `solver="cg"` on
`prepare_conforming_pore_wall` chooses the **wall-motion transfer** solver.
Use that same displacement and its stable node IDs to move the solid mesh
for DC conduction; use the returned pore mesh for Stokes flow.

In the fused round scaffold (12,730 and 19,511 pore tetrahedra), we moved
the right grip by ±2 µm along y and swapped the 0.5 and 1 GPa solid regions,
keeping the conductivity table fixed (left 500, right 1,000 S/m). At a fixed
3.5 mPa pressure drop and 1 mPa·s viscosity, +2 µm decreased flow by
0.15–0.18% and resistance by 2.5–3.1 ppm; −2 µm reversed both signs.
Neither transport solve feeds back into elasticity.

A [mirror-shear example](../examples/tet4_mirror_shear_flow.py) tests what
happens when the scaffold, not the pressure drop, loses symmetry.
Use the open-pressure setup above, then run `python examples/tet4_mirror_shear_flow.py`.
Add `--refined` for the finer grid. Opposite shear strokes give the same flow
in the symmetric control. Moving one voxel of a crosslink at unchanged solid
volume breaks that equality, and mirroring the modified scaffold reverses the
difference. At ±8 µm the half-difference divided by baseline flow is
about 82 and 84 ppm in magnitude on the two pore grids. This is a
fixed-displacement, steady-flow comparison, not pressure rectification.

### Compare two solid materials at equal grip force

```sh
python -m fibernet.examples.tet4_solid_to_pore_flow --open-pressure
```

Add `--refined` for 18,144 pore tetrahedra. The JSON compares loaded and
unloaded cap flow at 3.5 mPa for the same bonded scaffold at 0.6 N. Equal
force lets the two materials reach different grip displacements. For this
linear-elastic scaffold, doubling Young's modulus everywhere at fixed
Poisson's ratio and prescribed grip displacement instead doubles the
reaction, leaving the deformed pore and its flow unchanged to solver tolerance.

To save the unloaded and both loaded
velocity fields for ParaView, add `--velocity-vtu-dir results` (requires
Meshio and a new directory). The three VTUs contain tetra10 cells, velocity in
m/s and stable source IDs; the JSON names the files relative to that directory.

### Compare flow and resistance after the same solid deformation

On the same bonded scaffold, keep Young’s modulus at 1 GPa and the solid
conductivity at 1 S/m. Change Poisson’s ratio from 0.15 to 0.42 and adjust
each prescribed x stroke to give the same signed axial grip reaction, with
both end faces blocked transversely. Solve mechanics once per load case,
then reuse its displacement field to move the solid for end-to-end DC
and transfer wall motion to the pore for Stokes flow. Keep the electrode node IDs, 3.5 mPa pressure drop
and 1 mPa·s viscosity unchanged.

At +0.30 N on the two tested meshes, the flow drop changes from about
0.071% to 0.028–0.031%, while the axial resistance rise changes from
0.27–0.29% to 0.31–0.36%. The corresponding −0.30 N cases reverse the
sign of both responses. Both trends held on the two grids; the
percentages describe this synthetic scaffold and fixture. Neither
transport solution feeds back into the solid.

### Change the pressure direction without re-solving mechanics

For box-like pores with planar end faces, put the desired pressure axis
first in the coordinate array. Reuse the same unloaded and displaced
pore meshes; keep connectivity, stable IDs, and length units unchanged.

```python
from dataclasses import replace
from fibernet.sim.tet4_open_stokes import solve_matched_open_pressure_stokes

for axis, cols in {"x": [0, 1, 2], "y": [1, 2, 0], "z": [2, 0, 1]}.items():
    reference, deformed = solve_matched_open_pressure_stokes(
        replace(pore_bundle, points=pore_bundle.points[:, cols]),
        replace(loaded, points=loaded.points[:, cols]),
        pressure_drop_Pa=3.5e-3, viscosity_Pa_s=1e-3,
    )
    print(axis, deformed.axial_flow_m3_s / reference.axial_flow_m3_s - 1)
```

Here `loaded` is the pore mesh from the checked wall transfer above.
Both meshes must retain planar caps for each tested axis. A positive
pressure drop drives flow from the minimum to the maximum face, with no
slip on the remaining walls. These are separate tests, not a permeability
tensor. Returned velocity components use the rearranged basis.

## Compare material placement under two loading controls

From the source checkout, with the open-pressure dependencies above:

```sh
python -m benchmarks.tet4_pore_material_placement --refined
```

The benchmark moves the same stiff material volume between axial fibers and
crosslinks, then compares pore flow at equal grip stroke or equal axial
reaction. Use no flag for the coarse open-pressure case, or use
`--periodic` with the `pore-flow` extra for a coarse periodic comparison.
The stiffness law is linear, and flow does not feed back into the solid.

## Fused round-fiber scaffold

```sh
python -m pip install "fibernet[solid-iterative]" "gmsh==4.13.1" "ngsolve==6.2.2608"
python -m fibernet.examples.tet4_round_pore
```

Use CPython 3.12. On Linux, the Gmsh wheel also needs the system GLU library.
Add `--refined` for a finer wall mesh on systems within the solver limits.
The same CAD partition produces both domains, with three round paths and five
fused crosslinks. The output reports the
grip reaction, solid CAD and mesh volumes, and the two cap flow rates.
The model transfers the solid's 2 µm extension to a stationary pore solve.

Add `--dc` to also compare electrical resistance through the same solid
before and after loading. The grips act as electrodes (1 mV difference),
with conductivity defaulting to 1,000 S/m. The JSON includes resistance, Joule
power and a linearized resistance prediction. Both fields use the same
solid displacement; neither field feeds back into the mechanics.

Use `--graph reference` and `--graph extra-crosslink` to compare two
scaffolds built from straight `StructureGraph` edges. Both use the same
meshing, pressure and loading settings. The extra diagonal is joined only
at its defined endpoints. This example supplies the graphs; it does not
import arbitrary graph files or infer welds.

Add `--reuse-initial-guess` to initialize the loaded solve from the unloaded
solution on compatible meshes. In Python, use
`solve_matched_open_pressure_stokes(reference, deformed, **flow_options)`.
The solver still assembles and checks both cases. It solves the loaded
case independently when the mesh numbering or topology does not match,
or when the starting guess does not give an acceptable result.

Use `--materials uniform`, `--materials soft-left` or `--materials soft-right`
to compare elastic layouts on one conforming two-region mesh. The split is
at x = 1.5 mm. The soft region has Young's modulus 0.5 GPa instead of 1 GPa;
both regions use Poisson's ratio 0.3. To set regional conductivity at fixed
material properties during loading, add `--dc --conductivity 1=500 --conductivity 2=1000`
(S/m). Tag 1 is the left region, tag 2 the right. Supply every tag.
The grip still moves 2 µm, so compare reactions as well as transport.
Without `--materials` the example uses its original one-region mesh.

For an equal-force comparison, pass `--grip-force-n 0.06`. This sets
the total axial reaction on a grip that translates as one piece. The example
calibrates its movement with linear elasticity, then checks the reaction
before solving flow and DC. Use `--grip-force-n -0.06` for matched compression
on the same scaffold. The movement magnitude must be 0.02 to 5 µm. Without
this flag the extension stays fixed at 2 µm. This small-strain comparison
does not model compressive buckling or newly formed contacts.

For a force distributed across the solid surface instead of a translating
grip, use:

```bash
python -m fibernet.examples.tet4_round_pore --graph reference --dc --refined --surface-force-n -0.06
```

The right cap is free to deform, and the reported traction (Pa) is the
signed force divided by its undeformed mesh area. The pore pressure drop
is a separate input. `--surface-force-n` and `--grip-force-n` cannot be
combined.

To compare boundary conditions at the same force, replace the final option
with `--grip-force-n -0.06`. At the default pressure drop, the refined scaffold
shows a flow increase of 0.0266% under surface traction and 0.0192% under a
translating grip. Resistance decreases by about 0.085% in both cases. A coarser
mesh gives the same flow ordering.

Set the shared pore conditions with `--pressure-drop-pa 0.0035 --viscosity-pa-s 0.001`
(the defaults). Use a nonzero difference p(x-min) minus p(x-max). A negative
value reverses flow, not the solid grip load. In this one-way Stokes model,
both flows scale with pressure drop divided by viscosity. Add
`--match-reference-flow` to report the signed pressure drop and pumping
power the loaded geometry needs to maintain the reference flow. This
uses the same two linear Stokes solves. Any saved fields retain their
original, equal-pressure load. Use the solver’s accepted pressure range if
you rerun at the predicted load.

Add `--attribute-flow` to split the change in signed-pressure pumping power
between the viscous and pressure–divergence terms of the matched geometry
change. It reuses the two solved states with fixed caps and driving conditions.
These terms are not local dissipation. Closure is measured against the larger
state's pumping power; it does not certify a near-zero difference.
If attribution reports `Stokes element work does not close`, omit
`--reuse-initial-guess` and rerun with independent solves.
With `--fields`, color `deformed-pore.vtu` by
`geometry_pumping_power_change_W` to inspect the signed cell contributions.

Add `--fields result.zip` to save the unloaded and loaded meshes with
solid displacement, quadratic pore velocity, and pressure in pascals. The
signed pressure is linear on each tetrahedron. Its reference is zero applied
normal traction at the high-x cap, not prescribed pointwise zero pressure.
With `--dc`, the solid files
also contain voltage, current density and integrated Joule watts per cell.
Unpack the ZIP and open the four SI VTU files in your viewer. The ZIP contains
a manifest with field checksums and the same summary printed by the command.
This option needs Meshio and a new path on a filesystem with hard links.

With `--dc --attribute-dc`, the summary also attributes the terminal power
change to each material region. When exporting fields, color the loaded solid
by `geometry_power_change_W` to see signed cell contributions at fixed voltage
and the same conductivity map in both states. Positive contributions favor
lower terminal resistance; these are not local Joule-heating differences.

Add `--conductivity-response` with `--dc` to report how the loaded/unloaded
resistance ratio responds to conductivity in each region. The log-log slope
is the unloaded Joule power share minus the loaded share. The same conductivity
change is applied to both fixed geometries, with no additional solves.


### Match solid resistance before comparing flow

From a source checkout, use the same installation as the round-fiber example:

```sh
python examples/tet4_round_matched_resistance.py
python examples/tet4_round_matched_resistance.py --refined
```

On one fused scaffold, the axial-only case sets the DC resistance target.
For opposite 2 µm lateral grip shifts, adjust the axial shift to match that
resistance, keeping material and electrodes fixed. At 3.5 mPa the two sheared
pores carry different flows. Adjusting pressure and rerunning each pore to
match the axial case's flow gives about a 0.33% pump-power difference between
the two shear cases on both meshes. This synthetic example uses a one-way
displacement transfer and steady Stokes flow.

## Worked example: when a narrower passage increases flow elsewhere

The [three-dimensional feeder example](../examples/feeder_repartition_stokes.py)
uses one common narrow inlet, three curved passages and one shared exit. It
builds two meshes and changes only the throat of one passage, holding the
pressure drop at 3.5 mPa and viscosity at 1 mPa·s. It uses the bounded direct
solver and writes both quadratic velocity fields as VTU.

From the repository checkout, use CPython 3.12. On Linux, the Gmsh wheel
also needs the system GLU library (for example, `libglu1-mesa` on Debian
and Ubuntu).

```sh
python -m pip install "fibernet==4.40.0" "gmsh==4.13.1" "meshio==5.3.5" "ngsolve==6.2.2608"
python examples/feeder_repartition_stokes.py shared-feeder-results
```

Use a new output directory. The validated meshes had 5,822 and 4,582
tetrahedra. At the shared comparison section, the other two passages
carried about 27% more flow in the narrowed case, while the total outlet
flow fell by about 29%. Use `summary.json` for the signed section and
cap fluxes; the VTUs are for inspecting the field. The two geometries are
synthetic and fixed during each solve. This demonstrates redistribution for
this shared-inlet geometry, not transient or fluid–structure coupling.

## Export the complete quadratic velocity to VTK

Opt in at solve time if the full P2 velocity is needed for visualization.
The default still returns only velocity samples at the original vertices,
and does not build the P2 field or import Meshio.

```python
from fibernet.sim.tet4_open_stokes import (
    solve_open_pressure_stokes, write_open_stokes_velocity_vtu,
)

result = solve_open_pressure_stokes(
    pore_bundle, viscosity_Pa_s=0.001, pressure_drop_Pa=0.0035,
    include_quadratic_velocity=True,
)
write_open_stokes_velocity_vtu("pressure-flow.vtu", result.quadratic_velocity)
```

The writer needs Meshio 5.3.5 and an existing destination directory that
supports hard links. It publishes a complete new VTU without overwriting
an existing path and rejects files larger than 16 MiB. The detached field stores SI coordinates
and velocity on corners and shared edge midpoints of VTK tetra10 cells.
Coordinates are metres and velocity is metres per second, regardless of
the input length unit. This is a full quadratic velocity representation on
affine cells, not streamlines or time-resolved trajectories. The two unsigned
integer components of `source_node_ids` repeat a vertex's original ID
or list the two original endpoint IDs (ascending) of a midside point.
`source_cell_id` stores the original tetrahedron IDs. Do not coerce these
identifiers to floating point. Use integrated cap flow, not visual line
counts, to compare throughput.

## View a saved velocity field without rerunning the solve

Install the optional `browser-viz` extra for VTK, Trame and vtk.js. To plot
a quadratic velocity file that you created with the writer above:

```sh
python -m fibernet.viz.stokes_browser pressure-flow.vtu
```

Open `http://127.0.0.1:8765` on the computer running the viewer. This is
a loopback-only postprocessor, not a remote service or a file upload.
It accepts only regular, locally generated files in FiberNet's single-piece
tetra10 format, not arbitrary VTK datasets. It does not need the NGSolve solver to replay a saved file.
Use `--from-max-x` to seed from the high-x cap, the inlet for negative
pressure drop. It does not reverse
the stored velocity. The boundary button shows the entire fluid-domain
boundary, including the outer duct. Lines are computed steady streamlines;
use integrated cap flow from the solver for quantitative comparisons.
The speed colors clip above the 99.5th percentile of the displayed lines.
For a VTU saved with `include_pressure=True` or exported with the paired
solid-to-pore example's `--fields`, add `--pressure-slice 0.47`. The **Pressure section**
button switches to a cut 47% of the way along x. It interpolates the
saved linear pressure in Pa inside the pore volume and uses a zero-centered
scale for that file.

For a planar extreme-x boundary with several separate openings, add
`--cap-components`. The 49-seed budget reserves at least one seed for each
edge-connected opening and distributes the rest by area. The viewer reports
how many openings produced a streamline. This setting is for inspection, not
flow weighting, and does not change the saved field.

### Quantify the flow through separate openings

Once a solve has exported the native quadratic velocity VTU, integrate the
saved solution through each opening without rerunning the solver:

```bash
python -m fibernet.analysis.stokes_cap_flux results/velocity.vtu
```

The JSON report groups triangles sharing a complete edge on each extreme-`x`
cap. Each opening includes its area, centroid and signed volumetric flow in SI
units. Positive flow leaves the domain, independent of the pressure-gradient
direction. Use the total for each cap and the relative cap imbalance as a
cap-balance check, not proof of zero interior divergence or wall leakage.
Two zero cap totals yield zero imbalance. A count of displayed streamlines is
not a flow fraction. Use geometric location, not array position, to compare
openings against the viewer, which orders components differently.

This command integrates the affine quadratic velocity basis and accepts the
native FiberNet quadratic VTU export, not curved cells or arbitrary external
VTU files. NumPy and SciPy suffice to inspect the saved data. For Python use
`from fibernet.analysis.stokes_cap_flux import audit_saved_stokes`.


### Compare throughput and velocity redistribution on the same caps

Use two native velocity exports to separate the change in total flow from
a change in the distribution of normal velocity across the ends.

To try the comparison without running the solver, save
[`reference.vtu`][stokes-reference] and [`candidate.vtu`][stokes-candidate]
in the same directory. They contain two manufactured velocity fields on a
triangular prism, not simulated or measured flows.

With FiberNet 4.40.0 or later, run this in Python from that directory:

```python
from fibernet.analysis.stokes_cap_comparison import compare_saved_stokes_caps

report = compare_saved_stokes_caps("reference.vtu", "candidate.vtu")
outlet = report["x_max"]
print(f"{outlet['throughput_ratio']:.2f}")                 # 1.02
print(f"{outlet['normalized_profile_residual_L2']:.2f}")    # 0.02
```

The signed outlet flux goes from 0.50 to 0.51 m³/s. The first result is the
ratio of those fluxes; the second is the remaining velocity-profile change
relative to the reference, after removing that uniform scaling. The files
are ordered: swapping them gives a throughput ratio of about 0.980392 and
a profile residual of about 0.019220.

With FiberNet 4.41.0 or later, the shell command below writes the same
report as JSON. PyPI 4.40.0 supports only the Python API above.

```sh
python -m fibernet.analysis.stokes_cap_comparison reference.vtu candidate.vtu
```

[stokes-reference]: https://raw.githubusercontent.com/GellmanSparrowS/fibernet/946f73a7a17b7f7ab8820b98dfa8d9a323d4209d/tests/fixtures/stokes_cap_cli_v1/reference.vtu
[stokes-candidate]: https://raw.githubusercontent.com/GellmanSparrowS/fibernet/946f73a7a17b7f7ab8820b98dfa8d9a323d4209d/tests/fixtures/stokes_cap_cli_v1/candidate.vtu

The extreme-`x` cap planes and their physical triangles and edge midpoints
must match exactly, independently of point and cell numbering. Both fields
must have nonzero flux of the same direction on each matched cap. The two
values express the candidate-to-reference signed flux ratio and the
relative L2 norm of the remaining normal velocity after that uniform scaling
is removed. For example, a proportional speed-up changes the first value
but leaves the second at zero. The routine treats all triangles on each cap
together. It does not reconstruct load conditions, infer permeability, or
trace fluid paths through the interior. Check that the cases use comparable
loads and boundary conditions before interpreting the difference.

To compare two solved fields on the same caps, run the loaded-scaffold
example with a fresh output directory and compare its baseline with the
1 GPa case:

```bash
python -m fibernet.examples.tet4_solid_to_pore_flow --open-pressure --velocity-vtu-dir stokes-fields
python -m fibernet.analysis.stokes_cap_comparison stokes-fields/baseline.vtu stokes-fields/loaded_1gpa.vtu
```

In this synthetic example, the grip reaction is +0.6 N and the pressure drop
and viscosity are unchanged. Outlet flow falls by about 0.10%, while the
relative L2 difference in the outlet normal velocity after throughput
scaling is 0.31% on the 2,268-cell pore grid and 0.35% with `--refined`
(18,144 pore cells; choose a new output directory). The loaded and unloaded
caps match within each grid. The residual describes redistribution on the
cap, not interior flow paths or mesh convergence.

## Consistent load transfer to a conforming solid

```python
flow = solve_open_pressure_stokes(
    current_pore, viscosity_Pa_s=1.0, pressure_drop_Pa=50.0,
    include_quadratic_velocity=True,
)
loads = wall.weak_open_stokes_wall_forces(
    current_pore, flow.quadratic_velocity, viscosity_Pa_s=1.0,
)
motion = solve_static_tet4(solid, forces_by_id=loads, fixed_dofs_by_id=supports)
current_pore = wall.deform(motion.displacement_m, node_ids=motion.node_ids)
```

Here `wall` is prepared by `prepare_conforming_pore_wall`. The returned
loads (N) are keyed by stable solid node IDs. They use the gradient-form
Stokes discrete weak momentum residual against the solid-compatible
linear test functions; match the pressure reference and viscosity to the
flow. This is a virtual-work transfer, not extrapolated surface Cauchy
stress. The outer box and admissible pore cell geometry remain fixed
under the existing wall-motion contract. Repeat the steady solves with
appropriate convergence and mesh checks for a static feedback study.
