# Experimental solid DC and one-way Joule heating

Use `solve_dc_tet4` from `fibernet.sim.tet4_dc` for a bounded steady scalar
potential solve on a Tet4 solid. Supply scalar conductivity or an exactly
symmetric positive-definite 3×3 tensor in global axes (S/m) by stable material
ID, and signed electrode potential in volts by stable node ID. Tensor
eigenvalues must be in 1e-6..1e6 S/m with ratio below 1e10; rank-deficient
tensors are rejected, not regularized. The same map is accepted by the
terminal DC solver and one-way Joule transfer. Include every node of each prescribed electrode patch.
Other exterior faces are insulated in the weak sense. Every connected
component needs at least one prescribed electrode node; a component with
only one prescribed potential level is passive, with exactly zero current
and Joule heat.

For resistance under deformation, choose the calculation by what you need:
- A **finite change**: use `compare_tet4_resistance` to compare two states.
- The **initial slope**: use [geometric resistance sensitivity](#check-a-geometric-resistance-sensitivity) at the reference shape.

```python
from fibernet.sim.tet4_dc_thermal import solve_dc_thermal_tet4

result = solve_dc_thermal_tet4(
    bundle,
    conductivity_S_per_m_by_material={1: 2.0, 2: 8.0},
    electrode_voltage_V_by_id={**left_electrode_V, **right_electrode_V},
    conductivity_W_per_m_K_by_material={1: 0.25, 2: 0.25},
    prescribed_K_by_id=held_temperatures_K,
)
```

The two conductivity maps are physically distinct. The electrical result
reports absolute and component-centered voltage, electrode currents in
amperes (positive into the solid), cell current density in A/m² and
dissipation density in W/m³. It checks that electrode work matches
integrated nonnegative cell power in watts. Centering rejects distinct
represented electrode voltages if they would become indistinguishable.

The same-call wrapper snapshots one validated mesh internally and uses it
for both phases; changing the original mesh between the two computations
does not change the transfer. Do not modify input arrays while they are
being snapshotted. Each cell receives the density `q_J = grad V · σ grad V` by stable
cell ID on that same mesh. The wrapper checks cellwise and nodal power
transfer and rejects loads outside the thermal numerical envelope or
unresolved nodal power contributions. It does not accept an external
electrical result, merge meshes, or export a reusable geometry binding.

The thermal solve uses prescribed absolute kelvin and cellwise volumetric
heat only. Electrical conductivity does not depend on temperature; this
is one-way coupling, not an electrothermal feedback calculation.
The wrapper takes prescribed voltages; it does not model electrode
contact resistance or transient heating. A small two-material bar verifies
integrated electrode and cap balances; it does not validate pointwise
temperature peaks on coarse or arbitrary meshes.

Set `solver="cg"` for one-way Joule transfer on up to 16,000 nodes and
60,000 Tet4 cells. Both solves use the same mesh and cell heat must
match exactly. The convection API continues to use the banded path.

## Calculate Joule heating at a prescribed current

First [solve for terminal voltages](#calculate-four-terminal-voltage-directly-from-the-drive-current)
using the desired current and equipotential pad groups. Replay every pad's
solved voltage in `solve_dc_thermal_tet4` on the same mesh, with the same
pad nodes and electrical conductivity. After a shape change, solve for the
terminal voltages again: the previous voltages need not give the same current.

At fixed drive current, a rise in two-terminal resistance increases total
Joule power (`I²R`); at fixed voltage it decreases power (`V²/R`).
This does not determine how the peak temperature changes.

## Save voltage, temperature and Joule power

Call `fibernet.io.tet4_results.solve_dc_thermal_tet4_to_vtu("heated.vtu",
bundle, **inputs)` with the same inputs as `solve_dc_thermal_tet4`.
It returns the simulation result and saves coordinates in metres, nodal
voltage and temperature, and cell Joule power in watts with stable IDs.
The diagnostic requires Meshio and a new output path.

## Solve DC on a larger solid

Choose the iterative solver for standalone DC conduction on a larger
tetrahedral mesh. It accepts the same bundle and physical inputs as the
default solver.

~~~python
from fibernet.sim.tet4_dc import solve_dc_tet4

result = solve_dc_tet4(
    bundle,
    conductivity_S_per_m_by_material=electrical_conductivity,
    electrode_voltage_V_by_id=electrodes,
    solver="cg",
)
~~~

The default remains `solver="banded"` (up to 1,024 nodes and 8,000 cells).
`solver="cg"` admits up to 60,000 nodes, 200,000 tetrahedra and 64 connected
components. It evaluates cell geometry in bounded batches, then independently
equilibrates and solves each component with a nonconstant boundary voltage. It allows up to 2,500 iterations per
active component with free nodes, and raises `ValueError` if convergence,
current balance, or power closure cannot be verified. Aim for a
well-shaped mesh and check the quantity of interest under refinement.

Stable IDs, field units and sign conventions are the same for both solvers.
`result.solver` names the selected method; `result.iterations` sums the
CG iterations across components, and `result.factor_entries` is zero for
CG because it uses no band factorization. In coupled Joule heating, the
same option uses the smaller limits above. The MCP interface does not expose it.

## Check a geometric resistance sensitivity

To see how current-aligned stretch and transverse contraction contribute
to the resistance slope in the small fused lattice, run:

~~~sh
python -m fibernet.examples.tet4_mechanoelectric_looped_network --geometry-breakdown
~~~

At fixed conductivity, transverse contraction contributes about one-third
of the initial slope in this example. The fixed-area graph model excludes
that contribution by design.

The fused three-path solid example holds scalar conductivity and electrode
membership fixed while moving the ends. To obtain the small-stroke
geometric resistance slope, run:

~~~sh
python -m pip install "fibernet[solid-iterative]"
python -m fibernet.examples.tet4_iterative_mechanoelectric_sweep --refinement 5 --initial-slope
~~~

For this specimen, refining from 67,584 to 132,000 tetrahedra changed the
zero-stroke slope by 0.011%, the reference resistance by 0.16% and the
end reaction by 0.35%. The slope components changed by 0.12% and 0.24% in
magnitude; check them separately if you use the decomposition. These are
mesh-to-mesh differences, not absolute error estimates.

A second control prescribes uniform dilation on the same network instead
of a grip load. For a geometric length scale (s), the resistance ratio
is (1/s) under fixed voltages. The normalized infinitesimal terms are
+1 along current and −2 transverse; rigid translation contributes zero.

### Choose the electrode direction independently of loading

~~~sh
python -m fibernet.examples.tet4_iterative_mechanoelectric_sweep --electrode-axes
~~~

Grip displacement along x is scaled in linear elasticity to give ±0.5 N
of reaction. The example measures resistance
between opposite x, y or z boundary electrodes. At +0.5 N on the default
mesh, resistance rises along x but falls along y and z. This is a
two-terminal result for these contacts, not a material tensor.

### Separate the Poisson ratio from the grip constraint

In the same synthetic fused lattice, keep Young’s modulus at 1 GPa and conductivity at 1 S/m. Measure resistance across the x, y and z electrode pairs at −0.5 N and +0.5 N of **axial grip reaction**, adjusting the prescribed x displacement for each material. Divide the resistance difference by its unloaded value and the 1 N interval. Use the same reference mesh and electrode node IDs before and after deformation. When Poisson’s ratio rises from 0.15 to 0.42, the axial resistance slope grows by 36% with lateral grip motion blocked and by 41% with both grip faces free to slide laterally. The magnitude of the transverse slope drops by 29% and 14%, respectively.

The sliding check fixes x on the left face and prescribes x on the right. Three transverse degrees of freedom at two left-face nodes remove rigid-body motion; swapping which anchor also fixes z leaves the initial resistance slopes unchanged to numerical precision. The comparison isolates geometry at fixed conductivity on this fixture, rather than describing intrinsic piezoresistivity.

### Use your own Tet4 mesh and displacement field

~~~python
from fibernet.sim.tet4_resistance_attribution import tet4_geometric_resistance_sensitivity

sensitivity = tet4_geometric_resistance_sensitivity(
    reference_bundle, mechanics.displacement_m, node_ids=mechanics.node_ids,
    conductivity_S_per_m_by_material=electrical_conductivity,
    electrode_voltage_V_by_id=electrodes, solver="cg",
)
print(sensitivity.reference_ohm, sensitivity.log_derivative)
~~~

This returns the derivative of (log R) at (t=0) for (x(t)=x_0+t u).
The direction (u) is in metres, even for a mesh stored in millimetres;
(t) is dimensionless. Multiply the sum of the two terms by
`reference_ohm` for ohms per unit (t). To report a slope per µm, divide
by the known grip amplitude in µm rather than by the largest nodal motion.

The function solves reference DC internally at two fixed voltage levels.
It keeps conductivity and electrode membership fixed and requires local
cell conditioning no worse than (10^6). Use
`compare_tet4_resistance` for a finite move or a prescribed conductivity change.

For tiny finite moves, use mesh coordinates near a local origin. A large
coordinate offset can round the moved node coordinates back to their original
values. Use the directional derivative above for an initial slope rather than
making the finite move smaller until its signal disappears.

### Include a prescribed conductivity direction

Use `tet4_resistance_sensitivity` from the same module and add
`log_conductivity_derivative_by_material`, including a zero for each
unchanged material. The rate is the derivative of log conductivity along
the same dimensionless path. At fixed electrode voltages, each material's
contribution to log resistance is minus its rate times its share of
reference Joule power. A phase carrying no current contributes zero.

The result separates geometry and material terms; the sum is the
first-order change. Supply material rates from your model or experiment.
This calculation does not fit a material law or predict finite changes.

Cancellation can depend on electrode placement. In the synthetic three-path
lattice, a prescribed soft-phase log conductivity increase of about 0.176%
per 1.5 µm of axial grip motion nearly cancels the axial initial resistance
change, while transverse electrodes still read about −0.12% per 1.5 µm.
The same rate was used on all three meshes; it is an example input, not a
fitted material coefficient. Cancellation of a slope does not imply zero
resistance change at finite displacement.

## Read a four-terminal voltage under load

With FiberNet 4.74.4 or newer, run `python -m fibernet.examples.tet4_four_terminal_mechanoelectric`.
The checkout command `python -m examples.tet4_four_terminal_mechanoelectric` still works.
The example uses the existing static and DC solvers on the same fused 3D
network before and after a 1.5 µm grip displacement. It drives 10 µA
through one pad pair and reads the voltage of a second pair. Each sense
pad is equipotential and has zero **net** current; it can still redistribute
current locally. The signed sense-voltage difference divided by the drive
current is transfer resistance, not the resistance of the drive pair.

For a fixed drive voltage, use that voltage times `r4_ohm / drive_r_ohm`
in each state, with the sense pads still present. In the 28,512-cell example,
keeping the drive voltage at the value that gave 10 µA before loading changed
the sense voltage by +5.69 µV.

In this synthetic model, the 28,512-cell case gave a +17.3 µV change in
sense voltage, or +0.096% in transfer resistance. Across the three tested
grids the relative change was +0.096% to +0.098%. Start with the default
coarse example; `--refinement 2` and `--refinement 3` use the
`solid-iterative` extra.

When using your own mesh, align mechanics displacements to the reference
`node_ids` before converting metres to the mesh length unit and adding them
to the points. Checking element orientation alone does not catch a mismatch.

### Calculate four-terminal voltage directly from the drive current

```python
from fibernet.sim.tet4_dc import solve_dc_tet4, solve_terminal_dc_tet4

pad_ids = (drive_high_ids, drive_low_ids, sense_high_ids, sense_low_ids)
pads = tuple(tuple(map(int, ids)) for ids in pad_ids)
reading = solve_terminal_dc_tet4(
    mesh,
    conductivity_S_per_m_by_material=conductivity,
    electrode_node_ids=pads,
    currents_A=(10e-6, -10e-6, 0, 0),
)
sense_voltage_V = reading.terminal_voltage_V[2] - reading.terminal_voltage_V[3]
```

The last pad sets the voltage reference. The first solve returns terminal
readouts only. To recover spatial current density and Joule heating, set every
node of each original pad to its returned voltage on the same mesh:

```python
fields = solve_dc_tet4(
    mesh,
    conductivity_S_per_m_by_material=conductivity,
    electrode_voltage_V_by_id={
        node: float(voltage)
        for pad, voltage in zip(pads, reading.terminal_voltage_V)
        for node in pad
    },
    solver="cg",
)
```

Group `fields.electrode_current_into_solid_A` by stable `fields.node_ids` and
check that the pad totals match the prescribed currents within solver tolerance.
A sense pad has zero net current, but its nodes can exchange current locally.
Keep both sense pads in the voltage map.

### Compare several drive currents on the same mesh

Use `solve_terminal_dc_tet4_cases` to share one DC matrix across 1–8
current cases. The mesh, conductivity and ordered electrode groups stay fixed.
Each case returns the same terminal result as a single solve, in input order.

```python
from fibernet.sim.tet4_dc import solve_terminal_dc_tet4_cases

forward, reciprocal = solve_terminal_dc_tet4_cases(
    mesh,
    conductivity_S_per_m_by_material=conductivity,
    electrode_node_ids=(drive_high_ids, drive_low_ids, sense_high_ids, sense_low_ids),
    current_cases_A=((10e-6, -10e-6, 0, 0), (0, 0, 10e-6, -10e-6)),
)
```

This is for terminal readouts on one geometry, not for swapping materials
or transferring a loaded shape. For spatial current fields, use the
fixed-voltage solve below.

On a mesh with a narrow reduced matrix band, pass `solver="banded"` to
either current-driven terminal call. A batch reuses one factor while checking
each result separately. This option refuses plans beyond the existing
factor-entry budget; use the default `"cg"` for wider bands. A direct solve
reports zero CG iterations.

### Separate deformation from conductivity drift

The [six-pad checkout example](../examples/tet4_six_terminal_identifiability.py)
drives three fixed electrode pairs in turn. The other pads remain
equipotential with zero net current. It estimates axial strain, common
conductivity drift and the contrast between two materials from three
resistance changes. Use the unloaded readings for each mesh as its baseline.

```sh
python -m examples.tet4_six_terminal_identifiability
```

Use `--max-refinement 3` with `fibernet[solid-iterative]` to compare grids.
This is a synthetic test with ideal electrodes.

The [shear example](../examples/tet4_six_terminal_shear.py) keeps the same six pads
and adds one current drive from the right end to the far transverse pad. Compare
the reciprocal transfer voltages after removing axial strain and conductivity
changes. Keep the grips fixed and calibrate on the same mesh and loaded
reference shape used for inference. Subtracting the baseline voltage removes
the offset, not a change in sensitivity. Transferring calibration between
meshes can reverse the inferred shear direction in this example.

### Compare equal amounts of stiff material at a matched grip force

With FiberNet 4.77 or newer, compare the same solid and pad IDs while varying
only elastic material placement. Put 0.75 mm³ of the 2 GPa phase at the ends
or in the center of the 1 GPa scaffold. Both phases conduct at 1 S/m. Scale
the small-strain rigid-grip displacement to match a 0.25 N total reaction.
Solve terminal voltages at the same prescribed currents on each deformed
geometry separately.

```python
from dataclasses import replace
import numpy as np
from fibernet.examples.tet4_mechanoelectric_looped_network import (
    BASE_ID, STIFF_ID, _bundle, _lattice,
)
from fibernet.sim.tet4 import solve_static_tet4
from fibernet.sim.tet4_dc import solve_terminal_dc_tet4_cases

# Reuse the synthetic example's millimetre fixture.
refinement = 1
points, tets = _lattice(refinement=refinement)
mesh = _bundle(points, tets, "stiff_half")
left = points[:, 0] == points[:, 0].min()
right = points[:, 0] == points[:, 0].max()
drive = (points[:, 1] < 1) & (points[:, 2] < 1)
sense = (points[:, 1] > 1) & (points[:, 2] < 1)
ids = lambda mask: tuple(map(int, mesh.node_ids[mask]))
pads = tuple(ids(mask) for mask in (right & drive, left & drive, right & sense, left & sense))
fixed = {**dict.fromkeys(ids(left), ("x", "y", "z")), **dict.fromkeys(ids(right), ("y", "z"))}
conductivity = dict.fromkeys(mesh.materials, 1.0)
grip_m = 1.5e-6

def sense_voltage(b):
    forward, reverse = solve_terminal_dc_tet4_cases(
        b, conductivity_S_per_m_by_material=conductivity, electrode_node_ids=pads,
        current_cases_A=((10e-6, -10e-6, 0, 0), (0, 0, 10e-6, -10e-6)),
    )
    v, w = forward.terminal_voltage_V, reverse.terminal_voltage_V
    np.testing.assert_allclose(v[2] - v[3], w[0] - w[1], rtol=1e-8)
    return v[2] - v[3]

def oriented_volumes(b):
    p = b[tets]
    return np.linalg.det(p[:, 1:] - p[:, :1]) / 6

cell_x = points[tets, 0]
regions = {
    "ends": (cell_x.max(axis=1) <= .5) | (cell_x.min(axis=1) >= 2.5),
    "center": (cell_x.min(axis=1) >= 1) & (cell_x.max(axis=1) <= 2),
}
volume = oriented_volumes(points)
before = sense_voltage(mesh)  # Same unloaded geometry and conductivity for both layouts.
for label, stiff in regions.items():
    np.testing.assert_allclose(np.abs(volume[stiff]).sum(), .75)
    case = replace(mesh, material_ids=np.where(stiff, STIFF_ID, BASE_ID))
    result = solve_static_tet4(
        case, forces_by_id={}, fixed_dofs_by_id=fixed,
        prescribed_displacements_m_by_id={i: {"x": grip_m} for i in ids(right)},
        solver="banded" if refinement == 1 else "amg-cg",
    )
    np.testing.assert_array_equal(result.node_ids, mesh.node_ids)
    reaction_N = result.reaction_N[right, 0].sum()
    if reaction_N <= 0:
        raise ValueError("Expected a positive tensile grip reaction")
    loaded = points + (1000 * .25 / reaction_N) * result.displacement_m
    if np.any(oriented_volumes(loaded) * volume <= 0):
        raise ValueError("Invalid deformed tetrahedron")
    print(label, f"{1e6 * (sense_voltage(replace(case, points=loaded)) - before):+.3f} µV")
```

The default grid gives +9.208 and +5.847 µV. At refinement 3, with
`solid-iterative` installed, those become +9.488 and +5.996 µV. Matching
0.75 µm displacement instead preserves the sense-voltage ordering on that grid,
while the center-stiff layout gives a larger drive-resistance change at
matched force, with or without floating sense pads. This is a one-way,
geometry-driven result for this fixture.

Keep those two loaded shapes and assign 0.7 S/m to 0.75 mm³ of reference
volume at the ends or in the center, with 1 S/m elsewhere. At 10 µA,
moving the lower conductivity to the center increases the contrast in the
load-induced sense-voltage change between the two elastic layouts by about 43% on both tested
grids. Relative to each conductivity map's own unloaded voltage, the
increase is only about 3%. Keeping the lower conductivity at the ends
instead roughly doubles the corresponding normalized drive-resistance
difference. The preferred placement depends on the readout.

### Locate the regions that affect the four-terminal reading

The drive-current heating map and the four-terminal sensitivity map answer
different questions. For sensitivity, solve with the drive pair powered
and then apply the same current to the sense pair. Keep the other
pair equipotential with zero net current. The dot product of the two current
densities gives the signed [reciprocal-field sensitivity](https://doi.org/10.1109/TBME.1971.4502787).

The example below uses the millimetre meshes from the four-terminal demo
and requires FiberNet 4.76.0 or newer. The first array is the derivative of
transfer resistance (Ω) with respect to each cell's log conductivity. The
second is the derivative of the **loaded-minus-reference sense voltage**
(µV) with respect to the same log-conductivity change in both states, at
fixed drive current.

```python
import numpy as np
from fibernet.examples.tet4_four_terminal_mechanoelectric import model
from fibernet.examples.tet4_mechanoelectric_looped_network import BASE_ID, STIFF_ID
from fibernet.sim.tet4_dc import solve_dc_tet4, solve_terminal_dc_tet4

reference, loaded, masks, solver = model(refine=1)
pads = [list(map(int, reference.node_ids[mask])) for mask in masks]
conductivity = {BASE_ID: 1.0, STIFF_ID: 0.7}  # S/m
current_A = 10e-6

def log_conductivity_sensitivity(mesh):
    def current_density(currents_A):
        readout = solve_terminal_dc_tet4(
            mesh, conductivity_S_per_m_by_material=conductivity,
            electrode_node_ids=pads, currents_A=currents_A,
        )
        field = solve_dc_tet4(
            mesh, conductivity_S_per_m_by_material=conductivity, solver=solver,
            electrode_voltage_V_by_id={
                node: float(V) for pad, V in zip(pads, readout.terminal_voltage_V)
                for node in pad
            },
        )
        np.testing.assert_array_equal(field.cell_ids, mesh.cell_ids)
        return field.current_density_A_per_m2

    drive = current_density((current_A, -current_A, 0.0, 0.0))
    sense = current_density((0.0, 0.0, current_A, -current_A))
    assert mesh.length_unit == "mm"
    vertices_m = mesh.points[mesh.tetrahedra] * 1e-3
    volume_m3 = np.abs(np.linalg.det(vertices_m[:, 1:] - vertices_m[:, :1])) / 6
    sigma = np.array([conductivity[int(i)] for i in mesh.material_ids])
    return -volume_m3 * np.einsum("ij,ij->i", drive, sense) / (sigma * current_A**2)

np.testing.assert_array_equal(reference.cell_ids, loaded.cell_ids)
baseline_sensitivity_ohm = log_conductivity_sensitivity(reference)
signal_sensitivity_uV = 1e6 * current_A * (
    log_conductivity_sensitivity(loaded) - baseline_sensitivity_ohm
)
```

Sum the cell values in a region to estimate the effect of a small uniform
log-conductivity change there. On the unloaded 28,512-cell demo mesh,
cells with centroids at `y ≥ 1 mm` accounted for about **7% of drive heating**
but **44% of net transfer-resistance sensitivity**. Cells with centroids in
a 0.25 mm cube starting at (2.25, 0.75, 0.25) mm had a positive summed
derivative: increasing their conductivity increased the signed transfer resistance. This does not imply that the drive resistance increases
or that the load signal follows the same trend.

### Sweep voltages without repeating the DC solves

For a fixed mesh, conductivity, and four disjoint electrode pads, three
unit-voltage solves give the terminal currents for any supported set of
voltages. The fourth pad fixes the reference. Rebuild the basis if the mesh, material
conductivities or assignment, or pad node IDs change.

```python
import numpy as np
from fibernet.sim.tet4_dc import solve_dc_tet4

# pad_node_ids: four ordered groups of stable node IDs.
# voltage_cases_V: one row of four prescribed voltages per case.
# solver: "banded" for the default example, "cg" for the refinements.
def pad_currents(volts):
    result = solve_dc_tet4(
        mesh, conductivity_S_per_m_by_material=conductivity, solver=solver,
        electrode_voltage_V_by_id={
            node: float(v) for pad, v in zip(pad_node_ids, volts) for node in pad
        },
    )
    by_node = dict(zip(map(int, result.node_ids), result.electrode_current_into_solid_A))
    return np.array([sum(by_node[node] for node in pad) for pad in pad_node_ids])

basis_A_per_V = np.column_stack([pad_currents(v) for v in np.eye(4)[:3]])
v = np.asarray(voltage_cases_V, dtype=float)
centered_V = v - v[:, 3:4]
currents_A = centered_V[:, :3] @ basis_A_per_V.T
joule_power_W = np.sum(centered_V * currents_A, axis=1)
```

Compute power from each case's voltage and current; power itself is not
linear in voltage. In the 28,512-cell example, a 24-case sweep took
about 0.32 s using three basis solves versus 2.60 s with separate solves
(one cloud benchmark, iterative DC). The largest relative disagreement
in terminal current across both geometry states was below 6 × 10⁻¹¹.

## Include heat exchange with an ambient

Use the same-mesh DC and thermal entry point with a convective boundary:

```python
from fibernet.sim.tet4_dc_thermal import solve_dc_thermal_tet4_with_convection

result = solve_dc_thermal_tet4_with_convection(
    bundle,
    conductivity_S_per_m_by_material=electrical_conductivity,
    electrode_voltage_V_by_id=electrodes,
    conductivity_W_per_m_K_by_material=thermal_conductivity,
    prescribed_K_by_id=held_temperatures,
    faces_by_node_id=[(node_a, node_b, node_c)],
    convection_W_per_m2_K=100.0,
    ambient_K=299.95,
)
```

The DC solve supplies the volume heat, checked against integrated cell
power and nodal heat by stable ID. The thermal solve computes convection
from the surface temperature. The convective and prescribed-temperature
heat exchanges are reported separately, positive into the solid.

The two stages share one copy of the mesh and its material records. Do
not mutate inputs while the call is reading them; thermal controls are
read in the thermal stage, not copied with the mesh. The solution is
steady and one-way: temperature does not change the electrical properties.

For [solid thermoelasticity on the same mesh](TET4_THERMOELASTIC.md#hand-off-a-solved-electrothermal-field-on-the-tagged-cad-solid),
key the absolute values in `result.thermal.temperature_K` by `result.thermal.node_ids`
and pass them as `temperature_K_by_id`.
