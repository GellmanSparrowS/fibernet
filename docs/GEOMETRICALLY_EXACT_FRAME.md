# Geometrically exact static frames

Install the optional Exudyn backend with an upstream wheel available
(Python 3.10 or newer). The native CI acceptance target is CPython 3.12
on Linux x86-64, Windows amd64, and macOS arm64/x86-64:

```bash
pip install "fibernet[exudyn]"
```

`solve_geometrically_exact_frame_3d` computes static equilibrium of welded
circular beams with finite translations and rotations; smooth reference curves
are opt-in. Node controls
use stable IDs, force in N and moment in N·m; graph geometry uses the declared
length unit.

For displacement-controlled static loading, pass a stable-node-ID map of
full translation vectors in meters, e.g.
`prescribed_displacements_m_by_id={b: [1e-5, 0, 0]}` instead of applied
loads. Rotations are free unless the node is listed in
`fixed_rotation_node_ids`. Translations ramp from zero; the bounded model
requires a clamped node per component and imposed vector norms ≤ 0.15 times
the median reference member length. Applied forces at other nodes can be
ramped along with prescribed translations; simultaneous nonzero moments or
forces on prescribed nodes are rejected. `result.prescribed_work_J` and
`result.applied_force_work_J` report separate trapezoidal work integrals over
accepted increments, or None when absent. The applied-force integral excludes
moment work. Check both under load-step refinement.

```python
import numpy as np
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.geometrically_exact import solve_geometrically_exact_frame_3d

g = StructureGraph(dimension=3, tolerance=1e-12)
a = g.add_node((0, 0, 0))
b = g.add_node((0.01, 0, 0))
g.add_edge(a, b, radius=3e-5)
E = 1e9
I = np.pi * (3e-5)**4 / 4
result = solve_geometrically_exact_frame_3d(
    g, length_unit="m", fixed_node_ids=[a],
    moments_by_id={b: [0, 0, E*I*1.35/0.01]},
    material_override=Material(youngs_modulus=E),
)
print(result.displacements_m, result.strain_energy_J)
```

With no material override, graph edge materials are used. Supply one Material
to override the whole frame, or a mapping from stable edge IDs to selected
Material values. The input graph is unchanged.

This experimental backend uses Exudyn 1.14.6 via its public Python API. It
admits 1–160 edges and at most 1024 native beam segments, explicit fully
clamped supports, isotropic elastic circular sections and world-fixed dead
loads. The size bounds limit assembly, not sparse fill-in or convergence.
For curved edges, pass a positive `reference_tolerance_m` to interpret the
stored intermediate points as a chord-parameterized cubic spline. Hard corners
require explicit graph nodes and separate edges. Reference tolerance is an
interpolation estimate, not a contact or mesh-convergence guarantee.

`result.edge_geometry[edge_id]` exposes centerline stations relative to
`result.geometry_origin_m`, and initial and deformed continuous segment arc
lengths in meters. For an ideal resistor with fixed conductivity and area,
use these arc lengths rather than the endpoint chord. Run
`python -m fibernet.examples.curved_frame_transport` for a complete example.

The method guards accepted rotational charts and element screw-log branches and
reports equilibrium, weld constraints and a translation resolution diagnostic.
Newton includes the derivative of inter-member weld reactions for joined frames;
this improves the tangent without certifying convergence or stability.
For mechanism analysis, `result.edge_strain_energy[edge_id]` gives
`axial_J`, `shear_J`, `torsion_J` and `bending_J` from the relative
section strains, with each component measured from the stress-free
reference configuration. Their sum is checked against native elastic
potential energy. These are stored energies, not work or dissipation.
For consistent shear, the original shear slot includes span-bending
flexibility; its shear_kind is effective_including_span_bending, not physical
shear energy alone. For finite compatible straight circular sections,
edge_physical_strain_energy separately partitions this flexibility using the
effective section data and native resultants from the solve. Its total equals
the original energy. Rectangular and other formulations leave the mapping
empty with physical_energy_unavailable_reason. Historical records lacking a
shear_kind must be treated as unknown. The original numeric fields are
unchanged; the partition is model-specific, not a continuum stress integral.

`result.edge_section_fields[edge_id]` gives native-segment axial/shear
strain, relative curvature (1/m), local section force (N), moment (N·m),
and reference integration length (m). Local frames vary by section.
The integration length can differ from initial and current arc length.
Use these resultants with an explicit material or failure criterion; they
do not resolve 3D junction or surface stress concentrations.

Rows of displacements and reaction arrays follow result.node_ids; reaction
forces and moments act on the structure in N and N·m, respectively.
Optional `tangent_diagnostic=True` evaluates two finite-difference
symmetric matrices in compatible welded-pose coordinates. The diagnostic
reports positive, negative or unresolved sign evidence for those computed
matrices, with the free-coordinate count and relative step difference. It
accepts conservative translation/force controls, not applied spatial moments.
This does not bound the true physical Hessian or certify equilibrium stability;
`stability_checked` remains false.

It does not determine stability, buckling branches, fracture, contact,
material nonlinearity or dynamic response. Near-floor displacements have no
validated relative accuracy. The reported resolution is not an error bound
or an adaptive mesh-convergence guarantee.

Exudyn is installed separately under its own license. See the
[Exudyn project](https://github.com/jgerstmayr/EXUDYN) and
[release files](https://pypi.org/project/exudyn/1.14.6/).

## Larger nonlinear welded networks (optional)

The same finite-frame entry accepts `backend="compatible"` for straight
elastic welded networks. The compatible method is experimental, uses
CPU-capable PyTorch 2.7.1 installed separately, and uses the optional
`fibernet[solid-iterative]` extra for larger sparse systems or trust-region
equilibrium. The core package does not import either provider by default.
Provider availability is platform- and Python-version-specific; cross-platform
qualification is required before claiming availability.

For a geometrically nonlinear periodic cell, use
`fibernet.sim.geometrically_exact.solve_periodic_geometrically_exact_frame_3d`.
Supply the same stable-ID graph, cell columns and explicit edge image shifts
as the linear periodic frame, plus a symmetric engineering Voigt macro strain
(xx, yy, zz, yz, xz, xy), of norm at most 0.02. The output contains equilibrium
stress, macroscopic and micro energies, local section geometry, and work
diagnostics. It is not a stability or material nonlinearity solver.

Both finite and periodic compatible entries accept either a uniform subdivision
count or a complete original-edge-ID map (1–8 subdivisions per edge).
`globalization="trust-region"` enables an optional sparse trust step;
periodic `adaptive_load=True` allows bounded increment refinement.
A dedicated local `checkpoint_dir` permits validated continuation of
the accepted path. For finite frames, an explicit `workspace_limit_bytes`
selects bounded additional workspace; the highest admission tier also needs a
checkpoint. Refer to the API docstrings for exact limits. These limits are
preflights, not memory, convergence, or stability guarantees. Keep one writer
and do not reuse a checkpoint with changed graph, material, or solver.

Optional `section_override` is a mapping from stable edge IDs to
`fibernet.sim.sections.RectangularBeamSection`. It changes the mechanical
section and orientation, not the authoritative graph radius or electrical area.
Circular sections remain the default. A straight compatible frame can opt
into `shear_formulation="timoshenko_consistent"`; this matches the reference
linear beam tangent but its finite-rotation assumed-shear formulation still
requires mesh refinement. Neither backend models changing contact or fracture.
