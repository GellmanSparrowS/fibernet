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
admits 1–64 edges and at most 256 subdivisions, explicit fully clamped
supports, isotropic elastic circular sections and world-fixed dead loads.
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
Rows of displacements and reaction arrays follow result.node_ids; reaction
forces and moments act on the structure in N and N·m, respectively.
The read-only result.node_rotation_matrices follow the same node IDs.
Each proper 3×3 matrix maps a reference vector in world axes to its current
world orientation; it is not an absolute element frame, an unwrapped angle
or a rotation history.
It does not determine stability, buckling branches, fracture, contact,
material nonlinearity or dynamic response. Near-floor displacements have no
validated relative accuracy. The reported resolution is not an error bound
or an adaptive mesh-convergence guarantee.

Exudyn is installed separately under its own license. See the
[Exudyn project](https://github.com/jgerstmayr/EXUDYN) and
[release files](https://pypi.org/project/exudyn/1.14.6/).

The optional **station_director_matrices** field in each edge geometry has
shape **(station_count, 3, 3)**. Solver results expose absolute proper rotation
matrices, with the native world directors as columns. These immutable arrays
line up with the centerline stations and, together with their positions,
determine the oriented screw segments used to compute native arc length.
They are distinct from relative nodal rotations. A director is not generally
a centerline tangent under shear, and arbitrary cross-section frame choices
may differ under edge reversal. Older manually constructed edge geometry
results may leave this field unset.
