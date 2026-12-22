# Geometrically exact static frames

Install the optional Exudyn backend with an upstream wheel available
(Python 3.10 or newer). The native CI acceptance target is CPython 3.12
on Linux x86-64, Windows amd64, and macOS arm64/x86-64:

```bash
pip install "fibernet[exudyn]"
```

`solve_geometrically_exact_frame_3d` computes static equilibrium of welded
straight circular beams with finite translations and rotations. Node controls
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
Stored curved interior points must first be represented by explicit graph
nodes and straight sections. The method guards accepted rotational charts and
reports equilibrium, weld constraints and a translation resolution diagnostic.
Rows of displacements and reaction arrays follow result.node_ids; reaction
forces and moments act on the structure in N and N·m, respectively.
It does not determine stability, buckling branches, fracture, contact,
material nonlinearity or dynamic response. Near-floor displacements have no
validated relative accuracy. The reported resolution is not an error bound
or an adaptive mesh-convergence guarantee.

Exudyn is installed separately under its own license. See the
[Exudyn project](https://github.com/jgerstmayr/EXUDYN) and
[release files](https://pypi.org/project/exudyn/1.14.6/).
