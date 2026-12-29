# Array input and planar fiber contact

```python
import numpy as np
from fibernet import StructureGraph
from fibernet.sim.planar_fiber_contact import PlanarFiberContact

points = np.array([[0., 0., 0.6e-6], [5e-6, 0., 0.6e-6]])
graph = StructureGraph.from_numpy(
    points, [[0, 1]], 0.5e-6, dimension=3
)
contact = PlanarFiberContact(
    graph, length_unit="m",
    repulsion_stiffness_J_per_m3=1e6,
    work_per_length_J_per_m=3e-11,
    interaction_range_m=0.25e-6,
)
result = contact.evaluate()
print(result.forces_N, result.energy_J)
```

Array edges index position rows; optional node and edge IDs preserve
external identity. Parallel fibers and coincident nodes remain distinct.

The plane uses SI coordinates and a unit normal. Contact evaluates
conservative normal forces and energy at a supplied pose; it is not a
simulation time integrator or hard-contact constraint. Surface parameters
may be scalars or complete edge-ID mappings.
