# Periodic voxel permeability

A periodic voxel pore supports a full 3D permeability tensor, including transverse flow. This is a separate fixed-geometry discretization from the fitted Tet4 open and x-periodic pore solvers.

```python
from fibernet.sim.voxel_pore import solve_periodic_voxel_permeability

result = solve_periodic_voxel_permeability(
    fluid_mask, (1.0, 0.8, 1.2), length_unit="mm"
)
print(result.permeability_m2)
print(result.component_winding_ranks)
```

The boolean cubic grid uses True for fluid. All three axes are periodic; solid walls are no-slip. Each connected pore uses its own pressure gauge. Sealed components cannot carry macroscopic flux, including pockets crossing the periodic seam.

The solver reports the whole-cell SI tensor and per-component contributions. The tensor maps the negative pressure gradient to superficial velocity after division by dynamic viscosity. Component counts, ranks and tensors use the same component order. Maximum diagnostics are over solved pore components and directions; sealed components give zero flow. The bounded pilot admits 4–64 cells per axis and orthogonal aspect ratios up to 20:1, not a runtime guarantee. Empty and fully wall-free pores are rejected.

The discretization represents staircase walls, so check grid and sampling sensitivity. It does not model transient inertia, deformation feedback, or a fitted CAD boundary.

## From a periodic fiber graph

```python
from fibernet.sim.voxel_pore import rasterize_periodic_fiber_pore

fluid = rasterize_periodic_fiber_pore(
    graph, cell_lengths, image_shift, length_unit="mm", resolution=32,
)
result = solve_periodic_voxel_permeability(fluid, cell_lengths, length_unit="mm")
```

The mask samples the complement of circular capsule unions, with explicit
periodic edge images and stable edge IDs. It preserves the source graph.
Use straight segments and nodes inside the primary orthogonal cell.
Compare resolutions and fractional `sample_offset` locations before
interpreting small permeability changes. The mask is a geometric sampling
approximation; it does not replace a fitted pore mesh.

## Recover face velocities

```python
import numpy as np
result = solve_periodic_voxel_permeability(
    fluid, cell_lengths, length_unit="mm", return_face_mobility=True,
)
driver = np.array([1000., 0., 0.]) / 0.001  # -grad(p)/viscosity, in 1/(m·s)
face_velocity_m_s = np.einsum("ijxyz,j->ixyz", result.face_mobility_m2, driver)
```

The optional mobility tensor is ordered by velocity component, driving axis
and the periodic lower-face indices. Inactive faces are zero; the whole-cell
mean gives the permeability tensor. If plotting a cell-centered velocity,
average the two adjacent faces in each component first. The returned field
comes from the same accepted Stokes solves; no additional fluid solve or
pointwise fitted-wall traction is implied.
