# Homogeneous effective stiffness in Tet4 statics

A periodic welded beam cell can supply an effective linear stiffness tensor to a larger tetrahedral continuum mesh, for example:

```python
from fibernet.core.material import Material
from fibernet.sim.homogenization import homogenize_periodic_frame
from fibernet.sim.tet4 import solve_static_tet4

cell_result = homogenize_periodic_frame(
    graph, cell, image_shift, length_unit="m",
)
effective_material = Material(stiffness_tensor=cell_result.stiffness)
result = solve_static_tet4(
    continuum_bundle, forces_by_id=loads, fixed_dofs_by_id=supports,
    material_override=effective_material, return_cell_fields=True,
)
```

The tensor uses Pa, engineering strain order (xx, yy, zz, yz, xz, xy), and physical shear stress. It must be finite, symmetric and positive definite with resolved conditioning. The banded and optional AMG-CG single-case solvers support one homogeneous material label, with the mesh, geometry units, stable IDs, and boundary conditions supplied through the existing Tet4 interface.

The returned override result includes the exact detached stiffness tensor and Voigt order. The underlying mesh bundle is unchanged; its existing serialization still stores the original isotropic material fields only. Retain the override alongside the bundle to reproduce this analysis. Thermoelastic, modal, multiple-load and result-file workflows do not accept this override. For large meshes use `solver="amg-cg"` with the solid-iterative extra; the AMG tensor path requires resolved eigenvalues within 0.001 to 1e13 Pa and independently recovers physical cell forces and energy.

The continuum calculation uses effective linear stiffness, not an explicit simulation of the individual fibers. Its accuracy also depends on the representativeness of the cell and refinement of the macroscopic mesh.
