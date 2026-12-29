# Finite solid mechanics and conforming pore-wall loads

Use the existing Tet4Bundle and explicit stable node IDs. All displacements
and forces are in SI metres and newtons, irrespective of the mesh length unit.

## Finite solid mechanics

```python
from fibernet.sim.tet4_hyperelastic import solve_hyperelastic_tet4
result = solve_hyperelastic_tet4(
    solid, forces_by_id=loads, fixed_dofs_by_id=fixed,
    prescribed_displacements_m_by_id=motion,
    locking_parameter_by_material={42: 0.6}, load_steps=8,
)
```

Compressible isochoric Gent (or Neo-Hookean with a None locking parameter),
isotropic material moduli, conservative dead loads and quasi-static ramps.
Requires a compatible constrained, face-connected tetrahedral solid.
It does not model plasticity, fracture, contact, or locking-free near-
incompressibility. Install the existing solid-iterative extra for free DOFs.
The energy and nodal force ledgers describe a numerical solution, not a
material calibration or stability certificate.

## Conforming pore-wall load and remesh

```python
from fibernet.sim.tet4_pore_interface import (
    prepare_conforming_pore_wall, remesh_conforming_pore_wall,
)

# Existing reference solid and pore share matching inner triangular faces.
wall = prepare_conforming_pore_wall(solid, pore, solver="cg")
moved = wall.deform(result.displacement_m, node_ids=result.node_ids)
load = wall.solve_fluid_load(
    moved, pressure_gradient_Pa_per_m=-50000.0, viscosity_Pa_s=0.1,
    mean_pressure_Pa=0.0, solver="amg-minres",
)
loads = dict(zip(map(int, load.solid_node_ids), load.forces_N.tolist()))
```

The signed nonzero axial driver is -dp/dx. The mean pressure datum is
relative to the external solid-loading convention, not necessarily absolute
atmospheric pressure. Loads act on the solid. The total forces_N are
available together with independent driven_forces_N and
mean_pressure_forces_N arrays to avoid subtracting large pressure fields
to recover small flow loads. The numerical transfer is work-conjugate on
the shared stationary interface. It is not a transient FSI step.

For a wall displacement that invalidates the old pore cell geometry, use:

```python
remeshed = remesh_conforming_pore_wall(
    solid, pore, result.displacement_m, node_ids=result.node_ids,
)
new_pore = remeshed.pore
```

This optional standalone operation requires Gmsh 4.13.1. It preserves the
deformed inner triangulation, fixed outer box and periodic caps, and
retains exact boundary IDs. Interior and cell IDs are retired. Prepare a
new wall against the solid at the matching deformed geometry before a
new wall-load evaluation. Use pore-flow and solid-iterative for iterative
Stokes, and explicit workspace limits for larger cases. Do not silently
switch the physical pressure datum or material properties between iterations.
Local topology and volume checks are not a global non-overlap or stability
certificate. A coupled equilibrium requires caller-managed iteration and
independent convergence checks; remeshing can change the discrete load estimate.

Install optional providers when needed:

```bash
python -m pip install 'fibernet[solid-iterative,pore-flow]' 'gmsh==4.13.1'
```
