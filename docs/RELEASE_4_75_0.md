# FiberNet 4.75.0

Compare materials on a common 3D pore reference with
`fibernet.sim.tet4_open_stokes.solve_matched_open_pressure_stokes_cases`.
It returns one unloaded result and 1–8 loaded results in input order. Use the
same pressure drop and viscosity for all cases. Each loaded pore is assembled
and solved separately; compatible meshes can use the checked reference solution
as their initial guess.

On a synthetic 19,700-tetrahedron pore with three material layouts, reusing that
initial guess reduced the timed flow stage from 31.6 s to 22.9 s compared with
solving the same loaded cases from scratch after one common baseline. Relative
flow differences were below 6×10⁻⁹ in this benchmark.

See the [open-pressure Stokes guide](TET4_OPEN_STOKES.md#compare-several-loaded-pore-geometries)
for inputs, optional native dependencies, and model limits.
