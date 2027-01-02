# FiberNet 4.92.21

## Periodic supercells

`tile_periodic_3d` expands a 3D periodic graph with explicit lattice and integer edge image shifts. Independent physical fibers and stable copy identifiers are retained without geometric welding.

The replicated lattice and copy maps allow existing material data and periodic solvers to be used on the expanded graph. See [the supercell workflow](PERIODIC_SUPERCELLS.md).

The implementation checks stable identifiers, coordinate representation, and the source and copied lifted fiber vectors. It supports straight edges and up to 250,000 total graph records. Geometry replication does not imply solver convergence for arbitrary supercells.
