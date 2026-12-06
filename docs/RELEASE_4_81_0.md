# FiberNet 4.81.0

- Regular lattice tiling spends less time processing common numeric metadata. The topology, stable IDs, and material assignments are unchanged.
- Matplotlib's 3D graph view preserves the relative coordinate scale along each axis. The before-and-after deformation view uses one displacement legend and keeps both panels the same size.
- The 3D material-placement example compares equal amounts of stiff fibers placed along or across the load. It uses the existing linear beam API and checks grip work against strain energy.

See the [per-edge material guide](heterogeneous_fem.rst) for the example.
