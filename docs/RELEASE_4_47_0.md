# FiberNet 4.47.0

- **Axial permeability:** `solve_x_periodic_darcy` accepts the full specimen
  cross-section, including solid and pore. It reports separate bulk and
  end-face estimates from one periodic Stokes solve.
  [Periodic pore flow](tet4_periodic_pore.rst)
- **Solid loading to open-pressure flow:** `prepare_conforming_pore_wall(..., solver="cg")`
  transfers solid displacement to larger pore meshes. The outer box stays
  fixed and fluid pressure does not load the solid in return.
  [Open pressure-end flow](TET4_OPEN_STOKES.md#recompute-flow-after-solid-loading)
- **Gmsh line meshes:** use `to_gmsh(network, path, segments_per_fiber=None)`
  to retain original polyline vertices and segments. The default cubic
  resampling is unchanged.
