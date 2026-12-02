# FiberNet 4.69.0

- **Local MCP.** Install `fibernet[mcp]` in a fresh Linux CPython 3.12
  environment, then run `fibernet-mcp doctor`.
  [Connect a local client](../adapters/mcp/README.md).
- **Fiber materials.** Use
  `graph.with_edge_materials(edge_ids=[edge_id], youngs_modulus=2e9)`
  to compare materials on the same network. Omit `edge_ids` to change all
  fibers. Use `material_mode="graph"` with beam FEM to read those properties.
- **3D plots.** `fibernet.viz.plot_3d(network)` opens a studio view by default.
  Use `theme="publication"` for a white background and labeled axes.
  Both the [visualization example](../tutorials/FiberNet_3D_visualization.ipynb)
  and the [force–resistance quickstart](../tutorials/FiberNet_3D_quickstart.ipynb)
  include rendered figures.
