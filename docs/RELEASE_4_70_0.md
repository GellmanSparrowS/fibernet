# FiberNet 4.70.0

- [Restrained solid modes](TET4_MODAL.md): compute frequencies and mass-normalized mode shapes with explicit density per material ID. Uses the existing Tet4 small-strain stiffness and SciPy; no new backend or extra is required.
- [Interactive 3D views](../fibernet/viz/render3d.py): `render_structure_graph_3d` defaults to a PyVista studio background. Use `background="white"` for the previous plain view.
- [Public API map](api/WORKFLOW_MAP.md): distinguish graph-based edge conductance (S) from solid conductivity (S/m) in three-dimensional force–electric workflows.

The modal solver is for restrained conforming solids, not free-free modes, fracture or damping. The optional bundled [MCP adapter](../adapters/mcp/README.md) retains its existing operations.
