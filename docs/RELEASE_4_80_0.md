# FiberNet 4.80.0

Regular lattice generation no longer loads SciPy spatial at startup. The advanced 2D and 3D Voronoi generators load it on first use. Their geometry, inputs, and defaults are unchanged, and SciPy remains a core dependency.

The installed MCP regression now checks a 91-node, 360-edge lattice against an independent circuit calculation and retrieves its result across multiple chunks. This existing tool takes prescribed 3D displacements and solves steady graph conduction; it does not solve mechanics.

See the [local MCP guide](../adapters/mcp/README.md) and [3D pore-flow examples](TET4_OPEN_STOKES.md).
