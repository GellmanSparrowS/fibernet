# FiberNet 4.71.0

- [Tet4 load cases](TET4_STATIC.md#solve-several-load-cases-on-the-same-solid): use `return_cell_fields=True` to obtain separate strain, stress and volume arrays while sharing stiffness setup and element kinematics. The mesh, materials and held axes stay fixed across the batch.
- [Directional force–resistance](../examples/tet4_directional_resistance.py): a source example with three basis loads and independent oblique checks on a 3D solid.
- [Conventional current from VTU](../examples/current_direction_vtu.py): a source example that verifies current direction by reversing terminal polarity.

Cell fields remain off by default. The bundled MCP adapter keeps the same tool surface.
