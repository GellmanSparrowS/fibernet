# FiberNet 4.68.0

Use `wall.solve_static_and_deform(...)` to verify the solid reference mesh
before passing static deformation to a conforming pore. Change materials on
the same mesh, or use `wall.deform(...)` for existing displacement data.

The [open-pressure example](TET4_OPEN_STOKES.md#compare-two-solid-materials-at-equal-grip-force)
runs the checked transfer. It models solid deformation followed by flow
through the deformed pore.
