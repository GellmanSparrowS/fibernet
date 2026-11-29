# FiberNet 4.49.0

- Solve larger Tet4 conduction and DC-to-Joule heating cases with `solver="cg"`. This option uses prescribed temperatures and volumetric heat sources. See [DC-to-Joule heating](TET4_DC_JOULE.md).
- Export the unloaded and both loaded pore-velocity fields as tetra10 VTUs with `--open-pressure --velocity-vtu-dir DIR`. See [solid-to-pore flow](TET4_OPEN_STOKES.md#compare-two-solid-materials-at-equal-grip-force).
