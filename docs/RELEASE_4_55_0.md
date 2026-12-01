# FiberNet 4.55.0

- **Regional electrical sensitivity.** Add `--dc --conductivity-response` to report which materials affect the loaded/unloaded resistance ratio, without extra solves.
- **Pore conditions.** Set `--pressure-drop-pa` and `--viscosity-pa-s`. Reverse the pressure drop to reverse flow while keeping the solid load unchanged.
- **Stokes performance.** Remove redundant residual evaluations inside the velocity preconditioner. The flow equations and acceptance checks are unchanged.

[Run the example](TET4_OPEN_STOKES.md#fused-round-fiber-scaffold)
