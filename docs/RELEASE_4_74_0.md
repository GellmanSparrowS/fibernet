# FiberNet 4.74.0

- [3D solid DC](TET4_DC_JOULE.md) reuses batched tetrahedral geometry in the default banded solver. Solver limits, inputs and invalid-cell diagnostics are unchanged.
- In a single-thread check on a deformed two-material network with 1,056 tetrahedra, median DC solve time fell from 46 ms to 7.9 ms. Current and Joule-power differences were within floating-point rounding.
- The [API workflow map](api/WORKFLOW_MAP.md) links directly to the existing resistance comparison for separating geometry and conductivity changes.
