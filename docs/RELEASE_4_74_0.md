# FiberNet 4.74.0

- [3D solid DC](TET4_DC_JOULE.md) reuses batched tetrahedral geometry in the default banded solver. It preserves the original solver limits, invalid-cell diagnostics and exact per-cell Joule transfer to heat.
- In a single-thread check on a deformed two-material network with 1,056 tetrahedra, median DC solve time fell from 43 ms to 7.7 ms. Current and Joule-power differences were within floating-point rounding.
- The [API workflow map](api/WORKFLOW_MAP.md) links directly to the existing resistance comparison for separating geometry and conductivity changes.
