# FiberNet 4.74.3

- Batch stress and strain recovery across load cases in the existing Tet4 solid solver.
- Reduce temporary connectivity allocation in Tet4 solid DC solves.

On a synthetic 28,512-element fused fiber solid, the complete six-case run with cell fields took 5.27 s instead of 11.74 s with matched solver initialization. The checked results matched bit for bit.

On a 132,000-element fused solid, peak traced allocation for the DC connectivity step fell from 66.7 MB to 9.9 MB. This is the connectivity step, not total solve memory. The original band ordering, solver results, API and dependencies are unchanged.

See the [Tet4 static load-case API](api/WORKFLOW_MAP.md) and the [solid DC guide](TET4_DC_JOULE.md).
