# FiberNet 4.92.12

## Simulation and graphs

- Bulk construction with stable node and physical-edge IDs, including parallel fibers.
- Prescribed planar contact/adhesion and sampled interlayer Coulomb friction.
- Reduced assembly overhead for periodic linear welded frames; optional bounded iterative periodic Stokes/Darcy. Existing default solvers remain unchanged.

Contact evaluates supplied poses and histories; it does not independently solve dynamics or enforce hard collision constraints.

## Reliability

Preserve physical fiber identity, material properties, units, and existing data across graph conversion, geometry generation, rendering, and persistence. Reject invalid or ambiguous physical inputs rather than silently fabricating fields. Scientific learning and optimization now validate aligned observations, failed candidates, integration time resolution, and model/checkpoint state.

Rendering shares physical scales across comparisons and distinguishes missing simulation fields from valid zero values.
