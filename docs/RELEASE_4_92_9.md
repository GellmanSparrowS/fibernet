# FiberNet 4.92.9

- Correct simulation input validation, graph row identities, material provenance, visualization units, saved results and reproducible design-of-experiments workflows.
- Avoid integer overflow in beam stiffness and stress recovery, and reject unobserved loads and missing periodic geometry.
- Preserve sparse storage during constraint reduction in planar and spatial beam models. For a synthetic 3,960-member frame, the measured peak process memory fell from 2,758 MiB to about 101 MiB; a separate full spatial 16,524-member network passed force and strain-energy checks. Direct factorization remains scale dependent.
- Keep historical automatic grip selection while recording its stable IDs; document the axial stress and linear kinematic scope of differentiable physics.

See [API layers](API_LAYERS.md), [beam FEM contracts](METHODS_BEAM_FEM_CONTRACT.md) and [differentiable physics scope](DIFFERENTIABLE_PHYSICS_SCOPE.md).
