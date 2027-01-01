# FiberNet 4.92.20

## Periodic fiber-frame history

- Added opt-in geometrically exact, quasi-static Maxwell history on the existing `homogenize_periodic_frame_history` API; linear history remains the default.
- Supports mixed passive spectra, explicit spatial subdivisions, signed work and stress, and local checkpoint recovery.
- Reports a per-increment tangent stability status. Bounded direct and conditional stored-tangent checks reject resolved negative curvature; larger unchecked tangents remain explicitly unresolved.
- Refine time and spatial discretization for the observable of interest. This is equilibrium/algorithmic tangent analysis, not a dynamic, global, or continuum stability guarantee.

```python
history = homogenize_periodic_frame_history(
    graph, cell, image_shift, length_unit="m",
    times_s=times, macro_strain_history=strains,
    viscoelastic_material=materials,
    kinematics="geometrically_exact", beam_model="timoshenko",
    subdivisions=4,
)
```
