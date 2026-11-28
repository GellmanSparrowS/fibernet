# FiberNet 4.45.0

Compute the initial change in two-terminal resistance as a Tet4 mesh starts
to deform. Give the reference mesh, displacement direction in metres,
conductivity by material and fixed electrode voltages. One reference DC
solve returns the along-current and transverse contributions to the
log-resistance derivative. Match displacement rows by stable node ID.

```python
from fibernet.sim.tet4_resistance_attribution import tet4_geometric_resistance_sensitivity

sensitivity = tet4_geometric_resistance_sensitivity(
    reference_bundle, mechanics.displacement_m, node_ids=mechanics.node_ids,
    conductivity_S_per_m_by_material=electrical_conductivity,
    electrode_voltage_V_by_id=electrodes, solver="cg",
)
```

The derivative is per unit dimensionless path parameter, not per metre of
grip displacement. Conductivity and electrode membership stay fixed.

[Method and example](TET4_DC_JOULE.md#check-a-geometric-resistance-sensitivity)
