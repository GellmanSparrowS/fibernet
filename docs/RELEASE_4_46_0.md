# FiberNet 4.46.0

Separate the initial resistance change due to network deformation from the
contribution of each material. The method uses one reference DC solve at
fixed electrode voltages.

```python
from fibernet.sim.tet4_resistance_attribution import tet4_resistance_sensitivity

result = tet4_resistance_sensitivity(
    reference_bundle, mechanics.displacement_m, node_ids=mechanics.node_ids,
    conductivity_S_per_m_by_material=electrical_conductivity,
    log_conductivity_derivative_by_material=conductivity_rates,
    electrode_voltage_V_by_id=electrodes, solver="cg",
)
```

Supply a rate of log conductivity for every material, including zero for
unchanged materials. Use metres for the displacement direction and one
dimensionless path parameter for both inputs. No material law is fitted.

Fiber resampling still uses the same cubic interpolation, loaded on demand.

[Method and geometric controls](TET4_DC_JOULE.md#include-a-prescribed-conductivity-direction)
