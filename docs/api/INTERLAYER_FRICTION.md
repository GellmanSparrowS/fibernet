# Interlayer friction

Use `prepare_interlayer_friction` for two disjoint groups of straight fiber
segments. The prepared operator owns the reference contact sample inventory;
trial calls take an accepted state and return a new state, forces, moments,
stored energy and incremental dissipation.

```python
from fibernet.sim.interlayer_fiber_contact import prepare_interlayer_friction
import numpy as np

contact = prepare_interlayer_friction(
    graph,
    group_a_edge_ids=lower_edges,
    group_b_edge_ids=upper_edges,
    length_unit="m",
    sample_spacing_m=0.2e-6,
    motion_limit_m=1.5e-6,
    normal_density_N_per_m3=8e11,
    tangent_density_N_per_m3=8e11,
    friction_coefficient=0.35,
)
state = contact.initial_state()
displacement = np.zeros((len(contact.node_ids), 3))
spin = np.zeros_like(displacement)

# Supply the proposed absolute nodal displacement (m) and spatial rotation
# increment (rad), in exact contact.node_ids order.
trial = contact.trial(
    state,
    node_ids=contact.node_ids,
    displacement_m=displacement,
    spin_increment_rad=spin,
)
# After the external equilibrium/load-step solver accepts the trial:
state = trial.state
```

The groups partition every edge and node into two disjoint edge-owned inventories.
The returned active sample count counts opposing sample pairs. The coefficient is dimensionless; the normal and tangential densities
multiply the reference pair-length product, not a calibrated contact area.
For heterogeneous interfaces, supply complete `contact_groups_by_edge_id`
and `interface_laws_by_group_pair` mappings; each law is a
`(normal_density, tangent_density, friction_coefficient)` triple.

This is a sampled soft contact/friction law for use by a solver. It does not
solve equilibrium or dynamics, model adhesion, detect swept collisions or
evaluate self-contact. Start without sampled overlap, keep within the declared
motion envelope, and refine reference sample spacing and load increments.

The historical FrictionCrosslink radial-slip record is not a supported
physical evaluation path: its scalar state does not preserve reversal.
The factory and force/energy evaluation reject it. Historical records may
still be inspected; use prepare_interlayer_friction with explicitly supplied
contact geometry for new simulations. The models are not automatically
interchangeable.
