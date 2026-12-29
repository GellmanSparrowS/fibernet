# Fixed-charge electrostatic loads

Use `fibernet.sim.electrostatics.evaluate_electrostatic_loads` to compute a single static load snapshot on a 3D `StructureGraph`. The graph is not changed.

```python
from fibernet.sim.electrostatics import GroundedPlanarCollector, evaluate_electrostatic_loads
from fibernet.sim.nodal_controls import prepare_nodal_controls

loads = evaluate_electrostatic_loads(
    graph, edge_charge_C, fiber_id_by_edge, length_unit="m",
    collector=GroundedPlanarCollector(),
)
controls = prepare_nodal_controls(
    graph, fixed_node_ids=support_ids,
    forces_by_id=dict(zip(loads.node_ids, loads.forces_N)),
)
```

Run the installed three-fiber beam example with `python -m fibernet.examples.fixed_charge_beam`. It compares a prescribed-charge plate, bare ground and ground beneath a dielectric using one connected graph and explicit supports.

* Both input maps use the same stable edge IDs. Charge is total coulombs per straight edge. To represent curved fibers, subdivide at actual graph nodes. Direct same-parent terms are omitted, but collector-induced terms are included.
* `PrescribedChargeSheet` is a uniformly charged finite XY rectangle centered at the origin. `GroundedPlanarCollector` represents an infinite grounded conductor, optionally below a planar dielectric. Its top is at `z = 0`; zero dielectric thickness means bare ground. These are different boundary conditions, not two names for the same plate.
* The result gives node IDs, forces in newtons and interaction energy in joules. Forces can be handed to the existing beam solver; use SI geometry for that solver when passing SI loads. The solution is a snapshot, not a charge-relaxation, contact, adhesion or deposition model.

The default direct evaluator accepts up to 128 edges with nonzero charge. Zero-charge edges can be omitted from both maps or included explicitly without consuming this limit. Overlapping distinct charged fibers and unresolved near pairs are rejected. If adjacent integration segments have an extreme length ratio, subdivide the longer one. The energy omits isolated self energy and is not a capacitance model.

For large, separated straight fibers, explicitly select the approximate backend:

```python
loads = evaluate_electrostatic_loads(
    graph, edge_charge_C, fiber_id_by_edge, length_unit="m",
    approximation_opening_angle=0.45,
)
```

The symmetric quadrupole tree supports free space (up to 100,000 charged edges) or a finite prescribed charge sheet (up to 100,000), and a bare grounded conductor (up to 8,192). Exact/adaptive near interactions and work limits remain enforced; the angle is not a prescribed force error tolerance. The result's optional `approximation` diagnostics report the work counts and a conservative far-field energy-error bound, not a force-error bound. Dielectric layers retain the original direct path. Smooth finite-sheet line quadrature is batched with an adaptive fallback work limit. These are fixed-charge snapshots, not capacitance, contact or deposition solvers.

For repeated geometry updates on fixed charged-edge topology, prepare the approximation once:

```python
from fibernet.sim.electrostatics import prepare_electrostatic_loads
plan = prepare_electrostatic_loads(graph, edge_charge_C, fiber_id_by_edge, length_unit="m",
                                    collector=GroundedPlanarCollector())
loads = plan.evaluate(graph)
```

The prepared plan freezes far/near decisions for energy-consistent iterations, validates stable edge identity, and rejects geometry outside its separation/work window. Explicitly reprepare when needed. Free space, prescribed charge sheet or bare ground, at most 8,192 charged edges.
