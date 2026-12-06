# Interlayer fiber contact

`InterlayerFiberContact` evaluates contact between two disjoint sets of straight
edges in a 3D `StructureGraph`. Edges within a group can share nodes; groups
cannot. The operator snapshots reference lengths, edge radii, and stable IDs.
It does not move nodes or alter the input graph.

```python
from fibernet.sim.interlayer_fiber_contact import InterlayerFiberContact

contact = InterlayerFiberContact(
    graph, group_a_edge_ids=lower_edges, group_b_edge_ids=upper_edges,
    repulsion_stiffness_J_per_m4=2e6,
    work_per_pair_length_J_per_m2=0.05,
    interaction_range_m=0.001,
)
result = contact.evaluate()  # Or supply a complete node-ID → position mapping.
```

Use SI metres for positions and radii. The returned forces align with
`result.node_ids`; the total energy and its repulsive and cohesive parts are in
joules. Set the work coefficient to zero for pure repulsion. The work
coefficient multiplies the product of two reference lengths, not a measured
physical contact area.

Refine `quadrature_order=8` to `12` or subdivide long edges to check sensitive
forces. This is a discrete soft potential, not continuous collision detection:
it can miss grazing interactions, permits overlap, and cannot untangle a
symmetric centerline crossing. A `zero_sampled_energy_candidates` count does
not certify absence of contact. No bending, friction, damping, or
within-layer contact is modeled.

Run a two-grid example with matched initial conditions and either zero or
positive adhesion. Both cases advance 16 ms and print net force bounds, ending
layer displacements, and energy checks:

```sh
python -m fibernet.examples.interlayer_fiber_adhesion_demo
python -m fibernet.examples.interlayer_fiber_adhesion_demo --time-step-us 62.5
```
