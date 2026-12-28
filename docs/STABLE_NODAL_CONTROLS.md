# Prepare nodal controls by stable ID

`from fibernet.sim.nodal_controls import prepare_nodal_controls` is an additive adapter for the
existing ordinary Taichi dynamics and raw BeamFrameFEM row-control APIs. Existing
solver signatures and legacy `fixed_nodes` row semantics do not change.

```python
# graph is the authoritative StructureGraph. IDs need not be contiguous/sorted.
from fibernet.sim.nodal_controls import prepare_nodal_controls
prepared = prepare_nodal_controls(
    graph, fixed_node_ids=[101, 8],
    forces_by_id={44: [0.001, 0, 0], 20: [0, -0.001, 0]},
    dimension=3,
)
result = engine.dynamics(graph, **prepared.taichi_kwargs(graph))
result.metadata['nodal_controls'] = prepared.to_dict()
```

Only explicitly supplied force IDs receive nonzero force. Values are complete
translational vectors, not pressure, acceleration or per-edge forces. No unit
conversion occurs. The caller must choose a physically meaningful model, units,
parameters, timestep, duration and other engine controls.

For a straight 2D frame with small displacement, use the existing FEM adapter:

```python
from fibernet.sim.fem import BeamFrameFEM
prepared = prepare_nodal_controls(
    graph, fixed_node_ids=[101, 8],
    forces_by_id={44: [0.001, 0], 20: [0, -0.001]}, dimension=2,
)
fem = BeamFrameFEM(E=1e7, nu=0.3)
inputs = fem.graph_to_fem_input(graph, dim=2)
raw = fem.solve_2d(inputs['edge_index'], inputs['node_pos'], inputs['radii'],
                   **prepared.fem_kwargs(graph), damping=0, deduplicate=False)
result = fem.to_sim_result(raw, graph, node_ids=prepared.node_ids,
                          edge_ids=prepared.edge_ids)
result.metadata['nodal_controls'] = prepared.to_dict()
result.save('result.json', detailed=True)
graph.save_json('graph.json')
```

This frame example uses global E/nu, not heterogeneous edge material laws. Taking
lengths/radii in metres, E in Pa and forces in N is a caller declaration, not
something inferred by the helper. FEM fixed nodes clamp rotational DOFs too;
Taichi fixes translation and has no matching frame rotations. The adapter does
not claim model equivalence. Curved edge geometry/material records remain on the
graph without mutation, but this raw frame example does not model curved beams.

For a straight 3D beam frame, use `moments_by_id` with the same controls:

```python
prepared = prepare_nodal_controls(
    graph, fixed_node_ids=[101],
    moments_by_id={44: [0.0, 0.0, 0.001]},
)
fem = BeamFrameFEM(E=1e7, nu=0.3)
inputs = fem.graph_to_fem_input(graph, dim=3)
raw = fem.solve_3d(inputs['edge_index'], inputs['node_pos'], inputs['radii'],
                   **prepared.fem_kwargs(graph), damping=0)
```

The three components are global right-hand moments `(Mx, My, Mz)` in force
times length (N·m in SI). Missing IDs contribute zero. Use them only with
`solve_3d`; the 2D and Taichi paths do not accept moments through this adapter.
Provenance is `fibernet.nodal_controls/2` with row-aligned `moments` when the
mapping is supplied, including an empty mapping. Omitting it preserves `/1`.

For arrays from `graph.to_numpy()`, call
`prepared.fem_kwargs(graph, node_ids=sorted(graph.nodes))` and supply the
same ordered node/edge IDs to `to_sim_result`. The prepared forces bind
the reference geometry row order; mixing known incompatible rows raises
before assembly. Pure array calls remain caller-managed. Do not change
coordinates or units after preparing the controls.

Without a reference graph, `to_sim_result(raw)` retains displacement but
does not fabricate absolute positions. A matching graph and row identity
can resolve them with `result.compute_detailed(graph)`; old unbound raw
results require reconversion from the reference geometry.

Use result.metadata['node_ids'] and ['edge_ids'] to align results, not the current
iteration order of a reloaded graph. Serialization can sort IDs. Reprepare on a
reloaded or changed graph. `prepared.to_dict()` is a provenance sidecar, not a
restart checkpoint or an executable deserialization interface.

## Invalid inputs and lifecycle

- Nonnegative Python/NumPy integer IDs may be mixed. Strings, floats, booleans,
  negative IDs, duplicate support IDs and unknown IDs are rejected.
- Supplying both fixed_node_ids and fixed_nodes, or both forces_by_id and
  external_force, is rejected even if an input is empty or the values agree.
- dimension must be integer 2 or 3; ordinary Taichi kwargs require 3.
- Invalid vector lengths, masks, boolean components and nonfinite forces fail.
- Any graph serialization or insertion-order change invalidates the prepared
  controls. Call prepare_nodal_controls again. The graph must have a finite,
  JSON-serializable record. Arbitrary nonserializable metadata is unsupported.
- Kwargs are detached copies. Obtain them immediately before the solve and do not
  mutate the graph concurrently. Prepared FEM forces retain a lightweight geometry binding; converting them
  to plain arrays deliberately returns to the legacy caller-managed contract.
- Preparation reuses existing accelerated validators and ordering. It imports
  that module (which attempts optional Taichi import) but constructs no engine or
  native runtime. This is not a dependency-free provider discovery API.

For prescribed displacement in ordinary Taichi dynamics, use the separate
[stable-ID schedule adapter](TAICHI_API_DISPATCH.md#physical-inputs-and-identities).

The adapter does not add partial-DOF restraints, histories, LAMMPS controls,
unit conversion, cancellation, or restart.
