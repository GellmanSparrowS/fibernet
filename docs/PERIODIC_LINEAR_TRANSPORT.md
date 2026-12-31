# Periodic resistor networks

`fibernet.sim.linear_transport.solve_periodic_linear_transport(graph, cell,
image_shift, conductance_S, length_unit=...)` accepts a 3D StructureGraph,
column lattice vectors, integer end-node image shifts keyed by stable edge ID,
and **caller-specified** conductance in siemens for every edge (zero included).
It returns immutable lattice conductance `C` (S), spatial conductivity
`Sigma` (S/m), winding rank, and edge-current response in stored orientation.

For a macroscopic electric field E (V/m) and SI cell A, the lattice voltage
drop is d=A.T @ E. The edge current response is I @ d. Joule power per cell
is d.T @ C @ d, and Sigma=A @ C @ A.T / det(A). These are different
quantities: deformation changes the spatial tensor even with fixed edge
conductances. For a mechanical response, calculate new conductances separately
from current fiber arc lengths, explicit section and resistivity assumptions,
then pass the deformed cell and unchanged topological image shifts.
The solver does not infer material conductivity, contact or piezoresistivity.

Positive-conductance components are independently gauged. Components with zero
winding contribute exact zero. Parallel edges and stable IDs are retained.
Components through 128 nodes and 512 edges use the dense reference; larger
components use preconditioned sparse CG. Graph bounds: 288,000 nodes and 1,050,000 edges. Larger graphs use a breadth-first integer gauge to limit unnecessary
cycle-lift cancellation; physical edge currents and tensors are gauge invariant. Conductance contrast above 1e12 (dense) or 1e4 (sparse) rejects, as do
non-convergence and unresolved current, energy or lattice/physical response
directions. Sparse current-balance and tree-routed energy checks are numerical
diagnostics, not rigorous floating-point error certificates.
The admission bounds are not a guarantee of convergence or memory use for every topology.
Where the integer image shifts and full axis stencil identify a complete periodic
parent grid, an internal exact spanning-tree construction avoids graph traversal.
Other graphs retain the ordinary component discovery and the same physical checks.
A synthetic irregular 125,000-node / 425,000-edge 3D cell completed in 9.7 s
with about 1.1 GB peak process memory on a single CPU thread, including Graph
storage. A 64³ periodic lattice with 1,048,576 fibers, spatially varying
conductances along invariant directions and an independently known full
conductivity tensor, completed in about 21 s and 2.5 GiB including graph storage.
An irregular 287,496-node / 1,046,009-edge synthetic graph with heterogeneous
conductance completed in about 23 s with independently checked current balance
and Joule energy. Run `python examples/large_periodic_linear_transport.py --side 64` for that
analytic scale benchmark, or omit the argument for a smaller case.
See the function docstring and [analytical tests](../tests/test_periodic_linear_transport.py).

## Repeated states

Prepare the topology once when the same branches are used across multiple
mechanical, thermal or design states:

```python
from fibernet.sim.linear_transport import prepare_periodic_linear_transport

plan = prepare_periodic_linear_transport(graph, image_shift, length_unit="m")
periodic = plan.solve(deformed_cell, conductance_S_by_edge_id)
```

For numeric arrays, pass the exact ordered integral IDs with
`plan.solve(cell, conductance_array, edge_ids=edge_ids_array)`.
Opening or reclosing a zero-conductance branch rebuilds the active topology.
The plan owns its detached topology and does not infer material properties.
The same physical consistency checks apply.

For a packed topology, use `prepare_periodic_linear_transport_arrays` from the
same module. Supply integer `node_ids`, `edge_ids`, two distinct stable IDs per row of `endpoints` and one
explicit integer `image_shifts` triple per edge. Optional positions only identify
a reference grid for exact topology traversal. This avoids constructing a
`StructureGraph` when the topology is already in arrays. The packed entrance
admits up to 288,000 nodes and 2,500,000 edges for generic topology. The
matrix-free owner admits up to 1,000,000 nodes and 8,000,000 edges.
Small winding components (up to 8 stations and 64 active branches) use bounded
dense batches; at most 64 other winding components are solved separately.
An exact integer-gauge filter removes zero-winding components,
including those crossing periodic boundaries, using sparse spanning trees for
larger components.
Tree components, isolated stations and all-zero-shift components carry no current.
The ordered candidate row inventory is retained
(all-zero support is exactly zero). The ordinary graph entrance retains its
bounds.
Admission is not a guarantee of convergence or memory use, including when
other large computations run concurrently.

## Transfer the electrical tensor to a solid

For a homogenized continuum model, explicitly assign a resolved positive-definite
`conductivity_S_per_m` from the periodic result to the relevant solid material ID:

```python
from fibernet.sim.tet4_dc import solve_dc_tet4

solid_dc = solve_dc_tet4(
    solid_bundle, conductivity_S_per_m_by_material={material_id: periodic.conductivity_S_per_m},
    electrode_voltage_V_by_id=electrodes,
)
```

Use a [periodic welded-frame response](PERIODIC_FRAME_HOMOGENIZATION.md) to
obtain microscopic displacements for a prescribed small macrostrain. Recompute
fiber lengths and supply an explicit section/resistivity law before repeating
the periodic electrical solve. The caller controls the homogenized material,
cell deformation and solid mesh: the transfer is one-way and assumes the
periodic tensor is representative. Degenerate electrical tensors require
different physical treatment; they are not regularized into an SPD material.


For prescribed uniform temperature, the periodic frame thermoelastic response
also exposes constrained and stress-free microscopic translations per K.
Update cell and fiber geometry consistently, then supply the intended section
and resistivity-temperature laws. These quantities are independent inputs,
not an inferred conductivity law or a coupled heat solver.
