# Explicit periodic supercells

Use `tile_periodic_3d` when the source graph has explicit periodic edge image shifts, rather than welding a geometric tiling.

```python
from fibernet.core.tiling import tile_periodic_3d

supercell = tile_periodic_3d(graph, cell, image_shift, repeats=(4, 4, 4))
expanded_graph = supercell.graph
expanded_cell = supercell.cell
expanded_shifts = supercell.image_shift
```

The input cell is a right-handed lattice (columns are lattice vectors) or three orthogonal lengths, in the graph's units. Each shift is an integer triple keyed by the original stable edge ID; omitted shifts are zero. A lifted source edge connects copy `c` to the wrapped copy of `c + shift`. The output lift is the corresponding quotient from integer `divmod`. Separate physical edges, including independent parallel edges, are retained.

Copy zero preserves original IDs. `node_id_by_copy` and `edge_id_by_copy` map `(copy_triple, source_id)` to output IDs, so per-edge material/load maps can be transferred explicitly. Metadata and boundary flags are copied as source records, not reinterpreted; use the returned lattice and lifts for new periodic boundary conditions.

This function supports straight-edge 3D graphs, positive repeats, and at most 250,000 total output node/edge records. It rejects unresolved floating-point translations or lifted chords rather than silently altering geometry. It does not certify mechanical convergence or make curved-edge topology periodic. Solver-specific material and boundary data must still be supplied explicitly.
