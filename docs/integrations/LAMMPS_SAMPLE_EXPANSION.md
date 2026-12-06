# Use sampled StructureGraph edges in LAMMPS

If your 3D `StructureGraph` already stores ordered samples on an edge,
promote them to explicit nodes before compiling a straight-bond model:

```python
from fibernet.integrations.lammps_geometry import expand_edge_samples

straight_graph, report = expand_edge_samples(graph, edge_ids=[edge_id])
lineage = report["source_edge_to_new_ids"][edge_id]
```

Each selected edge is replaced by straight segments through its samples.
Original endpoints and unselected IDs remain; the report lists the new node
and edge IDs in path order. Samples are never welded by proximity. Exact
collisions with a node or another promoted sample are rejected.

Assign masses, rest lengths and spring coefficients to the resulting IDs before
calling [the harmonic compiler](LAMMPS_HARMONIC_CLI.md). Radius, material and
metadata are copied, but embedded metadata IDs and local frames are not remapped.
The new nodes have no boundary flags. Unselected curves stay curved. This
represents sampled geometry, not equivalent bending mechanics.

The detached output is limited to 256 nodes and 1,024 edges; the input may
contain up to 256 stored samples. It uses the native JSON graph representation,
so insertion order can differ. Use stable IDs, not array rows.
