# FiberNet 4.44.1

- **LAMMPS histories:** Export and reload of a 2,049-frame history took 28.5 seconds instead of 33.5 seconds. The JSON output was byte-identical.
- **Three-dimensional mechanoelectric example:** Mesh generation reduced the 132,000-tetrahedron, five-state example from 7.24 to 6.31 seconds. Geometry, connectivity and solver inputs are unchanged.

Timings are medians on one Linux system: two runs per version for JSON and four paired runs for the scaffold. These are not solver speedups.

```sh
python -m pip install -U "fibernet[solid-iterative]==4.44.1"
python -m fibernet.examples.tet4_iterative_mechanoelectric_sweep --refinement 5
```

[Fixed-pressure-drop pore flow in 4.44.0](RELEASE_4_44_0.md)
