# FiberNet 4.78.0

Use `fibernet.integrations.lammps_geometry.expand_edge_samples` to turn
selected stored curve samples in a 3D `StructureGraph` into nodes and straight
segments for harmonic-bond preparation. Existing endpoints and unselected IDs
are preserved; the report maps each selected source edge to its new IDs.

Use the new IDs to assign masses, rest lengths and spring coefficients
explicitly. The helper does not infer welds or model equivalent bending.
LAMMPS remains optional.

See [sampled curve preparation](integrations/LAMMPS_SAMPLE_EXPANSION.md)
and the [harmonic LAMMPS backend](integrations/LAMMPS_HARMONIC_CLI.md).
