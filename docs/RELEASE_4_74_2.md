# FiberNet 4.74.2

- Reuse stable node and edge ID checks when preparing LAMMPS coarse-bead inputs.
- Reduce JSON metadata validation time for graph projection and deformed 3D transport preparation.

In the measured 1,001-node coarse-bead case, median LAMMPS input preparation fell from 0.91 s to 0.24 s. For a 1,241-node 3D network, preparation for a separate DC solve fell from 0.95 s to 0.76 s. These are input-preparation timings, not solver speedups. Prepared inputs, validation limits and public APIs are unchanged.

See [the LAMMPS backend](integrations/LAMMPS_HARMONIC_CLI.md) and [the Tet4 resistance guide](TET4_DC_JOULE.md).
