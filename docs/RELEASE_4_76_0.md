# FiberNet 4.76.0

Use [`solve_terminal_dc_tet4`](TET4_DC_JOULE.md#calculate-four-terminal-voltage-directly-from-the-drive-current)
to read terminal voltages for prescribed net currents on a connected 3D
Tet4 solid. A sensing pad stays equipotential with zero net current. The
existing fixed-voltage solver still provides spatial electrical fields.

The current-driven solve accepts 2–8 disjoint electrode groups by stable
node ID. It returns voltages relative to the last pad, total Joule power,
and the maximum current residual. No new dependency is required.
