# FiberNet 4.77.0

Use [`solve_terminal_dc_tet4_cases`](TET4_DC_JOULE.md#compare-several-drive-currents-on-the-same-mesh)
to compare up to eight current settings on the same Tet4 mesh, material
conductivity and electrode groups. The cases share one DC matrix and
retain independent current and power checks. The single-current and
fixed-voltage solvers are unchanged.

On a 28,512-tetrahedron four-terminal test, eight terminal-only cases took
0.19 s instead of 0.67 s, with identical outputs in this benchmark. No
new dependency is required.
