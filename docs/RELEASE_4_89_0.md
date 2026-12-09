# FiberNet 4.89.0

The existing `static_tet4_strain_energy_by_material` function now accepts
static Tet4 results of up to 200,000 cells. Request cell fields on the mechanical
solve. The energy remains grouped by stable material ID, and the summary
checks closure against the solver total without running another solve.

On a two-material scaffold with 28,512 tetrahedra, the summary took about
0.22 s instead of 1.40 s with the previous exact arithmetic at the same
size. The material totals matched bit for bit. The direct and iterative
solver limits, inputs, and valid result fields are unchanged.

From a source checkout, the [static guide](TET4_STATIC.md) and
[open Stokes guide](TET4_OPEN_STOKES.md#compare-material-placement-under-two-loading-controls)
link to the new comparisons under equal stroke and equal axial reaction.
