# Restrained 3D solid vibration modes

`fibernet.sim.tet4_modal.solve_modal_tet4` finds the lowest elastic modes of a
conforming Tet4 solid using small-strain stiffness and a consistent mass
matrix. The default `solver="banded"` needs no extra backend and retains the
static banded solver's limits. Create the archive with [the native bundle writer](TET4_VTU_BUNDLE.md).

```python
from fibernet.io.tet4_meshio import read_tet4_vtu_bundle
from fibernet.sim.tet4_modal import solve_modal_tet4

solid = read_tet4_vtu_bundle("solid.zip")  # native Tet4 bundle archive; optional meshio I/O
x_min = solid.points[:, 0].min()
fixed = {
    int(node_id): ("x", "y", "z")
    for node_id, point in zip(solid.node_ids, solid.points)
    if point[0] == x_min
}
result = solve_modal_tet4(
    solid,
    fixed_dofs_by_id=fixed,
    density_kg_per_m3_by_material={material_id: 1200.0 for material_id in solid.materials},
    mode_count=6,
)
print(result.frequencies_hz)
```

For one restrained face-connected solid above the banded limit, install
`fibernet[solid-iterative]` and pass `solver="amg-cg"` to the same call. The
iterative path accepts up to 8,000 nodes and 30,000 tetrahedra, with a bounded
number of inverse solves. It can reduce peak memory but may take longer.

Assign density separately for each material ID (kg/m³). The mesh retains its
explicit length unit and elastic material table. Mode vectors have shape
`(mode, node, xyz)` in the order of `result.node_ids` and are normalized to
unit modal mass. Signs and bases within repeated eigenspaces are not unique.
Compare frequencies or eigenspaces, not signed pointwise shapes.

This entry requires Cartesian restraints that suppress rigid motion of each
solid. It does not model free-free vibration, damping, contact, prestress, or
buckling. Treat eigenpair residuals as algebraic checks, not mesh-convergence
checks. In the synthetic cantilever test the lowest bending frequency approaches
the slender-beam estimate under refinement, with about 2.8% difference at
7,560 tetrahedra.


## Read a mode shape with DC terminals

The [terminal benchmark](../benchmarks/tet4_modal_terminal_readout.py) chooses
a small displacement amplitude, aligns the mode by stable node ID, and
converts metres to the solid mesh's length unit. Check that no cell changes
orientation before solving [DC on the displaced solid](TET4_DC_JOULE.md).
Keep the electrodes and conductivity fixed to isolate the geometry change.
The chosen amplitude is a normalization, not a simulated driven response.
