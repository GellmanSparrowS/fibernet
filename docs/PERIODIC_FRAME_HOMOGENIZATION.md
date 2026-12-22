# Periodic welded-frame homogenization

Use `fibernet.sim.homogenization.homogenize_periodic_frame` for the linear small-strain effective stiffness of 3D welded circular beam networks. It retains axial, bending and torsional energy, unlike the axial-only truss cell method.

```python
import numpy as np
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.homogenization import homogenize_periodic_frame

g = StructureGraph(dimension=3, tolerance=1e-12)
root = g.add_node((0, 0, 0))
image_shift = {}
for axis in np.eye(3):
    middle = g.add_node(axis * 0.5)
    a = g.add_edge(root, middle, radius=0.01)
    b = g.add_edge(middle, root, radius=0.01, allow_parallel=True)
    image_shift[b] = tuple(axis.astype(int))
r = homogenize_periodic_frame(
    g, [1, 1, 1], image_shift, length_unit="m",
    material_override=Material(youngs_modulus=1e9, poissons_ratio=0.3),
)
print(r.voigt_order, r.stiffness)
```

The cell is a positive orthogonal length vector or a right-handed 3-by-3 matrix of lattice vectors as columns. Coordinates, radii, and cell lengths share the declared length unit. Each integer image shift translates the end node of that edge. Missing shifts are zero. Periodic translations and microrotations minimize elastic energy; nonwinding components carry no periodic effective stiffness.

Use a graph edge's material, one Material override for the full network, or a mapping keyed by stable edge ID. The input graph stays unchanged. The default beam model is Euler–Bernoulli. Set `beam_model="timoshenko"` to include the circular-section transverse-shear approximation with coefficient 0.9.

Results use engineering strains (xx, yy, zz, yz, xz, xy) and Pa. `stiffness` is the relaxed tensor; `affine_stiffness` suppresses microscopic fluctuations; `stress_stiffness` comes from the macroscopic virtual work. The force, moment, and energy consistency values are numerical diagnostics. The principal-mode resolution indicator is a conditioning-based estimate, **not** a certified error interval; weak eigenmodes below this indicator are not established.

The exact kinematic rank predicts genuinely load-bearing strain directions for positive fully welded beams, separately from numerical resolution. For each connected component with physical winding span W, zero energy is equivalent to the symmetric macrostrain restricting to zero as a bilinear form on W. A component with winding dimension k contributes k(k+1)/2 independent constraints; disconnected components combine by the rank of the union, not by simply adding their ranks. This follows because zero beam strain requires one rigid infinitesimal rotation per component and cycle compatibility; a symmetric strain can match a skew rigid rotation on W exactly when its W-to-W block vanishes. The theorem does not apply to hinged trusses, damaged joints or geometric stiffness.

The bounded implementation accepts 2500 edges/nodes, initial straight circular sections, isotropic material and the declared slenderness/conditioning domain. Explicitly subdivide curved members with an appropriate geometry model before use. This method is linear beam homogenization, not finite-strain, fracture, contact, or statistical RVE convergence.


## Recover the periodic microfield

For a single connected cell with at least two independent winding directions,
the same stiffness solve returns its linearized node response:

```python
strain = np.array([0.001, -0.0003, -0.0003, 0, 0, 0])
if r.translation_fluctuation_m is not None:
    fluctuation_m = {
        node_id: value for node_id, value in
        zip(r.node_ids, r.translation_fluctuation_m @ strain)
    }
    rotations_rad = r.rotation_response_rad @ strain
```

The displacement in this mapping is the periodic fluctuation, not the affine
part. Add the macroscopic strain tensor times a node position in metres to
recover its total linearized displacement; use the explicit lifted chord
for edges that cross a periodic boundary. The smallest-ID node has zero
fluctuation. The rotations use the same ID order and are infinitesimal axial
vectors. Disconnected or rank-zero/one winding cells return no microfield,
because their relative rigid motions are undetermined. For thermoelastic
results use `thermal.mechanical`; the response columns are mechanical only.

## Uniform-temperature thermoelasticity

Supply a complete signed axial thermal expansion mapping, in 1/K, to use the
same cell with a prescribed uniform temperature increment:

```python
thermal = homogenize_periodic_frame(
    g, [1, 1, 1], image_shift, length_unit="m",
    material_override=Material(youngs_modulus=1e9, poissons_ratio=0.3),
    thermal_expansion_per_K_by_edge_id={eid: 20e-6 for eid in g.edges},
)
print(thermal.stress_free_expansion_per_K)
```

For engineering strain **e**, the relaxed elastic energy density is
`0.5 e.T C e + e.T s ΔT + Q ΔT²`. The result supplies the elastic tensor
`mechanical.stiffness`, constrained stress coefficient `s` (Pa/K), and
constrained elastic energy coefficient `Q` (J/m³/K²). A resolved, full-rank
cell also gives the stress-free expansion vector in the same Voigt order and
its residual internal mechanical energy coefficient. Heterogeneous thermal
expansion can store elastic energy even at zero macroscopic stress.

Contractible closed components contribute internal mismatch energy but no
relaxed effective stress or stiffness. Rank-deficient cells report constrained
coefficients; stress-free fields are `None` rather than an arbitrary
pseudoinverse solution. This computes prescribed-temperature mechanical
response, not conduction, heat capacity, or thermal feedback.

### Reuse the CTE response for design

For repeated CTE assignments on the same cell, set
`return_cte_design_operator=True` alongside the complete CTE map. This
retains the scalar result and returns a detached
`PeriodicThermalDesignOperator` in the same result:

```python
thermal = homogenize_periodic_frame(
    g, [1, 1, 1], image_shift, length_unit="m",
    material_override=Material(youngs_modulus=1e9, poissons_ratio=0.3),
    thermal_expansion_per_K_by_edge_id={eid: 20e-6 for eid in g.edges},
    return_cte_design_operator=True,
)
op = thermal.cte_design_operator
a = np.array([trial_cte_by_edge_id[eid] for eid in op.edge_ids])  # 1/K
constrained_stress = op.constrained_stress_operator_Pa @ a    # Pa/K
if op.stress_free_expansion_operator is not None:
    free_strain = op.stress_free_expansion_operator @ a       # 1/K
    d = a - a[0]
    d -= d.mean()
    mismatch = 0.5 * d @ op.stress_free_mismatch_gram_Pa @ d   # J/m³/K²
```

The array columns use sorted stable edge IDs. Stress and free expansion use
the existing Voigt order (xx, yy, zz, yz, xz, xy), with engineering shear
for expansion. The stress operator and
mismatch Gram have units of Pa; the expansion operator is dimensionless.
Center the CTE vector before evaluating the Gram: a common CTE does not
contribute to free mismatch. Subtract one entry before taking the mean
so a represented uniform vector centers to exact zero. The factor `0.5` here is part of the quadratic
form; multiply the resulting coefficient by `ΔT²` for energy density.

This opt-in path supports at most 256 nodes and edges and rejects nonwinding
components, whose internal thermal energy is still supported by the ordinary
scalar solve. Free expansion and mismatch operators are `None` if the six
macrostrain directions are not numerically resolved for this design path.
The operators hold geometry, elastic properties and beam model fixed.
They do not optimize a material allocation or model temperature-dependent
materials.

### Energy near a stress-free thermal state

When the scalar solver returns a unique free expansion `beta` and its
stress-free mismatch coefficient `q_free`, evaluate energy density in a
prescribed engineering strain `e` at temperature change `dT` as

    elastic_strain = e - beta * dT
    energy = 0.5 * elastic_strain @ C @ elastic_strain + q_free * dT**2

Here `C` is the effective stiffness in Pa and energy is in J/m³. This
completed-square form avoids subtracting nearly equal constrained-energy
terms when the state is nearly free. With a uniform CTE assignment, the
stress-free thermal direction has zero energy; a different material assignment
can give that same loading direction nonzero energy. Do not infer a
relative energy error by dividing by an unresolved or zero reference
energy. Use an application-specific absolute energy scale instead. If the
solver does not return a unique free expansion, do not use this form with
a guessed pseudoinverse.
