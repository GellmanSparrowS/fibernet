# Periodic axial-truss homogenization

`fibernet.sim.homogenization.homogenize_periodic_truss` computes the
relaxed effective stiffness of a straight-edge, orthogonal periodic cell.
Supply each edge's axial rigidity EA in N, its periodic image shift, and the
graph coordinate/box length unit. The solver preserves stable edge IDs.

```python
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import homogenize_periodic_truss

g = StructureGraph(dimension=2, tolerance=1e-8)
a, b, c = [g.add_node((x, 0)) for x in (0, 0.25, 0.5)]
e0, e1, e2 = [g.add_edge(i, j, radius=0.01)
              for i, j in ((a, b), (b, c), (c, a))]
r = homogenize_periodic_truss(
    g, [1, 1], {e0: 3., e1: 3., e2: 6.},
    {e2: [1, 0]}, length_unit="m",
)
print(r.stiffness[0, 0], r.stiffness_unit)  # 4.0 N/m
print(r.affine_stiffness[0, 0])           # 4.5
```

A shift is the integer box translation of an edge's second endpoint relative
to its first. Periodic node pairs are not inferred. The axes are engineering
Voigt order: (xx, yy, xy) in 2D and (xx, yy, zz, yz, xz, xy) in 3D.
The returned modulus has units N/m (2D) or Pa (3D).

The minimum of weighted axial strain energy over periodic microscopic
translations gives the effective stiffness; the reported affine stiffness
fixes those translations. The numerical equilibrium and stress/energy
checks measure projection consistency. Synthetic series chains, diagonal
chains and a coupled 3D cell provide independent analytic or numerical
verification.

This dense reference is bounded to 64 edges and 192 coordinates per connected
component, subject to additional size and conditioning checks. It calculates
a small-strain axial tangent: beam bending, nonlinear response, contact,
and statistical RVE size convergence are separate models. A zero modulus
can describe a first-order mechanism; the method does not resolve its
finite-amplitude motion.
