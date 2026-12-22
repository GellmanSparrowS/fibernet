# Periodic resistor networks

`fibernet.sim.linear_transport.solve_periodic_linear_transport(graph, cell,
image_shift, conductance_S, length_unit=...)` accepts a 3D StructureGraph,
column lattice vectors, integer end-node image shifts keyed by stable edge ID,
and **caller-specified** conductance in siemens for every edge (zero included).
It returns immutable lattice conductance `C` (S), spatial conductivity
`Sigma` (S/m), winding rank, and edge-current response in stored orientation.

For a macroscopic electric field E (V/m) and SI cell A, the lattice voltage
drop is d=A.T @ E. The edge current response is I @ d. Joule power per cell
is d.T @ C @ d, and Sigma=A @ C @ A.T / det(A). These are different
quantities: deformation changes the spatial tensor even with fixed edge
conductances. For a mechanical response, calculate new conductances separately
from current fiber arc lengths, explicit section and resistivity assumptions,
then pass the deformed cell and unchanged topological image shifts.
The solver does not infer material conductivity, contact or piezoresistivity.

Positive-conductance components are independently gauged. Components with zero
winding contribute exact zero. Parallel edges and stable IDs are retained.
The dense reference admits up to 128 nodes and 512 edges. Ill-resolved lattice
or physical response directions reject instead of being silently regularized.
See the function docstring for numerical limits and
[analytical tests](../tests/test_periodic_linear_transport.py).
