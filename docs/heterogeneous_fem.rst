Per-edge materials in linear beam FEM
=====================================

Use the existing ``StructureGraph`` to assign a different isotropic elastic
material to each member. Select ``material_mode="graph"`` explicitly; the
default ``"uniform"`` mode still uses the solver's global ``E`` and ``nu``.

Two-material series bar
-----------------------

The example uses metres, pascals and newtons. ``length_unit="m"`` is an explicit
declaration that coordinates and radii are already in metres, not a conversion.
The two unit-length members have the same radius and moduli of 1 MPa and 4 MPa.

.. code-block:: python

   import numpy as np
   import fibernet as fn

   graph = fn.StructureGraph(dimension=2)
   for x in (0.0, 1.0, 2.0):
       graph.add_node([x, 0.0])
   for i, modulus in enumerate((1e6, 4e6)):
       graph.add_edge(i, i + 1, radius=.02,
                      material=fn.Material(youngs_modulus=modulus))

   result = fn.simulate(
       graph, backend="fem", stretch_ratio=1.001,
       nonlinear=False, material_mode="graph", length_unit="m",
   )
   area = np.pi * .02**2
   extension = 2 * (1.001 - 1)
   expected_force = extension / (1 / (1e6 * area) + 1 / (4e6 * area))
   np.testing.assert_allclose(result.edge_forces, expected_force, rtol=1e-8)
   print(result.edge_forces)  # About [2.0106193, 2.0106193] N
   print(result.metadata["material_contract"])

   graph.save_json("heterogeneous_graph.json")
   result.save("heterogeneous_result.json", detailed=True)
   restored = fn.SimResult.load("heterogeneous_result.json")
   assert restored.metadata["material_contract"] == result.metadata["material_contract"]

The soft member takes four times the extension of the stiff member. The
otherwise identical default uniform solve with ``E=1e6`` carries about
1.2566371 N. The small difference from the exact bar solution is the existing
diagonal numerical regularization, not a material or interface effect.

Selection and admission
-----------------------

- ``material_mode="uniform"`` preserves existing behavior, including ignoring
  stored Material records. Constructor ``E`` and ``nu`` remain authoritative.
- ``material_mode="graph"`` requires explicit ``nonlinear=False`` and
  ``length_unit="m"``. It supports the current 2-D and 3-D linear frame
  formulations. The convenient facade rejects explicit ``E`` or ``nu`` in
  this mode rather than silently discarding an override.
- Direct ``BeamFrameFEM(E=..., nu=...).stretch_test(...)`` has the same graph
  option. Its constructor values remain available for later uniform solves
  but are unused during graph-material solves. Reusing the solver does not
  retain a previous graph's material assignment.
- Every edge must contain an ordinary ``Material`` with finite real scalar
  ``E > 0`` and ``-1 < nu < .5``. Missing materials, boolean values, custom
  material subclasses and non-None ``stiffness_tensor`` reject. Admission
  validates every original edge, including rows discarded by deduplication.
- ``G`` is derived from ``E / (2 * (1 + nu))``. A stored non-None
  ``shear_modulus`` must be finite and positive and agree at relative tolerance
  ``1e-6`` with zero absolute tolerance, allowing float32 storage roundoff.
  Inconsistent independently specified shear behavior is not silently used.
- Coordinates must be finite, each member length must be at least ``1e-12 m``
  (the existing raw solver's omission threshold), and 2-D nodes must lie in
  one XY plane. Existing straight-member and circular-radius admission applies.

Only Young's modulus, Poisson's ratio and the derived shear modulus are
consumed. Density, yield/tensile strength, thermal properties and ``extra``
remain stored data. They do not enable inertia, plasticity, damage or thermal
strain. Joints are welded according to the graph topology; changing material
across a joint does not add contact, slip, cohesive or interface behavior.

Raw arrays and identity
-----------------------

``solve_2d``, ``solve_3d`` and ``build_stiffness_2d`` accept keyword-only
``edge_materials=[...]``. The sequence must match original input edge rows,
before deduplication. This explicitly overrides constructor properties for
that call. Raw arrays remain caller-controlled consistent units with no
conversion or SI inference. For millimetre geometry and forces in newtons,
the modulus numbers must be N/mm², not Pa. Prefer converting the graph to
metres and using the graph route when material records are in Pa.

Independent parallel edges remain separate by default, including different
materials. Legacy ``deduplicate=True`` retains the first original row of each
unordered endpoint pair, its radius and its material. It is not homogenization.

Use the existing explicit ``node_ids`` and ``edge_ids`` arguments when
converting permuted raw rows with ``to_sim_result``. The result's selected
material rows follow ``edge_list`` and the same stable edge IDs. Do not index
result arrays directly with graph IDs.

Result meaning
--------------

Opt-in results contain a detached ``material_contract`` record with the model,
source, unit declaration, original selected input rows and effective ``E``,
``nu`` and ``G``. Conversion adds stable ``edge_ids`` when a graph map is
available. Both summary and detailed result JSON retain this record. It
captures solve-time properties, so later changes to graph materials or the
converter's uniform modulus do not change axial-proxy energy. This is not a
cryptographic binding to geometry: preserve the original graph, geometry,
sections and row maps when converting raw results.

``SimResult.energy`` keeps ``energy_kind="axial_stress_proxy"`` and uses
``sum(sigma_axial**2 * A * L / (2 * E_edge))``. It excludes bending and torsion.
The additive ``result.metadata["beam_energy"]`` record retains full linear
strain energy, including bending and torsion, from the physical stiffness.
Numerical regularization is excluded. See :doc:`linear_beam_energy` for units,
availability, work balance and persistence. Three-dimensional shear/resultant
recovery remains limited exactly as documented by ``beam_resultant_contract``.

Verification
------------

The heterogeneous tests cover series compliance with unequal lengths/radii,
parallel-member load partition, 2-D networks against independently integrated
beam energy, and 3-D bending/torsion with different Poisson ratios. They also
exercise original-row permutations, stable IDs, deduplication, material/solver
mutation isolation and graph/result persistence. Uniform-route regression
checks remain in :doc:`static_network_workflow`.

These are small-deformation, straight-member, welded-frame numerical checks.
They do not establish material calibration, nonlinear equilibrium, failure,
contact or mesh convergence. The existing explicit uniform viscoelastic
``history`` API is unchanged and does not accept ``material_mode``.

.. code-block:: bash

   python -m pytest tests/test_fem_heterogeneous_contract.py tests/test_fem_heterogeneous_physics.py -q

Small 3D graph workflow
-----------------------

For a generated 3D graph, run the repository script (from a checkout or
extracted source distribution; the base FiberNet install is enough)::

    python examples/heterogeneous_3d_graph_workflow.py --output mixed-3d-results

Choose a new output directory with an existing parent. The script assigns 1
and 4 GPa material records by stable edge ID on a 12-node welded cubic graph,
requests a 0.1% linear x stretch, and checks axial forces and full strain energy
against four identical two-bar series paths. The fraction ``pct=1/3`` selects
four nodes at each end of this particular graph; do not reuse it as a general
face selector.

Reload the separate artifacts with ``StructureGraph.load_json(...)`` and
``SimResult.load(...)``. The graph stores the original geometry and materials,
not a deformed geometry or a restart checkpoint. Join result rows using
``metadata["node_ids"]`` or ``metadata["edge_ids"]`` rather than treating a graph
ID as an array index.

FCC 3D material-layout comparison
---------------------------------

Run the repository example with the base FiberNet installation (NumPy and
SciPy; no optional native backend or ML framework is needed)::

    python -m pip install fibernet
    python examples/fcc_material_comparison.py --output fcc-material-results

Run the script from a checkout containing ``examples/``. The output directory
must be new. The script uses the public ``octet_fcc_v1`` generator and
``BeamFrameFEM.solve_3d(edge_materials=...)`` without modifying the source graph.
Its 123 nodes and 516 bars span 30 by 30 by 20 mm, with 0.25 mm circular-bar
radius. Coordinates and radii passed to the solver are in metres, Young's
moduli are in Pa, and forces are in N. All six degrees of freedom on the
``x=0`` face are clamped; the 18 opposite-face nodes each receive 0.001 N
along positive x. Poisson's ratio is 0.3 throughout.

Three uniform-material runs use 0.5, 1 and 2 GPa. At fixed force and Poisson's
ratio, displacement, rotation and stored energy scale as ``1/E``. Every run
checks support-force and moment balance, free-node residuals, axial force
``EA*elongation/L`` and the full beam-energy identity
``U = 0.5*u.T*K*u = 0.5*F.T*u``. The effective stiffness is total x force
divided by mean loaded-face x displacement; it is not a homogenized material
modulus. These are small-displacement linear beam responses.

Four mixed-material runs place 2 GPa on 258 bars and 0.5 GPa on the other
258. Equal FCC bar lengths and radii give equal nominal material fractions.
The first pair preferentially assigns the stiff material to bars with a
nonzero x component, with a deterministic tie rule within the XY and XZ
families. The second pair has identical material assignments outside the
middle x band. It matches high-modulus bar counts (82, 94, 82) and x-coordinate
first moments in three spatial bands. The exact x layers and y/z positions
still differ. The executable layout construction and saved per-bar moduli
make these placements reproducible.

For these specific layouts, ``initial_A`` is approximately 7.56% stiffer
than ``initial_B``, while ``interior_A`` is approximately 1.49% less stiff
than ``interior_B``. Direction and material position are not fully independent:
this reversal illustrates why their combined layout matters. Use this example
to compare explicit placements under the same boundary conditions, rather
than treating either percentage as a universal orientation benefit.

``summary.json`` contains all seven responses, force/moment residuals, layout
counts and contrasts, including the FiberNet version actually used.
``layouts.npz`` contains unchanged node/edge IDs, connectivity, SI geometry,
forces, clamp/load rows, per-case bar moduli and displacement/rotation arrays.
The last array has shape ``(case, node, 6)``: its first three components are
translations in m, followed by rotations in rad. The energy in the summary
comes from ``beam_energy``, not the legacy axial-only ``SimResult.energy``.

Same lattice, different material placement
------------------------------------------

With FiberNet installed, compare equal amounts of stiff material placed along
or across the load in a 360-member 3D lattice::

    python examples/heterogeneous_3d_direction_workflow.py

The two layouts stiffen 48 equal-length members each. At 0.1% stretch with the
entire end faces gripped, the simulated axial grip reaction is about 2.15 N
for the parallel layout and 0.66 N for the transverse layout. The script
reports the full beam strain energy and checks it against grip work. Its
``pct`` selects all nodes on each end face for this particular lattice.

Add ``--compare-resistance`` to compare the same layouts with a one-way
graph-DC solve. At equal 0.1% strain the resistance increases by about
0.0555% and 0.0571%; at equal 0.65 N grip reaction the increases are
0.0168% and 0.0561%. The electrode IDs, cross-sections and conductivity
stay fixed. The difference here comes from the changed geometry.
