## [4.92.29]

### Improved
- Reduce temporary memory in large periodic electrical transport inputs using compact conductance and endpoint arrays. Existing solver limits, physical checks and input validation are unchanged.

## [4.92.28]

### Improved
- Reduce periodic Stokes AMG assembly memory by reducing the scalar velocity block before triplicating it. Direct solves, wall-load recovery, workspace admission and physical acceptance checks are unchanged.

## [4.92.27]

### Improved
- Extend bounded sparse periodic resistor-network transport to conductance contrast up to 1e5, with a graph-only optional AMG fallback when CG or directional current checks fail.
- Verify current balance over the resolved winding response subspace at high contrast, retaining existing energy and direction checks and fail-closed behavior.

## [4.92.26]

### Added
- Public passive charge interval in the existing electrostatics module, with bounded sparse diagonal capacitance and the existing dense mutual-capacitance route.
- High-precision treatment of bounded, high-dynamic-range small components using checked decimal uniformization.

### Fixed
- Reject masked, temporal, boolean, unsupported array providers and lossy float64 inputs before numerical coercion.

## [4.92.25]

### Improved
- Use compact integer graph discovery for large periodic transport networks, retaining exact winding and physical edge identity.
- Preserve original transport solvers, current and dissipation checks, directional admission, and all existing API and size limits.

## [4.92.24]

### Improved
- Assemble the stress-free compatible periodic frame reference tangent analytically without assuming exact numerical frame orthogonality.
- Retain the original automatic differentiation path for any nonzero deformation or macro gradient, with unchanged convergence and work checks.
- Reuse the original rotation-chart Jacobian at each welded station for finite and periodic physical force and moment diagnostics.

## [4.92.23]

### Fixed
- Prevent date/time and duration values from being silently interpreted as graph coordinates, stable IDs, periodic lattice or strain inputs, conductances or image shifts.
- Share the temporal-value admission rule across the existing native graph and periodic simulation interfaces.

## [4.92.22]

### Added
- Optional common or stable edge-ID-specific reduced-time vectors for linear and compatible geometrically exact Maxwell histories; physical-time default is unchanged. Independent linear cases can share the elastic reference.

### Fixed
- Reject NumPy datetime and timedelta values instead of silently converting units to real seconds.
- Reject temporal arrays as periodic lattice or node coordinates, and temporal scalar grid counts.

## [4.92.21]

### Added
- Explicit 3D periodic supercell replication with stable node/edge copy maps and lifted image shifts.
- Validate source identifiers, cell geometry, and physical lifted edge vectors before copying.

## [4.92.20]

### Added
- Opt-in geometrically exact periodic Maxwell frame histories, with mixed passive spectra and explicit subdivisions.
- Local checkpoint recovery, work/energy balance and per-increment tangent stability reporting.
- Retain the linear default; unresolved stability remains explicit.

## [4.92.19]

### Fixed
- Preserve Maxwell elastic branch states and evaluate stored-energy increments without cancellation in periodic material histories.
- Retain physical balance checks and add long-hold, scale-invariance and tiny-step regression coverage.

## [4.92.18]

### Fixed
- Resolve narrow orientation transitions in variable-capacity contact friction path integration; preserve the physical law and public API.

## [4.92.17]

### Improved
- Retain verified native solver states when a trial is outside the supported physical domain.
- Reduce temporary roundoff-check memory for large edge reductions.
- Add a reproducible adaptive refinement example and bulk vacancy regression coverage.

## [4.92.16]

### Fixed
- Preserve dimensionless fiber tortuosity across unit scales; distinguish closed and degenerate paths.
- Respect all positive periodic cell dimensions, including submicrometre and nanoscale cells, in wrapping and minimum-image distances.
- Refresh the deterministic core source registry and add geometry regression checks.

## [4.92.15]

### Fixed
- Preserve physical geometry, section moments, graph identity, explicit FEM fixtures and force/moment equilibrium; reject unsupported or unverified solver routes.
- Distinguish physical rods from message-passing edges, enforce feasible design constraints and requested physical radius, and clarify nonstandard historical lattice names.
- Preserve supervised label correspondence and binary64 reference geometry in differentiable graph imports.
- Reject ambiguous automatic spring grips in batch simulation and generated training labels; retain explicit dynamics fixtures.
- Retain manufacturing route and pore geometry; improve native-provider compatibility and document energy definitions.

## [4.92.14]

### Added
- Experimental compatible finite and periodic welded circular-frame mechanics, and segment-arclength transport reduction.
- Prescribed periodic Maxwell strain histories, independent material cases sharing an elastic reference, and bounded iterative harmonic response.
- Optional bounded-work fixed-charge electrostatics and reusable geometry-evaluation plans.

### Improved
- Compact API navigation and faster exact historical-source qualification, retaining source and checkout integrity checks.

## [4.92.13]

### Added
- Quasi-static compressible Gent and Neo-Hookean solid Tet4 mechanics.
- Exact conforming pore remeshing and signed stationary wall-force evaluation, with separate driven and uniform-pressure components.
- Explicit complete displacement-slot layouts for design environments and a versioned normalized axial-orientation grid representation.

### Improved
- Efficient edge deletion, stable material and graph identity, physical-unit consistency, robust legacy I/O and scientific visualization.

## [4.92.12]

### Added
- Bulk numerical graph construction with stable node and edge IDs.
- Distributed planar contact and adhesion for prescribed straight-fiber poses.
- Prepared sampled interlayer normal contact and history-dependent Coulomb friction, with explicit material interfaces and immutable trial states.

### Improved
- Reduce the memory and assembly overhead of large periodic linear welded-beam homogenization while preserving its public interface and existing direct and time-dependent paths.
- Add optional bounded AMG-MINRES to existing periodic Stokes and Darcy interfaces; default direct behavior is unchanged.

### Fixed
- Preserve physical geometry, stable IDs, material and measurement semantics in structure generation, data exchange, simulation and plots.
- Reject invalid optimization results and preserve valid checkpoint state on failed writes.
- Validate time-grid precision and use stable physical and statistical computations.

## [4.92.11]

### Improved
- Use compact typed buffers for 3D beam stiffness assembly.
- Reduce the cost of applying many prescribed beam displacements while preserving the original subtraction order and fallback behavior.

## [4.92.10]

### Added
- Optional AMG-CG solver for finite electrical networks using the existing linear transport interface and optional solid-iterative dependency.

### Improved
- Vectorized electrical roundoff diagnostics for well-scaled sparse networks; direct solver behavior remains unchanged.

## [4.92.9]

### Fixed
- Preserve node/edge identity, absolute geometry, material provenance, and result snapshots across simulation, plotting, persistence and batch workflows.
- Reject missing, ambiguous, or invalid physical inputs; preserve reproducible experimental designs and loading histories.
- Prevent integer coordinate overflow in direct and explicit sparse beam solvers and reject missing periodic dimensions.

### Improved
- Reduce constrained sparse beam stiffness without quadratic index allocations; retain existing physical models and solver defaults.
- Record actual automatic grip IDs and clarify differentiable beam stress and linear model scope.

## [4.92.8]

### Added
- Periodic welded-frame thermoelasticity, harmonic viscoelasticity, relaxation and creep.
- Sparse periodic network transport and optional AMG-CG homogenization for large, fully winding welded 3D cells.
- Homogeneous anisotropic effective stiffness support in the iterative Tet4 static solver.

## [4.92.7]

### Added
- Accept smoothly curved reference fibers in the optional geometrically exact welded 3D frame.
- Support mixed force and prescribed-translation loading, per-edge section energy and resultants, and optional tangent-sign diagnostics.

## [4.92.6]

### Added
- Compute linear small-strain periodic welded-frame stiffness with Euler–Bernoulli or Timoshenko circular beams and exact winding-space kinematic rank.
- Pass a homogeneous symmetric positive-definite elastic stiffness tensor to the existing banded Tet4 static solver in engineering Voigt order.

## [4.92.5]

### Added
- Solve static 3D welded circular frames with finite translations and rotations through the optional Exudyn backend.
- Compute small-strain periodic axial-truss homogenization with explicit periodic image shifts and stable edge IDs.
- Add synthetic 3D electrostatic load-transfer, curved clearance, grazing contact and interrupted friction examples.

- Add synthetic friction-history restart and contact-gated charge-relaxation regression checks.

## [4.92.4]

### Added
- Apply nodal moments in 3D beam solves through row inputs or stable node IDs.
- Add a synthetic electrostatic charge leakage example with analytical charge and heat checks.

### Fixed
- Recheck weak normal reactions on the original contact set in the electrostatic examples without relaxing balance tolerances.

## [4.92.3]

### Improved
- Speed up grounded-collector electrostatics for laterally separated fiber segments. Nearby interactions keep their existing integration and accuracy checks.

## [4.92.2]

### Fixed
- Fix a false precision error when opposing heat inputs exactly cancel in a transient thermal network. The precision check still rejects real changes that cannot be represented.
- Extend the opt-in checked Gauss integration to stiffer cohesive sphere contacts; reference integration remains the default.

## [4.92.1]

### Fixed
- Improve force and energy integration in very thin contact and adhesion regions at the outer cutoff for crossing fibers. The contact law and public API are unchanged.

## [4.92.0]

- Compute nodal pressure loads for an explicitly closed tube liner with `fibernet.sim.tube_pressure.closed_tube_pressure`. A bare porous network is not a sealed surface.
- Reduce premature work-limit refusals during short bursts of shallow contact in dry fiber fracture simulations with declared strand seams.

## [4.91.3]

### Fixed
- Resolve narrow repulsive contact when adhesion is also active, preventing incorrect force directions in closely balanced cases. The contact law and public API are unchanged.

## [4.91.2]

- Reuse the thermal matrix for identical adjacent time intervals without changing numerical validation or results.
- Add a source example for electrostatic contact feedback.

## [4.91.1]

- Accept explicit zero-charge edges in fixed-charge snapshots without counting them toward the 128 charged-edge limit.
- Reduce the quadrature cost for well-separated fiber pairs. Near-field integration and collector loads are unchanged.

## [4.91.0]

- Add fixed-charge electrostatic loads for 3D fiber networks, with separate prescribed-charge and grounded collector boundaries.
- Add an installed example that passes the loads into the existing 3D beam solver. This is a static snapshot, not a charge-transfer or adhesion model.

## [4.90.8]

### Performance
- Skip certified contact-free motion in the opt-in sphere–web solver. Saved states and the contact model are unchanged.

## [4.90.7]

### Changed
- Skip geometrically separated fiber pairs before interlayer contact quadrature. The contact law, input limits, and public API are unchanged.

## [4.90.6]

### Fixed
- Resolve narrow repulsive contact between nearly touching fiber segments. The existing contact model, work limits, and public API are unchanged.

## [4.90.5]

### Fixed
- Evaluate narrow interlayer adhesion when the regular grid would exceed its panel limit. The existing work limits and public API are unchanged.

## [4.90.4]

### Fixed
- Keep closest-segment distances and contact witnesses consistent across length units.

### Changed
- Use a pale gradient for the dedicated 3D edge-force view. The generic 3D view and explicit white backgrounds are unchanged.

## [4.90.3]

### Performance
- Skip uncoated fibers proven outside repulsive contact in mixed-adhesion simulations. Active and unresolved contacts still use the original calculation.

## [4.90.2]

### Performance
- In eligible `checked_gauss` runs, reuse the faster repulsive contact calculation while coated fibers are outside adhesive reach. The public API and contact model are unchanged.

## [4.90.1]

### Compatibility
- Enable the optional `solid-iterative` extra on CPython 3.14. Earlier Python versions retain their existing PyAMG pin.

## [4.90.0]

### Simulation
- Add a bounded optional AMG-CG backend for restrained Tet4 modal analysis. The banded default is unchanged.

### Benchmarks
- Compare full-face and localized electrode readings for two synthetic traction cases on the same solid scaffold.

## [4.89.0]

### Simulation
- Summarize static Tet4 strain energy by material on meshes up to the existing iterative solver's 200,000-cell limit. Exact rounding and solver limits are unchanged.

### Benchmarks
- Add source-checkout comparisons for finite-strain resistance and for pore flow after moving the same stiff material volume.

## [4.88.0]

### Performance
- Reuse compact force results for sphere impacts without adhesion; the existing solver and public API are unchanged.

### Documentation
- Show how to recover spatial current fields from four-terminal voltages and compare flow profiles after deformation.

## [4.87.0]

### Examples
- Add an opt-in comparison of fixed and compliant web rims, dry and coated, to the sphere adhesion example.

### Documentation
- Document how to reuse one solid displacement field for both electrical and pore-flow calculations.

## [4.86.0]

### Performance
- Reduce repeated scans of disconnected components in steady graph DC while preserving node and edge ordering, conservation checks, and the public API.

### Documentation
- The 3D materials notebook now includes a rendered comparison of resistance at matched axial grip reaction.

## [4.85.0]

### Added
- Add optional `grip_node_ids` to beam-FEM stretch tests to select fixed and moving grips by stable node ID in 2D and 3D. This supports unequal grip sizes and preserves selection when graph records are reordered. The default percentile-based selection is unchanged.

## [4.84.0]

- Speed up bulk edge material replacement with an explicit template. The API, detached material records, and solver results are unchanged.
- Clarify two-terminal resistance attribution and test its recovered-current range check.
- Document Taichi cache configuration for read-only environments.
- See the [4.84.0 release notes](docs/RELEASE_4_84_0.md).

## [4.83.0]

- Protect existing quickstart outputs before solving or writing files.
- Speed up the side-by-side 2D deformation plot without changing the output.
- Clarify displacement and edge-stretch displays and 3D solid grip constraints.
- See the [4.83.0 release notes](docs/RELEASE_4_83_0.md).

## [4.82.0]

- Color curved fibers by their stored path length, not the distance between endpoints.
- Reuse the existing matched-case solver in the 3D solid-to-pore flow example.
- Add a source example comparing material placement in a spatial welded network at two frequencies.
- See the [4.82.0 release notes](docs/RELEASE_4_82_0.md).

## [4.81.0]

- Speed up common numeric metadata processing in regular lattice tiling.
- Preserve 3D geometry proportions and use one displacement legend.
- Add a runnable 3D material placement example.
- See the [4.81.0 release notes](docs/RELEASE_4_81_0.md).

## [4.80.0]

- Defer SciPy spatial imports until an advanced Voronoi generator is called.
- Validate full-network 3D DC results over MCP stdio, including multi-chunk artifact readback.
- See the [4.80.0 release notes](docs/RELEASE_4_80_0.md).

## [4.79.0]

- Add an opt-in banded solver to the existing Tet4 terminal DC APIs for repeated current patterns on the same solid.
- See the [4.79.0 release notes](docs/RELEASE_4_79_0.md).

## [4.78.0]

- Convert selected sampled StructureGraph curves to straight segments for the optional harmonic LAMMPS backend.
- Find the explicit curve preparation step in the existing LAMMPS API route.
- See the [4.78.0 release notes](docs/RELEASE_4_78_0.md).

## [4.77.0]

- Reuse one DC matrix for up to eight current settings on the same Tet4 solid and electrode groups.
- See the [4.77.0 release notes](docs/RELEASE_4_77_0.md).

## [4.76.0]

- Solve current-driven terminal voltages on a connected Tet4 solid with `solve_terminal_dc_tet4`.
- See the [4.76.0 release notes](docs/RELEASE_4_76_0.md).

## [4.75.0]

- Solve one reference for up to eight loaded pore geometries at the same pressure drop and viscosity, reusing its initial guess when the mesh checks allow it.
- See the [4.75.0 release notes](docs/RELEASE_4_75_0.md).

## [4.74.4]

- Run the included four-terminal force-electric example with `python -m fibernet.examples.tet4_four_terminal_mechanoelectric`.
- Align displaced solid mesh nodes by ID and convert displacement units before solving DC.
- See the [4.74.4 release notes](docs/RELEASE_4_74_4.md).

## [4.74.3]

- Batch stress and strain recovery across load cases in the existing Tet4 solid solver.
- Reduce temporary connectivity allocation in Tet4 solid DC solves.
- See the [4.74.3 release notes](docs/RELEASE_4_74_3.md).

## [4.74.2]

- Reuse stable node and edge ID checks when preparing LAMMPS coarse-bead inputs.
- Reduce JSON metadata validation time for graph projection and deformed 3D transport preparation.
- See the [4.74.2 release notes](docs/RELEASE_4_74_2.md).

## [4.74.1]

- Reject unsupported endpoint-only motion on curved edges in the PyVista view. To show a deformed curve, render a saved centerline snapshot.
- See the [4.74.1 release notes](docs/RELEASE_4_74_1.md).

## [4.74.0]

- Batch geometry in the default direct Tet4 DC solver without changing its limits or invalid-cell diagnostics.
- See the [4.74.0 release notes](docs/RELEASE_4_74_0.md).

## [4.73.0]

- Read stored energy, dissipation and fracture work in one sphere–fiber adhesion ledger.
- Opt in to equilibrium coordinates immediately before each beam-fracture group.
- Run source examples for progressive DC loss and an open circuit after 3D beam fracture.
- See the [4.73.0 release notes](docs/RELEASE_4_73_0.md).

## [4.72.0]

- Reuse reference stiffnesses and local bases during beam fracture without changing the event history.
- Map surface traction on larger Tet4 meshes. The mapping limit is not a solver limit.
- Apply a distributed axial force in the fused round-fiber flow and DC example.
- See the [4.72.0 release notes](docs/RELEASE_4_72_0.md).

## [4.71.0]

- Recover strain, stress and volume for ordered Tet4 load cases on the same solid.
- Reuse element kinematics across field-enabled load cases.
- Add repository examples for directional force–resistance and conventional current from VTU.
- See the [4.71.0 release notes](docs/RELEASE_4_71_0.md).

## [4.70.0]

- Compute restrained elastic frequencies and mode shapes on conforming 3D Tet4 solids.
- Give interactive PyVista fiber views a studio default with explicit white-background support.
- Audit public API handoffs, including distinct 3D graph and solid force–electric paths.
- See the [4.70.0 release notes](docs/RELEASE_4_70_0.md).

## [4.69.0]

- Install the optional local MCP adapter from the FiberNet distribution.
- Make fiber material variants on the same graph using stable edge IDs.
- Add a 3D studio plot default and rendered notebook examples.
- See the [4.69.0 release notes](docs/RELEASE_4_69_0.md).

## [4.68.0]

- Verify the solid reference mesh before static pore-wall transfer.
- Run the checked transfer in the installed open-pressure flow example.
- See the [4.68.0 release notes](docs/RELEASE_4_68_0.md).

## [4.67.0]

- Import beam-frame FEM from the simulation API; existing imports still work.
- Choose a mechanics or transport workflow by its physical model.
- See the [4.67.0 release notes](docs/RELEASE_4_67_0.md).

## [4.66.0]

- Sweep pressure and viscosity in a fixed 3D pore with one Stokes solve.
- See the [4.66.0 release notes](docs/RELEASE_4_66_0.md).

## [4.65.0]

- Record the signed net cohesive force on a sphere separately from repulsion.
- Run small-strain compression or tension at a specified grip force in the fused round-fiber flow and DC example.
- See the [4.65.0 release notes](docs/RELEASE_4_65_0.md).

## [4.64.0]

- Report the minimum surface gap to coated fibers during sphere contact.
- Extend checked quadrature to mixed fiber coatings and add a reproducible, equal-nominal-work orb-web comparison.
- See the [4.64.0 release notes](docs/RELEASE_4_64_0.md).

## [4.63.0]

- Model rupture at declared fiber strand sites and retain both halves in sphere contact.
- Run the orb-web benchmark with a guarded contact option and an 18 ms window.
- See the [4.63.0 release notes](docs/RELEASE_4_63_0.md).

## [4.62.0]

- Add optional breakable web crossings and a selective-coating comparison.
- See the [4.62.0 release notes](docs/RELEASE_4_62_0.md).

## [4.61.0]

- Allow per-edge work of adhesion during fiber–sphere contact.
- See the [4.61.0 release notes](docs/RELEASE_4_61_0.md).

## [4.60.0]

- Add opt-in checked quadrature for fiber–sphere contact. The original reference method stays the default.
- See the [4.60.0 release notes](docs/RELEASE_4_60_0.md).

## [4.59.0]

- Add optional fiber drag and axial viscosity to sphere adhesion dynamics.
- See the [4.59.0 release notes](docs/RELEASE_4_59_0.md).

## [4.58.0]

- Add interlayer fiber contact with a matched two-grid example.
- Add a material frequency response that reports storage and loss moduli.
- See the [4.58.0 release notes](docs/RELEASE_4_58_0.md).

## [4.57.0]

- Add fiber–sphere contact and reversible adhesion dynamics with a generated web benchmark.
- Separate 3D geometry effects from conductivity changes specified along the grip stroke.
- See the [4.57.0 release notes](docs/RELEASE_4_57_0.md).

## [4.56.0]

- Export pressure and per-cell pumping-power attribution for 3D pore flow.
- View saved pressure sections alongside streamlines.
- Compare pumping power at the reference flow without an extra solve.
- See the [4.56.0 release notes](docs/RELEASE_4_56_0.md).

## [4.55.0]

- Report regional conductivity sensitivity of the loaded/unloaded resistance ratio.
- Set pressure drop and viscosity for the matched round-fiber pore example.
- Streamline Stokes velocity preconditioning.
- See the [4.55.0 release notes](docs/RELEASE_4_55_0.md).

## [4.54.0]

- Assign conductivity per material region in the matched solid/pore example.
- Open already-deformed solid VTUs and color signed electrical contributions.
- See the [4.54.0 release notes](docs/RELEASE_4_54_0.md).

## [4.53.0]

- Compare round-fiber networks at equal grip force or displacement.
- Map geometry-driven terminal power changes back to solid mesh cells.
- See the [4.53.0 release notes](docs/RELEASE_4_53_0.md).

## [4.52.0]

- Compare three elastic layouts on one conforming round-fiber mesh.
- Export before-and-after solid displacement, pore velocity, and optional DC fields as VTU.
- See the [4.52.0 release notes](docs/RELEASE_4_52_0.md).

## [4.51.0]

- Compare resistance through the solid and flow around it using one deformation.
- Reuse the unloaded flow to initialize a compatible deformed mesh solve.
- Compare two round scaffolds built from explicit StructureGraph connectivity.
- See the [4.51.0 release notes](docs/RELEASE_4_51_0.md).

## [4.50.0]

- Add a fused round-fiber solid-to-pore flow example.
- Admit finer solid meshes for CG pore wall transfer.
- Save coupled voltage, temperature, and cell Joule power as VTU.
- See the [4.50.0 release notes](docs/RELEASE_4_50_0.md).

## [4.49.0]

- Add sparse Tet4 conduction and DC-to-Joule heating.
- Export quadratic pore velocity before and after solid loading.
- See the [4.49.0 release notes](docs/RELEASE_4_49_0.md).

## [4.48.0]

- Export original fiber polylines to VTU with source lineage.
- Reduce Gmsh line export memory without changing files.
- Run open-pressure solid-to-pore and directional solid-to-resistance examples.
- See the [4.48.0 release notes](docs/RELEASE_4_48_0.md).

## [4.47.0]

- Report axial Darcy permeability and superficial velocity from periodic pore flow.
- Transfer wall motion on larger conforming pore meshes with a bounded iterative solver.
- Optionally preserve original polyline segments in Gmsh export.
- See the [4.47.0 release notes](docs/RELEASE_4_47_0.md).

## [4.46.0]

- Report geometry and per-material conductivity contributions to two-terminal resistance sensitivity from one reference DC solve.
- Defer cubic interpolation until fiber resampling is requested.
- See the [4.46.0 release notes](docs/RELEASE_4_46_0.md).

## [4.45.0]

- Compute first-order two-terminal geometric resistance sensitivity from a Tet4 mesh and an ID-aligned displacement direction.
- See the [4.45.0 release notes](docs/RELEASE_4_45_0.md).

## [4.44.1]

- Speed up bounded JSON size checks for full LAMMPS histories.
- Build the same mesh faster for the bundled three-dimensional mechanoelectric sweep.
- See the [4.44.1 release notes](docs/RELEASE_4_44_1.md).

## [4.44.0]

- Compare matched Tet4 pore meshes under the same pressure drop or pressure gradient.
- Warm-start closely matched periodic Stokes solves from the reference geometry.
- See the [4.44.0 release notes](docs/RELEASE_4_44_0.md).

## [4.43.0]

- Accelerate independent reaction and strain-energy recovery for banded Tet4 prescribed motion.
- Run a three-dimensional resistance-attribution example from the installed package.
- See the [4.43.0 release notes](docs/RELEASE_4_43_0.md).

## [4.42.1]

- Match Tet4 resistance-attribution displacements by exact node ID, including IDs above 2⁵³.
- See the [4.42.1 release notes](docs/RELEASE_4_42_1.md).

## [4.42.0]

- Reuse a conforming solid-to-pore wall transfer across repeated displacement cases.
- Separate geometry and conductivity effects on two-terminal Tet4 resistance.
- See the [4.42.0 release notes](docs/RELEASE_4_42_0.md).

## [4.41.0]

- Recover the default open-pressure Stokes solve when global liquid continuity needs another iteration, without relaxing cap or energy acceptance.
- Run the signed throughput and velocity-profile comparison from the command line.
- Reproduce a common-inlet, three-dimensional flow redistribution example with the existing bounded direct solver.
- See the [4.41.0 release notes](docs/RELEASE_4_41_0.md).

## [4.40.0]

- Compare two saved quadratic Stokes velocity fields on matching inlet and outlet caps, separating signed throughput from normal-velocity redistribution.
- Gather cap geometry and velocities in batches without changing comparison results.
- See the [4.40.0 release notes](docs/RELEASE_4_40_0.md).

## [4.39.0]

- Add an explicit 3D transport-geometry preparation API for prescribed XYZ translations and fixed-area chord conductance.
- Reduce repeated roundoff budget admission cost without changing numerical bounds or exceptional-value handling.
- See the [4.39.0 release notes](docs/RELEASE_4_39_0.md).

## [4.38.0]

- Report signed flow separately for each connected opening in a saved quadratic Stokes field.
- Optionally seed streamlines on each opening of the inlet cap in the native browser, including smaller, offset openings.
- See the [4.38.0 release notes](docs/RELEASE_4_38_0.md).

## [4.37.0]
- Export an optional complete quadratic pressure-flow velocity field to VTK tetra10 with original mesh IDs.
- Add a local viewer and an installed example to generate, solve, and view a fixed-pressure three-dimensional pore.
- See the [4.37.0 release notes](docs/RELEASE_4_37_0.md).

## [4.36.0]
- Add an experimental NGSolve open-pressure Stokes solver for connected Tet4 pores, with integrated cap flow and conservation checks.
- See the [4.36.0 release notes](docs/RELEASE_4_36_0.md).

## [4.35.0]
- Color the Tet4 browser viewer by signed physical displacement and inspect its vector at the selected point.
- Generate and solve the two-material round-fiber network from an installed FiberNet package.
- See the [4.35.0 release notes](docs/RELEASE_4_35_0.md).

## [4.34.0]
- Inspect material regions in a solved three-dimensional Tet4 mesh using a local browser.
- See the [4.34.0 release notes](docs/RELEASE_4_34_0.md).

## [4.33.0]
- Add an optional Rustworkx topology backend with the same FiberNet result schema.
- Lower peak memory of prescribed-displacement Tet4 solves without changing physical outputs.
- See the [4.33.0 release notes](docs/RELEASE_4_33_0.md).

## [4.32.0]
- Run the tagged three-dimensional material example from the installed package, including imported Gmsh meshes and ParaView export.
- Set Young modulus and Poisson ratio by named physical volume without remeshing.
- Report local signed grip-reaction sensitivities by material region from one fixed-stroke solve.
- See the [4.32.0 release notes](docs/RELEASE_4_32_0.md).

## [4.31.0]
- Run the installed 3D force–resistance and matched-force pore-flow examples from any directory without a source archive.
- Reuse a scalar velocity factor in the periodic Stokes solver, retaining both full-system LU fallbacks and the same input and physics checks.
- See the [4.31.0 release notes](docs/RELEASE_4_31_0.md).

## [4.30.0]
- Reduce sparse LU fill for periodic Stokes, retaining the original solver settings as fallback after rejection.
- Use inverse-residual certification for well-conditioned iterative Tet4 DC geometry.
- Add a fixed-voltage physical scaling and unit-conversion regression.
- See the [4.30.0 release notes](docs/RELEASE_4_30_0.md).

## [4.29.0]
- Add three mesh resolutions and a load-position sensitivity example for 3D force–resistance.
- Reuse packed connectivity checks in the iterative Tet4 DC solver.
- Reuse the undeformed Stokes reference across matched deformed pore geometries.
- Support single-material Gmsh input and nodal result VTU export.
- See the [4.29.0 release notes](docs/RELEASE_4_29_0.md).

## [4.28.0]
- Reuse the AMG system across up to eight fixed-restraint static Tet4 force cases, with independent result checks.
- Batch stiffness assembly and reuse face connectivity in the optional iterative Tet4 mechanics solver.
- Add a tagged Gmsh grip example with optional custom physical group names and an initial geometric resistance slope option for the fused-lattice sweep.
- See the [4.28.0 release notes](docs/RELEASE_4_28_0.md).

## [4.27.0]
- Add optional AMG-CG for larger standalone static Tet4 elastic solids, keeping the direct solver as the default.
- Batch cell geometry evaluation in iterative DC solves; add a five-point proportional-stroke mechanics-to-DC example.
- Accelerate exact nonzero-volume admission through bounded intervals, keeping the exact fallback for ambiguous cells.
- See the [4.27.0 release notes](docs/RELEASE_4_27_0.md).

## [4.26.0]
- Add opt-in iterative standalone DC conduction for larger fused Tet4 solids with the same input and output contracts.
- Add a conforming solid-deformation to periodic pore-flow example with matched displacement or grip force.
- See the [4.26.0 release notes](docs/RELEASE_4_26_0.md).

## [4.25.0]

- Add an opt-in, bounded Stokes solver for periodically driven Tet4 pores.
  Include a square-duct reference and a synthetic three-path obstacle example.
- Compare how stiffness placement changes reaction force and resistance
  sensitivity at the same axial strain in a fused 3D Tet4 network.
- See the [4.25.0 release notes](docs/RELEASE_4_25_0.md).

## [4.24.0]

- Add a complete 3D load-to-resistance example that compares three measurement
  axes and two cross-section assumptions on the same mechanical state.
- Add `fibernet.sim.tet4.static_tet4_strain_energy_by_material` and a fused
  solid example comparing force and displacement control.
- Compare viscoelastic material placements at equal inventory.
- See the [4.24.0 release notes](docs/RELEASE_4_24_0.md).

## [4.23.0]

- Add experimental per-member linear viscoelastic laws to planar, quasistatic
  FEM histories using stable edge IDs. Mapped cases can continue in process
  without changing existing uniform-material result files.
- Add examples for frequency sweeps, stable solid material retagging, and
  viewing three-cylinder fusion-zone thermoelastic fields.
- See the [4.23.0 release notes](docs/RELEASE_4_23_0.md).

## [4.22.0]

- Add `fibernet.sim.tet4.solve_static_tet4_load_cases` for 1 to 8 ordered
  nodal force cases sharing a Tet4 mesh, materials, and zero-displacement
  restraints. Reuse system setup and keep per-case numerical checks.
- See the [4.22.0 release notes](docs/RELEASE_4_22_0.md) and the
  [Tet4 guide](docs/TET4_STATIC.md#solve-several-load-cases-on-the-same-solid).

## [4.21.5]

- Require ordered inputs when explicit node or edge IDs are supplied to the
  raw beam FEM result adapter. Sets and frozensets are rejected.
- Reject incoming nonzero Fraction and NumPy floating conductance values that
  would round to zero, while preserving real zeros and ordinary rounding.
- Document junction stiffening under three distinct Tet4 cap loads, with the
  global compliance trend and mesh-sensitive cross-cap terms reported separately.
- See the [4.21.5 release notes](docs/RELEASE_4_21_5.md).

## [4.21.4]

- Reject conflicting prescribed DC voltages before conversion, and reject
  prescribed values that cannot be represented exactly as binary64.
- Keep exact integer-encoded MCP voltage checks consistent with the native
  solver.
- Add a four-terminal Joule heating example with a transient heat ledger.
- Add an example that groups 3D mixed-material beam data by parent
  geometry and document stable-ID transfer to manufacturing centerlines.
- See the [4.21.4 release notes](docs/RELEASE_4_21_4.md) for the commands.

## [4.21.3]

- Report area-weighted axial end-face displacement alongside the original
  node mean in the fused-cylinder matched-power comparison.
- Check closed, oriented Tet4 material boundaries against the summed
  cell volumes. Cavity shells retain their negative contribution.
- Document VTU material inspection and a fixed-temperature comparison
  that changes only the junction Young's modulus.
- See the [4.21.3 release notes](docs/RELEASE_4_21_3.md) for the commands.

## [4.21.2]

- Compare junction conductivity on two-region Tet4 solids at matched total
  Joule power, with one-way transfer to thermoelasticity.
- Preview the crosslinked LAMMPS example's SI input deck before choosing
  a native runtime.
- Document provider-free Taichi BCC preflight from a source archive, and
  test Tet4 comparison input checks.
- See the [4.21.2 release notes](docs/RELEASE_4_21_2.md) for the commands.

## [4.21.1]

- Generate two independent tagged meshes of one fused-cylinder CAD solid
  and import both as native Tet4 bundles.
- Include the original fitted-junction `.geo` beside its existing JSON
  fixture in the source distribution.
- See the [4.21.1 release notes](docs/RELEASE_4_21_1.md) for the optional
  Gmsh and Meshio workflow.

## [4.21.0]

- Solve steady DC, transfer its Joule heat, and include surface convection
  on the same tetrahedral solid with a single call.
- Read the electrical and thermal results separately, including the heat
  source passed between solvers, convection and fixed-temperature exchange.
- See the [4.21.0 release notes](docs/RELEASE_4_21_0.md) for a runnable
  electrically heated bar and a heat balance.

## [4.20.0]

- Exchange steady heat with a specified ambient on selected Tet4 faces
  using a uniform convection coefficient. The surface heat follows
  the computed temperature instead of being prescribed as a flux.
- Combine convection with signed volumetric heat and read its contribution
  separately from the prescribed-temperature response.
- See the [4.20.0 release notes](docs/RELEASE_4_20_0.md) for a runnable
  heated-bar example with an independent heat balance.

## [4.19.0]

- Solve steady Tet4 conduction with signed volumetric heat and a uniform
  inward heat flux on selected exterior triangles in one calculation.
- Inspect volume, surface, effective nodal loads and prescribed-temperature
  reactions separately, with heat and temperature-pairing checks.
- See the [4.19.0 release notes](docs/RELEASE_4_19_0.md) for a runnable
  example with internal heat generation and balancing surface cooling.

## [4.18.0]

- Solve steady direct-current conduction on Tet4 solids with prescribed
  electrode voltages and isotropic electrical conductivity by material.
- Use the cellwise Joule power as a one-way source for steady heat conduction
  on the same mesh, with a separate thermal conductivity map.
- See the [4.18.0 release notes](docs/RELEASE_4_18_0.md) for a runnable
  two-material current and heat balance.

## [4.17.0]

- Prescribe a uniform inward heat flux on selected exterior Tet4 triangles
  using stable node IDs. Positive flux heats the solid; negative flux cools it.
- See the [4.17.0 release notes](docs/RELEASE_4_17_0.md) for a runnable
  conduction and heat-balance example.

## [4.16.0]

- Prescribe steady volumetric heating or cooling by stable cell ID on a
  Tet4 mesh, with prescribed nodal temperatures and isotropic conductivity
  by material. The existing source-free solver is unchanged.
- See the [4.16.0 release notes](docs/RELEASE_4_16_0.md) for a runnable
  internally heated tetrahedron and heat-balance check.

## [4.15.0]

- Solve bounded, steady, source-free heat conduction on a Tet4 mesh with
  prescribed temperatures and isotropic conductivity by material.
- See the [4.15.0 release notes](docs/RELEASE_4_15_0.md) for a runnable
  two-material series example.

## [4.14.0]

- Export one prescribed-temperature Tet4 solve as an optional VTU
  diagnostic with temperatures, displacements, cell-mean stress,
  integrated cell energy and stable IDs. The writer never overwrites.
- Find the three-cylinder thermal expansion comparison in the Tet4 guide.
- See [4.14.0 release notes](docs/RELEASE_4_14_0.md).

## [4.13.0]

- Add an experimental Python snapshot for small-strain Tet4 thermoelasticity
  at prescribed nodal temperatures, with signed thermal expansion by material.
  Read displacement, support reactions, cell-mean stress and elastic energy.
- Compare two material assignments on the same synthetic shared-face mesh
  in the [4.13.0 release notes](docs/RELEASE_4_13_0.md).

## [4.12.0]

- Add an opt-in Python API to run a small 3D welded-beam thermoelastic snapshot
  from a selected frame of a complete local electrothermal JSON archive.
  The original graph and materials must match; the API does not restart or
  change the archived simulation. The planar and direct 3D routes are unchanged.
- See [4.12.0 release notes](docs/RELEASE_4_12_0.md).

## [4.11.0]

- Add an opt-in experimental Python snapshot for prescribed-temperature
  thermoelasticity of small welded 3D beam frames. The direct API takes explicit
  temperatures, per-member expansion coefficients and supports; it does not
  enable a 3D saved-electrothermal mechanics route.
- Add separate source examples for 3D mixed-material linear beam FEM and 3D
  temperature-dependent DC heating.
- See [4.11.0 release notes](docs/RELEASE_4_11_0.md).

## [4.10.5]

- Reject a 3D beam-frame prescribed displacement with more than six components
  before stiffness assembly, so an extra component cannot constrain a different node.
- See [4.10.5 release notes](docs/RELEASE_4_10_5.md).

## [4.10.4]

- Accept the NumPy boolean boundary-face flags emitted by native tiled graphs
  when preparing isolated Taichi requests. The request still uses exact JSON
  booleans; malformed flags remain errors, and the solver is unchanged.
- Clarify that reading the result does not require Taichi in the caller; the
  worker still requires the qualified runtime.
- See [4.10.4 release notes](docs/RELEASE_4_10_4.md).

## [4.10.3]

- Restore the default re-entrant honeycomb and all six documented historical
  factory names in `fibernet.api.create_metamaterial`. These names use their
  original geometry and the existing tiling and welding workflow. Registered
  generators still take precedence; the unified factory is unchanged.
- See [4.10.3 release notes](docs/RELEASE_4_10_3.md).

## [4.10.2]

- During batch resume, refuse a recognizable saved result at the historical
  output path of a removed successful input. Existing source-bound checkpoint
  rules are unchanged; this does not migrate old checkpoints.
- Reject actively masked legacy `Fiber` centerline coordinates before NumPy
  conversion. Fully observed inputs and custom NumPy conversion are preserved;
  legacy VTP format is unchanged.
- See [4.10.2 release notes](docs/RELEASE_4_10_2.md).

## [4.10.1]

- Reject unordered positional inputs to `graph_batch` to prevent inconsistent
  graph IDs and feature column order. Ordered input and output schemas are unchanged.
- Add a source example comparing fitted Tet4 results before and after prescribed
  local refinement on the same polyhedral geometry.
- Do not leave an empty result when the saved-temperature mechanics example's
  solve or JSON serialization fails; never overwrite an existing output.
- See [4.10.1 release notes](docs/RELEASE_4_10_1.md).

## [4.10.0]

- Prescribe signed Cartesian displacement in metres by stable node ID in
  Tet4 static solves, structural preflight and optional result VTU export.
  Existing force-only calls and mesh formats are unchanged.
- Compare three material layouts on the same joined-cylinder mesh under
  the same imposed axial stroke using the fitted source example.
- See [4.10.0 release notes](docs/RELEASE_4_10_0.md).

## [4.9.2]

- Reopen completed rotational BPM task folders saved without restart on
  supported POSIX systems, using the existing offline LAMMPS reader. LAMMPS
  is not needed to read the saved files.
- See [4.9.2 release notes](docs/RELEASE_4_9_2.md).

## [4.9.1]

- Preserve valid positive NumPy integer edge segment counts in native
  StructureGraph JSON, without mutating the graph or changing ordinary
  Python-integer JSON output.
- Add source examples for equal-volume Tet4 material placement under x,
  y, or z loading and for compact topology of already segmented 3D masks.
- See [4.9.1 release notes](docs/RELEASE_4_9_1.md).

## [4.9.0]

- Prepare Taichi displacement schedules by stable graph node ID instead of
  internal row number, including fractional integration steps.
- The welded Tet4 example uses the public traction and budget helpers and
  reports the fraction of strain energy in the junction. The bundle guide
  shows how to share and replay matching mesh/material and load files.
- LAMMPS CLI results retain the verified Python and LAMMPS SHA256 values
  when admitted executable paths are symlinks.
- See [4.9.0 release notes](docs/RELEASE_4_9_0.md).

## [4.8.0]

- Inspect the structural factor budget of a Tet4 mesh and restraint layout
  without supplying loads, assembling stiffness, or solving.
- Convert constant global traction on explicitly selected exterior Tet4
  triangles into stable-ID nodal forces, without changing the solver inputs.
- Handle cyclic VTU output-directory symlinks with a CLI path error instead
  of a traceback on affected Python versions.
- See [4.8.0 release notes](docs/RELEASE_4_8_0.md).

## [4.7.0]

- Add opt-in Tet4 cell strain, tensile-positive Cauchy stress and volume
  arrays, with exact stable cell and material IDs.
- Add one-way static Tet4 result export to VTU using optional Meshio.
  The welded-junction comparison writes both cases with `--write-vtu-dir`.
  The default example remains JSON-only and needs no Meshio.
- See [4.7.0 release notes](docs/RELEASE_4_7_0.md).

## [4.6.0]

- Add a bounded linear Tet4 static solver for conforming solid meshes with
  per-cell materials, nodal forces, and zero Cartesian restraints. The solver
  returns SI displacements, reactions, and strain energy.
- Add a reproducible two-tier welded-junction example. Meshio remains
  optional for mesh exchange; the solver and existing beam APIs are independent.
- See [4.6.0 release notes](docs/RELEASE_4_6_0.md).

## [4.5.0]

- Add optional Tet4 geometry and material interchange using Meshio. Local v1
  bundles preserve point and cell order, tetrahedral winding, exact uint64
  IDs, declared coordinate units, and isotropic material constants.
- See [4.5.0 release notes](docs/RELEASE_4_5_0.md) and the
  [two-material example](docs/TET4_VTU_BUNDLE.md).

## [4.4.9]

- Reject invalid connectivity layouts in the 3D beam solver before element
  assembly instead of silently ignoring extra rows.
- Reject nonunit 3D x-stretch requests on graphs with zero x span before
  any result is written.
- See [4.4.9 release notes and migration](docs/RELEASE_4_4_9.md).

## [4.4.8]

- Prevent precision loss in custom VTU point and cell fields when mixed
  numeric types would round integer values. Unrepresentable fields fail
  before a bundle is written.
- See [4.4.8 release notes and migration](docs/RELEASE_4_4_8.md).

## [4.4.7]

- Preserve distinct fiber coordinates and connectivity in legacy Gmsh geometry
  exports. Exactly coincident samples still share nodes; resampling that
  produces a zero-length line fails before the destination is written.
- See [4.4.7 release notes and migration](docs/RELEASE_4_4_7.md).

## [4.4.6]

- Preserve fiber endpoints when mapping a custom StructureGraph with sparse
  node IDs onto a 3D surface. Older versions could silently connect the wrong
  corners or raise an index error after a node was deleted.
- See [4.4.6 release notes and migration](docs/RELEASE_4_4_6.md).

## [4.4.5]

- Check historical batch-result paths before resume, including fully completed
  input sets; reject input/output aliases before writing.
- Reject masked VTU source geometry and boundary data, and invalid or
  inconsistent node/edge record IDs; preserve valid stable-ID exports.
- Extend the versioned axial-backend example to a 120-node, 573-bar 3D case.
- See [4.4.5 release notes and migration](docs/RELEASE_4_4_5.md).

## [4.4.4]

- Read explicitly selected native StructureGraph 3.1 inputs in the fracture CLI.
- Add opt-in rotational BPM preparation and typed results for a pinned external
  LAMMPS provider, retaining stable identities and native rupture steps.
- Reject masked regression inputs before conversion, preserve fitted models
  after rejected refits, and report expected and received training shapes.
- Align each animated fiber with its own displacement rows and preserve slow
  GIF playback durations.
- Add versioned source examples for paired fracture, reference conductance,
  matched axial backends and sequential thermal-to-mechanics/transport export.
- See [4.4.4 release notes and migration](docs/RELEASE_4_4_4.md).

## [4.4.3]

- Preserve sampled welds, stable fiber identities and scientific values across
  graph conversion, component joining, interchange and export.
- Correct sparse 2D beam moment recovery, planar density and pore geometry.
  Preserve full linear beam strain energy separately from the axial proxy.
- Add opt-in sparse adjacency and HDF5 mechanical properties, plus installed
  onboarding and grouped CPU-training guidance.
- Reduce planar and 3D generator overhead and batch 3MF XML writes.
- See [4.4.3 release notes and migration](docs/RELEASE_4_4_3.md).

## [Unreleased] - Generated ZigZag endpoint welds

- Store each welded junction's actual endpoint parameters on its fibers.
  Junctions remain attached during sampled box trimming and native export.
- Refresh source-checkout and released-package quickstart guidance.

## [Unreleased] - Optional HDF5 mechanical property records

- Select HDF5 format 0.2.0 to retain JSON cross-section parameters and native
  numeric crosslink strength and stiffness. Existing calls continue to write
  the 0.1.0 layout with the same file replacement behavior.

## [Unreleased] - Shared geometry in network transforms

- Mirror, rotate, scale and translate each fiber or crosslink object once,
  retaining repeated list entries and crosslink indices. Shared coordinate
  buffers, radius views and transformation controls stay independent.

## [Unreleased] - Consistent cross-section scaling

- Scale explicit rectangular, elliptical and hollow-tube section dimensions
  with network geometry. Uniform scaling preserves section area, fiber volume
  and volume fraction; scalar and vector factors retain calculation precision.

## [Unreleased] - Isolated RL rendering checks

- Use Matplotlib's bundled-font setting in plotting test subprocesses, keeping
  their data, backend, state and export checks within the existing deadline.

## [Unreleased] - Length-weighted planar fiber density

- Sum each fiber's nominal strip area when computing planar area fractions.
  Mixed radii now retain the same density when an unchanged centerline is
  divided into shorter fibers.

## [Unreleased] - Network DataFrame interchange

- Preserve the standard column schema for empty exports and import only
  observed categorical fiber groups. Report missing fiber labels before
  grouping instead of discarding their rows.
- Preserve categorical ordering and named-index grouping across supported
  pandas versions.
- Mark crosslinked fibers by network position, including networks whose
  displayed fiber labels differ from their list indices.

## [Unreleased] - Small-signal transport at nonzero reference voltage

- Solve each conducting component around a local voltage reference, then
  recover absolute potentials for field and conservation checks. Resolve
  small voltage differences on nonzero common-mode inputs.

## [Unreleased] - Complete history input samples

- Check time, load and constraint samples before NumPy conversion, retaining
  missing-value masks until validation. Fully specified histories keep their
  existing numerical results and free-constraint semantics.

## [Unreleased] - Concave OBJ surface domains

- Preserve planar concave boundaries and winding during quad conversion, including
  short and collinear boundary edges shared with adjacent faces.

## [Unreleased] - Independent catalog material properties

- Return independent nested custom property records from material catalog lookups.

## [Unreleased] - Independent imported materials

- Keep per-fiber materials independent when importing endpoint graphs, enabling
  repeatable parameter sweeps across source networks and sibling designs.

## [Unreleased] - Pore boundaries at coincident endpoints

- Treat exactly coincident XY endpoints as one vertex in the private pore
  embedding. Point-touching loops with separate input IDs keep their full
  areas without false hole subtraction or edge adjacency. Input graph IDs,
  structure metrics, geometric tolerances and owner screening remain unchanged.

## [Unreleased] - Polyline construction rollback

- Restore the original graph when polyline edge construction raises, including
  stable IDs, merge buckets and parallel-edge representatives. Successful calls
  retain their existing edge admission and no-op behavior.

## [Unreleased] - Pore owner candidate screening

- Screen containing-face candidates by component and inclusive bounding box
  before exact winding queries. Disjoint pore components skip winding work;
  nested-hole ownership, metrics, ordering and tolerances stay unchanged.


## [Unreleased] - Polyline coordinate preflight

- Validate every polyline coordinate and spatial lookup key before inserting
  nodes. A later invalid point leaves node/edge IDs, geometry and merge lookup
  unchanged, so the graph can be reused immediately after rejection.

## [Unreleased] - Nested planar pore boundaries

- Partition disconnected nested centerlines into non-overlapping bounded pore
  faces, including inner boundary lengths and edge-sharing neighbors. Count both
  sides of disconnected interior branches in the containing pore's perimeter.
- Preserve public signatures, feature names and non-pore calculations. Add
  analytical, graph/JSON and independent planar-cell regression checks. See
  [pore geometry and migration](docs/SNAPSHOT_PORE_SCALING.md).



## [Unreleased] - Full linear beam strain energy

- Add a detached full-strain-energy record to linear 2-D/3-D beam results and
  converted result metadata, including summary JSON. Include bending/torsion
  while excluding numerical regularization; preserve the legacy axial proxy.
- Mark unrecovered nonlinear and invalid numerical energy unavailable. Add
  analytical/quadrature tests and document units, work balance and persistence.

## [Unreleased] - Preserve geometry-analysis input meaning

- Reject nested masked coordinates and mixed boolean coordinates before NumPy
  promotion in explicit geometry/path analysis. Hidden coordinates no longer
  silently determine lengths, route selection or tortuosity.
- Preserve valid numeric geometry, stable-ID ordering, budgets and schema.
  Document explicit normalization of fully observed masked containers in the
  [geometry/path contract](docs/architecture/geometry-paths.md).


## [Unreleased] - FEA coordinate interpolation

- Use validated float64 endpoint snapshots when exporting Abaqus, ANSYS and
  Gmsh line geometry. Reassigned integer and float32 centerlines no longer
  overflow during interpolation; ordinary numeric lists export consistently
  with arrays. Reject masked, complex, boolean and nonnumeric coordinates before
  opening the output file. Source coordinates remain unchanged.

## [Unreleased] - 3D betweenness concentration

- Correct the sign of `GraphFeatureExtractor3D.edge_betweenness_gini` by
  applying the population Gini formula to ascending centralities. Unequal
  networks now have positive concentration instead of negative values.
- Preserve the 60-column layout, unweighted centrality, computation cutoff
  and zero fallbacks. Add exact shortest-path and pairwise-inequality oracles,
  persistence tests and [feature migration guidance](docs/graph_betweenness.rst).

## [Unreleased] - Explicit multi-weld import

- Add an opt-in exact legacy-to-native conversion for bounded straight fibers
  with multiple explicitly recorded interior welds. Preserve source-list mapping,
  per-fiber split order and detached material/metadata ownership. Do not infer
  crossings, snap near points, preserve source IDs as native IDs, or claim
  mechanical equivalence. Existing approximate and single-weld routes remain.
  See the [multi-weld contract](docs/MULTI_WELDED_JUNCTION_IMPORT.md).

## [Unreleased] - Detailed-result identity admission

- Validate node and selected-edge record IDs before ordinary detailed metrics
  are committed. Reject exactly coincident selected reference endpoints when
  deformed positions are supplied, preserving signed IDs, selected-edge order,
  force/energy provenance and existing backend routing. No new positive-length
  threshold or solver arithmetic is introduced. See the
  [identity contract](docs/architecture/result-identity-contract.md).

## [Unreleased] - Legacy trim crosslink preservation

- Preserve and remap surviving crosslinks in `core.transform.trim_to_box`.
  Whole-fiber mode keeps original attachments; sampled mode remaps attachments
  on retained vertices and intact original segments. Geometry selection and
  public signatures are unchanged. Crosslink-based derived results intentionally
  change from the old empty-link output; see the
  [compatibility and migration contract](docs/architecture/legacy-trim-crosslinks.md).

## [Unreleased] - Reduced-model configuration admission

- Reject nonfinite, malformed and out-of-range reduced-model controls at
  config/solver entry and before desktop cache lookup. Revalidate mutable
  configs at run entry, and normalize admitted NumPy scalars for float64
  coefficient arithmetic and JSON metadata. Public fields and ordinary
  Python-float numerical behavior are unchanged; see the
  [configuration and migration contract](docs/architecture/reduced-config-contract.md).

## [4.4.2] - 2026-11-13

See [4.4.2 release notes and migration](docs/RELEASE_4_4_2.md) for the complete
changes since published 4.4.1: detached StructureGraph metadata snapshots,
geometry/force corrections, per-edge FEM materials and stricter admission.
Shared transport graph validation, float64 recruitment thresholds and the
versioned recruitment replay archive are also included. Historical Unreleased
entries below remain as development history.

## [Unreleased] - Finite-width contact scaling

- Normalize contact raster geometry and width together so a change of length
  unit does not erase short-segment contacts through an absolute projection
  floor. Preserve field names, adjacency exclusions and raster budgets.
- Restore pixel spacing and overlap area to caller units, reject unrepresentable
  output scales, and add exact-pixel and public-route regressions. See
  [finite-width contact units](docs/FINITE_WIDTH_CONTACT_SCALING.md).

## [Unreleased] - Per-member cylinder geometry

- Preserve each represented edge's radius-length association in 3D cylinder
  volume and lateral-area sums, correcting five derived geometry features for
  heterogeneous radii, including native octet networks. Keep feature names,
  ordering, default missing radii and historical cap/floor conventions.
- Add analytical, generated-structure and scaling tests plus a runnable
  generation-to-FEM-to-JSON/CSV/VTK workflow. See the
  [radius workflow guide](docs/heterogeneous_radius_workflow.rst) for scope.

## [Unreleased] - Consistent scalar graph scaling

- Treat NumPy real numeric scalars and zero-dimensional numeric arrays like
  Python scalar factors when resizing StructureGraph radii as well as geometry.
  Keep vector coordinate-only behavior, material values and stable IDs unchanged.
- Reject masked scalar factors before reading hidden values. Add scalar parity,
  copy/serialization and analytical 2-D/3-D axial/bending FEM checks. See the
  [geometric scaling guide](docs/graph_scaling.rst) for units and vector semantics.

## [Unreleased] - Per-edge linear beam materials

- Add explicit graph-material selection for linear 2-D/3-D beam FEM using the
  existing StructureGraph. Preserve uniform defaults; validate and snapshot
  per-edge isotropic properties through assembly, recovery and result metadata.
- Add heterogeneous series, parallel, network, bending/torsion and ownership
  checks. Document material precedence, explicit units and axial-proxy energy.

## [Unreleased] - Static network workflow checks

- Add real small-network static FEM, saved-result analysis and VTK workflow
  tests with an independent energy-Hessian oracle. Document stored material
  precedence, numerical regularization and axial-proxy versus full beam energy.
  No solver law or public API changes.

## [Unreleased] - Legacy VTK attribute admission

- Reject malformed field names, nonnumeric/complex/nonfinite attributes and
  float32-overflowing values before legacy VTK export opens its destination.
  Invalid attributes no longer truncate an existing output or emit invalid
  records. Public signatures, coordinate and valid attribute bytes are
  unchanged. See [attribute ordering and precision](docs/io/legacy_vtk_attributes.md).

## [Unreleased] - Beam FEM radius admission

- Reject nonpositive, boolean and non-real beam radii before FEM graph dispatch,
  and reject unrepresentable circular sections instead of returning invalid
  stresses. Use float64 section arithmetic to prevent NumPy integer-power
  overflow. Graph storage, explicit material precedence, units and public
  signatures are unchanged. See the [FEM radius contract](docs/METHODS_BEAM_FEM_CONTRACT.md#circular-section-radius-admission).

## [Unreleased] - Nested masked learning geometry

- Reject masked coordinates and internal-point rows nested in lists, tuples or
  object arrays before creating a `GraphBatch`, including all-false masks.
  NumPy conversion previously could silently expose hidden internal-point
  values as valid geometry and length features. Ordinary numeric snapshots,
  v1/v2 schemas, ID mappings and public signatures remain unchanged. See the
  [graph-data contract](docs/architecture/graph-data-usage.md).

## [Unreleased] - Native 3D cell dimension validation

- Reject invalid `pattern_3d` box dimensions before built-in or registered
  factory work, including zero-width cells, negative extents and complex values
  that previously could collapse, reflect or silently change the generated
  geometry. Valid scalar types, argument precedence and zero-grid behavior are
  preserved. See the [3D dimension contract](docs/METHODS_3D_GENERATION_PARAMETERS.md).

## [Unreleased] - Unprofiled harmonic output admission

- Reject unprofiled LAMMPS harmonic tasks whose mandatory trajectory atom rows
  alone exceed the explicit aggregate or per-file output budget, before runtime
  validation or launch. This lower bound is not a size forecast or native-engine
  qualification. Public signatures, graph/SI unit semantics, named-profile
  forecasts and runtime watchdogs are unchanged. See the
  [admission scope](docs/integrations/LAMMPS_HARMONIC_CLI.md#explicit-runtime-and-lifecycle).

## [Unreleased] - Manufacturing provider requirement

- Require `manifold3d>=3.2.0` in the manufacturing/full extras and check
  `Manifold.simplify` before constructing native geometry. Version 3.1.0 exposes
  `to_mesh64` but lacks `simplify`, so the old unversioned dependency could fail
  late with `AttributeError`. Public signatures, meshing and export algorithms
  are unchanged. See [provider requirements and validation](docs/solid_validation.md#surface-extraction-precision).

## [Unreleased] - Kagome lattice perturbation

- Honor positive `perturbation` and its `seed` in `lattice_2d(topology="kagome")`,
  including `create("lattice_2d", ...)`. Apply displacement after existing tile
  connectivity is built and before rotation. Zero perturbation, public
  signatures and other lattice types are unchanged. Historical Kagome calls
  silently ignored positive perturbation; see the
  [usage and migration contract](docs/architecture/lattice-perturbation-contract.md).

## [Unreleased] - Ionic bond force direction

- Correct `IonicBond.compute_force` to return force on the first endpoint,
  matching Spring and Covalent crosslinks and the negative first-endpoint
  energy gradient. Opposite charges attract and like charges repel. Nonzero
  returned forces and newly stored state forces reverse sign; magnitudes,
  energies, constructor signatures and rupture thresholds are unchanged.
  External callers using the previous sign must follow the
  [endpoint and migration contract](docs/architecture/crosslink-force-contract.md).

## [Unreleased] - transformed tiling boundary labels

- Recompute `tile_with_transforms` node flags on the nominal outer XY planes
  after per-cell transformation and translation. Keep the first welded
  representative's labels and leave both Z flags false. Geometry and public
  signatures are unchanged. Boundary/internal selections and derived features
  intentionally change from the previous all-false labels; see the
  [usage and compatibility contract](docs/architecture/transformed-tiling-boundaries.md).

## [4.4.1] - 2026-11-09

See [4.4.1 release notes and migration](docs/RELEASE_4_4_1.md) for changes
since 4.4.0, including the CSV, k-core and rotation fixes. Historical Unreleased
entries below remain as development history.

## [Unreleased] - Scale-invariant 3D rotation axes

- Normalize 3D rotation axes without overflowing or underflowing their norm.
  Large and tiny finite axis magnitudes now preserve rigid geometry. Reject
  malformed, complex, nonfinite and zero axes before copying a 3D graph.
  Public signatures, default-axis rotation and 2D axis behavior are unchanged.

## [Unreleased] - 3D graph k-core correction

- Restore `GraphFeatureExtractor3D` k-core values by computing the unweighted
  mean degree locally, including isolated nodes. `kcore_frac` retains its
  maximum-core-number / mean-degree formula and can exceed one. Names, order
  and signatures are unchanged, but historical all-zero k-core values change.
  See [migration guidance](docs/architecture/graph-feature-3d-kcore.md) before
  combining corrected feature values with existing datasets or models.

## [Unreleased] - CSV training input preservation

- Reject model destinations that identify the input CSV entry before training,
  including symlink, case-insensitive and Unicode-normalization aliases. Distinct
  hardlink entries remain supported; ambiguous same-parent aliases require readable
  directory entries and exact spellings. Native Dataset training and model
  serialization are unchanged.

## [Unreleased] - LAMMPS dual-reference displacement

- Add `compare_lammps_node_displacements` in `fibernet.analysis.geometry_paths`
  to compare final LAMMPS positions with the loaded initial graph and an explicit
  reference graph. Align by stable node IDs, verify initial units and graph digest,
  and return detached metre-valued arrays. Reference correspondence and coordinate
  frame remain caller responsibilities. This is geometry-only post-processing.
- Reject silent zero displacement caused by FTZ/DAZ floating-point modes,
  including when distinct normal coordinates have a subnormal difference.

## [Unreleased] - LAMMPS stable edge history

- Add `EdgeLengthHistory` and `edge_length_history` in the explicit
  `fibernet.integrations.lammps_backend` module. Extract aligned step/time/SI
  endpoint-distance tuples by stable StructureGraph edge ID from a prepared run
  and parsed result, including sampled CG trajectories. This is geometry-only
  post-processing, not native output authentication or physical validation.

## [Unreleased] - LAMMPS projection numeric range

- Use scaled Euclidean norms for projected bond lengths and maximum displacement.
  Compute stretch statistics without directly squaring extreme values, and
  translate tightly clustered stretches before scaling their spread.
  Reject nonfinite projected quantities and nonzero force/stretch values that
  underflow to zero. Public signatures and graph/SI unit conventions are unchanged.
  Regression evidence uses synthetic protocol fixtures, not native engine runs.

## [Unreleased] - snapshot pore units

- Normalize planar pore geometry by the active edge-endpoint span before
  detecting bounded centerline faces, then return pore areas in caller units
  squared and perimeters in caller units. For well-conditioned geometry, pore
  results are less sensitive to length units; approximate tolerances and
  near-degenerate geometry limitations remain.
  Structure/contact calculations and the caller-unit straightness cutoff are
  unchanged. Historical pore results near the old tolerances may change.

## [Unreleased] - snapshot open-chain straightness

- Include both boundary nodes when measuring the chord divided by full path
  length of an open chain containing degree-2 nodes. Exclude closed walks and
  retain the existing single-edge exclusion and 1e-12 caller-unit length cutoff.
  Affected straightness values intentionally change; public signatures and
  other feature calculations are unchanged by this correction. Pore unit
  normalization is documented separately.

## [Unreleased] - tutorial pipeline artifact recovery

- Restore persisted native graphs instead of regenerating them when the tutorial
  pipeline resumes. Validate generation inputs, saved simulation summaries, and
  feature-file bindings before continuing; reject missing or inconsistent files
  without overwriting them. Legacy checkpoints without artifact bindings require
  a fresh data directory. This does not restore interrupted solver state.

## [4.4.0] - 2026-11-06

See [4.4.0 release notes and migration](docs/RELEASE_4_4_0.md) for the changes
since 4.3.0. Historical Unreleased entries below are retained as development
history and include changes already shipped in earlier releases.

## [Unreleased] - offline LAMMPS saved-run reader

- Add `read_saved_lammps_run` to reconstruct existing saved preparation files
  and parse captured output without runtime admission or engine execution.
- Require a caller-supplied manifest digest, exact current-compiler regeneration,
  bounded POSIX regular-file reads and explicit nonauthentication semantics.
  Returned SI output is protocol-checked, not certified as original engine data
  or physically valid; compiler drift is rejected without automatic migration.

## [Unreleased] - gyroid factory parameters

- Forward `lattice_3d(topology="gyroid")` parameters `grid_size`, `radius`, and
  `material` to the existing backend instead of silently discarding them.
  Calls without these options now use the documented factory defaults
  `(3, 3, 3)` and `0.1`, rather than the backend defaults `(2, 2, 2)` and `0.15`.
  To retain the previous default geometry and radius, pass `grid_size=(2, 2, 2)`
  and `radius=0.15` explicitly. Direct `gyroid_lattice_3d` defaults are unchanged.
- This routes parameters to the existing TPMS-inspired fiber-network generator;
  it does not produce a solid or shell gyroid or qualify mechanical behavior.
  The existing backend does not use `threshold`, and the factory's `seed` and
  `perturbation` do not affect this route. Those behaviors are unchanged.

## [Unreleased] - checked graph prediction

- Add `predict_gnn` for existing CPU scalar FiberGNN models and GraphBatch v1,
  checking caller-declared raw XYZ+dimension compatibility while preserving
  graph identity and prior module modes. Low-level forward remains unchanged.
- Return graph-aligned model-space predictions with an explicit caller-supplied
  target name and unknown target-unit/transform statuses.

## [Unreleased] - raw beam-resultant availability

- Expose the existing component contract on raw 2-D, 3-D and incremental 2-D beam results. Preserve numeric outputs and approximate qualifications; unrecovered 3-D shear slots remain explicitly unavailable.
- Document caller-qualified field-learning targets and retain unknown legacy component availability.

## [Unreleased] - explicit Taichi geometry policy

- Breaking input acceptance: graph-based spring/Taichi calls now reject nonempty edge-owned `internal_points` by default. Explicit `geometry_policy="endpoint_chord"` retains the existing endpoint interpretation without modifying the graph or claiming curved-fiber mechanics.
- Forward the policy through direct/facade, streaming batch, Dataset and RL callers; bind batch/Dataset resumes to the policy and helper source. Actual-node straight-edge segmentation remains accepted, and generator/sampling defaults are unchanged.
- Preserve geometry provenance in ordinary result metadata. Legacy results are not backfilled. See `docs/TAICHI_GEOMETRY_POLICY.md` for migration and scope.

## [Unreleased] - RL evaluation isolation

- Add keyword-only `eval_env` to `fibernet.rl.algorithms.train_rl`, enabling automatic evaluation independently of model saving.
- Reject shared known in-process training/evaluation environment objects before model or callback construction. Remote resources and custom wrappers still require caller-managed isolation.
- Save-only calls now warn and skip unsafe automatic evaluation on the training environment, while retaining checkpoint/final saves. Provide an independent `eval_env` to restore best-model selection.
- Document migration and bounded validation in `docs/architecture/rl-evaluation-isolation.md`; add inert contract regressions without real model training or simulation.
- Correct root/easy `train_rl` documentation to identify random-policy rollout statistics, not policy learning, and clarify batch damping's existing metadata-only behavior. Runtime and exports are unchanged; source-bound batch resume may require a fresh output directory after this documentation change.

## [Unreleased] - thermal reconstruction budget

- Bound thermal capacity reconstruction with outward-rounded `C*rho`, where `rho` is the current returned-temperature reconstruction radius; retain separate field-evaluation allowances and unchanged algebraic/precision thresholds.
- Identify this numerical acceptance revision with `thermal_capacity_reconstruction_profile: binary64-rn-capacity-rho-1` in transient and coupled electrothermal provenance. Public call signatures and result layouts are unchanged; numerical bounds and acceptance outcomes may differ.
- Preserve explicit refusal for lost increments, unrepresentable products and heat scales too small for the precision budget. Smaller time steps are not guaranteed to be representable; this correction does not establish trajectory convergence or coupled-energy accuracy.
- Include self-contained synthetic acceptance/refusal tests with exact rational equation checks; no external capture file is required.

## [Unreleased] - runtime compatibility

- Use ASCII status labels in easy training and batch helpers so decorative symbols do not break narrow redirected consoles; no locale or stream configuration is changed
- Read UTF-8 Python source fixtures explicitly in documentation/exporter tests; keep graph JSON loading on its historical default text codec
- Test invalid UTF-8 batch input with a complete graph and independent UTF-8/cp1252 disk-decoding oracles, separating decoder failures from stub-engine failures

- Temporarily restrict TaichiEngine and accel/full/dev extras to Taichi 1.7.4 for the version-verified runtime-lifetime repair; other versions fail explicitly
- Same-owner engines share the runtime; owning worker threads are supported, cross-owner use and unverifiable external initialization fail safely
- Non-Taichi backends are unaffected; broader Taichi versions require explicit lifecycle matrix validation

## [4.3.0] - 2026-10-07

- Add experimental `fibernet.sim.fracture` Config/Solver/Result API and dedicated material-complete JSON CLI
- Preserve frozen linear Timoshenko, sparse equilibrium and near-tie removal kernels with source-hash provenance
- Add explicit units/grips, strict geometry/material validation, pre-removal event traces, null free-fragment poses and hash-bound resumable equilibrated checkpoints
- Add analytical/synthetic regression tests and a runnable public example; retain Python >=3.9 and old `simulate` semantics
- Add optional `fracture` dependencies (psutil, threadpoolctl); do not bundle LAMMPS or private research inputs/results
- Replace hard-coded 4.2.0 PyPI CI check with an explicit, version-parameterized post-publication verification workflow
- Scope: uncalibrated small-displacement static software; no automatic contact, finite-separation proof or fracture-toughness claim

## [4.1.4] - 2026-07-23

### Changed
- Rename `BeamFrameFEM_v6` → `BeamFrameFEM` (public API alias; `BeamFrameFEM_v6` still available for backward compatibility)
- Split Simulation section into Mass-Spring and FEM subsections with comparison table (physics, joints, radius effect, speed, use cases)
- Reorder showcase images: generation → mass-spring → trajectory → FEM → ML → RL
- Remove Performance section from README

### Added
- `BeamFrameFEM` lazy import in `fibernet.ml` (importable as `from fibernet.ml import BeamFrameFEM`)
- FEM API section with linear/nonlinear solver explanation
- Mass-Spring vs FEM comparison table in both README.md and README_CN.md

## [4.1.3] - 2026-07-23

### Documentation
- Bilingual README overhaul: added dedicated Beam Frame FEM section with showcase images, API examples, and verification results
- README.md and README_CN.md updated to v4.1.2 feature set (26 unit types, dual simulation, FEM physics model)
- Added FEM showcase images (dark + light themes) to `docs/images/`

### Improved
- Reorganized root-level files: community health files (CONTRIBUTING, SECURITY, CODE_OF_CONDUCT) moved to `.github/`, ATTRIBUTIONS.md moved to `docs/`, utility scripts moved to `scripts/`
- Updated MANIFEST.in for new file locations

## [4.1.2] - 2026-07-23

### Fixed
- **Critical**: `graph_to_fem_input()` now correctly extracts per-edge radius from StructureGraph
  - Root cause: iterating `graph.edges` (Dict) gave keys (ints) instead of SEdge values
  - FEM results now properly reflect fiber diameter changes (welded joint physics)
- `to_sim_result()` radius access fixed for energy calculation

### Improved
- FEM showcase: restructured layout (5 rows) fixing middle-row panel overflow
- Dark theme: increased edge linewidth (0.6→2.0), switched to brighter colormaps (magma/RdYlBu)
- Radius variation row now shows physical stress dependence on fiber diameter

## [4.1.1] - 2026-07-23

### Added
- `BeamFrameFEM_v6.graph_to_fem_input()`: StructureGraph to FEM input conversion
- `BeamFrameFEM_v6.stretch_test()`: One-liner uniaxial FEM stretch test
- `BeamFrameFEM_v6.to_sim_result()`: Convert FEM dict to SimResult
- `render_fem_stress()`: FEM stress visualization (dark/light themes)

### Fixed
- solve_2d and solve_3d: Invalid node index now raises clear ValueError
- solve_3d: Now returns reactions, edge_forces, K matrix (matching solve_2d)

### API Improvement
- Basic FEM analysis: ~10 lines reduced to 3 lines

## [4.1.0] - 2026-07-23

### Added
- **BeamFrameFEM_v6**: Production-grade beam frame finite element method
  - `solve_2d()`: Linear 2D beam frame analysis with axial + bending + shear
  - `solve_2d_nonlinear()`: Geometrically nonlinear solver (co-rotational incremental)
  - `solve_3d()`: 3D beam frame analysis
  - Full stress decomposition: axial, bending, total stresses per element
  - Reaction force computation at fixed boundaries
  - Moment distribution along beams
  - Validated against analytical cantilever, displacement BC, and nonlinear benchmarks

- **Large Deformation Test Suite**: Comprehensive FEM validation framework
  - 152 simulations across 14 structure types (8 2D + 6 3D)
  - 4 fiber radii (0.02, 0.05, 0.10, 0.20)
  - Stretch targets: 2.0x, 1.5x, 0.7x, 0.5x
  - Deformation propagation analysis (boundary vs interior displacement)
  - Bending vs axial dominance quantification
  - Checkpoint/resume support for long-running tests
  - Key finding: 100% FULL deformation propagation, all structures BENDING-dominated

- **14 3D unit types** (up from initial set):
  `bcc`, `chiral_3d`, `cubic`, `diamond_3d`, `fcc`, `gyroid`, `hcp`, `iwp`,
  `lidinoid`, `neovius`, `octet`, `reentrant_3d`, `schwarz_d`, `schwarz_p`

- **12 2D unit types**: `chiral`, `cross`, `diamond`, `hexagon`, `honeycomb`,
  `kagome`, `missing_rib`, `reentrant`, `square`, `star`, `triangle`, `voronoi`

### Fixed
- `easy.py`: `simulate()` default mode changed from `"tension"` (invalid) to `"stretch"` (correct)
- `easy.py`: Docstring examples updated to match actual API

### Changed
- Version bumped to 4.1.0 (minor release: new FEM module + 3D structures)

## [4.0.5] - 2026-07-17

### Fixed
- Vectorized `compute_detailed()` edge length computation (same pattern as trajectory save)

### Changed
- `dynamics()` now supports `num_steps=0` for kernel warmup (field allocation + kernel compilation without simulation)
- Notebook (Cell 19) updated: kernel warmup added, JSON save restored with tqdm progress

## [4.0.4] - 2026-07-17

### Fixed
- **Critical: Progressive slowdown during batch simulation (kernel recompilation)**
  - Moved `@ti.kernel def substep()` out of `dynamics()` method body
  - Kernel now compiled once per `(dim, num_nodes, num_edges)` and cached alongside fields
  - Before: Each `dynamics()` call recompiled the kernel → Taichi LLVM accumulated modules → progressive slowdown
  - After: Kernel cached → constant per-structure time across hundreds of calls
  - Test: 50 structures, first-10 avg = 6.60s, last-10 avg = 7.09s (ratio 1.07x — no slowdown)

### Technical Details
- File: `fibernet/sim/accelerated.py`
- Change: Kernel definition moved inside the `_field_cache` allocation block, stored as `cached['substep']`
- Impact: Eliminates ~0.5-1s kernel compilation overhead per call after the first
- Combined with 4.0.2 (vectorized save) and 4.0.3 (field cache): total ~16x speedup from original

## [4.0.3] - 2026-07-17

### Fixed
- **Critical: Taichi SNode exhaustion causing simulation hang at ~128 structures**
  - Added `_field_cache` to `TaichiEngine` class
  - Reuses Taichi fields across calls with same `(dim, num_nodes, num_edges)`
  - Before: Each `dynamics()` call allocated 14 Taichi fields → SNode limit (~1024) hit at ~128 calls → process hangs indefinitely
  - After: Fields cached and reused → tested 150+ structures without hang
  - Memory usage reduced significantly (no field accumulation)

### Technical Details
- File: `fibernet/sim/accelerated.py`
- Change: Added class-level `_field_cache` dict keyed by `(dim, num_nodes, num_edges)`
- Impact: Fixes critical hang bug, improves memory efficiency
- Test: Successfully ran 150 structures sequentially (previously hung at #128)

## [4.0.2] - 2026-07-16

### Performance
- **16x speedup** in simulation trajectory saving
  - Vectorized edge length computation in `dynamics()` method
  - Replaced Python list comprehension with NumPy vectorized operation
  - Before: ~93s per structure (30000 steps, save_interval=500)
  - After: ~27s per structure with same parameters
  - With recommended parameters (8000 steps): ~5.8s per structure

### Fixed
- Simulation appearing to "hang" with many structures
  - Root cause: excessive overhead in trajectory save loop
  - Each save took ~1.17s due to Python loop over all edges
  - Now <1ms per save with vectorized computation

### Technical Details
- File: `fibernet/sim/accelerated.py`
- Change: `np.array([np.linalg.norm(...) for e in range(n)])` → `np.linalg.norm(..., axis=1)`
- Impact: Pure performance optimization, no API or numerical changes
- All 118 existing tests pass

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.18.0] - 2026-07-05

### Added
- **Mesh export module** (`fibernet/io/mesh_export.py`)
  - Export to STL (ASCII and binary)
  - Export to Wavefront OBJ
  - Export to Stanford PLY
  - Cylindrical mesh generation for fibers
  - Configurable polygon approximation (n_sides)

### Tests
- 9 new tests in `tests/test_mesh_export.py`
- Total: 752 passing, 6 skipped

## [1.17.0] - 2026-07-05

### Added
- **Network comparison module** (`fibernet/analysis/comparison.py`)
  - `NetworkFingerprint`: structural fingerprint computation
  - `NetworkComparator`: pairwise distances, clustering, similarity search
  - `compare_networks()`: compare multiple networks
  - `network_similarity()`: pairwise similarity score
- Example 14: advanced structural analysis workflow

### Tests
- 14 new tests in `tests/test_comparison.py`
- Total: 743 passing, 6 skipped

## [1.16.0] - 2026-07-05

### Added
- **Homogenization module** (`fibernet/analysis/homogenization.py`)
  - `EffectiveElasticProperties`: E, nu, G computation (2D/3D)
  - `EffectiveThermalProperties`: thermal conductivity, CTE
  - `EffectiveElectricalProperties`: electrical conductivity
  - `compute_effective_properties()`: comprehensive analysis

### Tests
- 13 new tests in `tests/test_homogenization.py`
- Total: 729 passing, 6 skipped

## [1.15.0] - 2026-07-05

### Added
- **Spatial statistics module** (`fibernet/analysis/spatial.py`)
  - `SpatialStatistics`: Ripley's K, pair correlation, nearest neighbor
  - `OrientationAnalysis`: nematic order, orientation histograms
  - `LengthAnalysis`: length distributions, statistics, fitting
  - `ConnectivityAnalysis`: degree distribution, mean connectivity
  - `AnisotropyAnalysis`: fabric tensor, anisotropy index
  - `compute_spatial_statistics()`: comprehensive analysis

### Tests
- 22 new tests in `tests/test_advanced_statistics.py`
- Total: 716 passing, 6 skipped

## [1.14.0] - 2026-07-05

### Added
- **Material database** (`fibernet/materials.py`)
  - 29 pre-defined materials (polymers, metals, ceramics, biological, carbon)
  - `get_material()`: quick material lookup
  - `list_materials()`: list all available materials
  - `compare_materials()`: material selection tool
  - `m()`: shortcut for get_material
- **Unit conversion utilities** (`fibernet/units.py`)
  - Length: m, mm, um, nm, cm, km, in, ft
  - Force: N, kN, mN, µN, nN, lbf, dyne
  - Pressure: Pa, kPa, MPa, GPa, TPa, bar, atm, psi, ksi
  - Temperature: K, C, F, R
  - Energy: J, kJ, mJ, cal, kcal, eV, BTU, kWh

### Tests
- 33 new tests in `tests/test_materials.py` and `tests/test_units.py`
- Total: 694 passing, 6 skipped

## [1.13.0] - 2026-07-05

### Added
- **Fractal network generators** (`fibernet/gen/fractal.py`)
  - Sierpinski triangle
  - Koch curve
  - Fractal tree
  - Hilbert curve
- **Gradient network generators** (`fibernet/gen/gradient.py`)
  - Density gradient (linear, exponential, sinusoidal)
  - Property gradient (material properties varying spatially)
  - Multi-zone networks (custom regions with different properties)
- Example 13: publication-ready research workflow

### Tests
- 29 new tests in `tests/test_fractal.py` and `tests/test_gradient.py`
- Total: 687 passing, 6 skipped

## [1.12.0] - 2026-07-04

### Added
- Network topology analysis module
- Comprehensive topology metrics

### Tests
- Total: 658 passing

## [1.11.0] - 2026-07-04

### Added
- Visualization module (2D/3D plotting)
- Design of Experiments (DOE) module
  - Grid search
  - Latin hypercube sampling
  - Random sampling
  - Sensitivity analysis

### Tests
- Total: 635 passing

## [1.10.0] - 2026-07-04

### Added
- Fatigue analysis module
- Creep analysis module
- Diffusion/transport module

### Tests
- Total: 607 passing

## [1.9.0] - 2026-07-03

### Added
- Benchmark suite for performance testing
- Enhanced multiscale testing

### Tests
- Total: 585 passing

## [1.8.0] - 2026-07-03

### Added
- Electromagnetic analysis
- Molecular dynamics integration
- Open-source tool integrations
- Research case study examples

### Tests
- Total: 575 passing

## [1.7.0] - 2026-07-02

### Added
- Graph neural network (GNN) module
- Permeability analysis
- Uncertainty quantification (UQ)
- Coefficient of thermal expansion (CTE)

### Tests
- Total: 544 passing

## [1.6.0] - 2026-07-02

### Added
- Incremental FEM solver
- Buckling analysis module

### Tests
- Total: 477 passing

## [1.5.0] - 2026-07-01

### Added
- Nonlinear mechanics module
- Damage mechanics
- Viscoelasticity

### Tests
- Total: 448 passing

## [1.4.0] - 2026-07-01

### Added
- Periodic boundary conditions (PBC)
- Transforms module
- Advanced generators (chiral, woven, hierarchical)

### Tests
- Total: 410 passing

## [1.3.0] - 2026-06-30

### Added
- Machine learning module
  - Property prediction
  - Feature engineering
- Percolation analysis
- Integration tests

### Tests
- Total: 370 passing

## [1.2.0] - 2026-06-30

### Added
- Taichi-accelerated FEM solver
- I/O modules (VTK, LAMMPS, GMSH, PDB, XYZ)
- Pandas integration

### Tests
- Total: 320 passing

## [1.1.0] - 2026-06-29

### Added
- Simulation modules (thermal, fracture, etc.)
- Core data structures
- Basic generators

### Tests
- Total: 250 passing

## [1.0.0] - 2026-06-28

### Added
- Initial release
- Core fiber network data structures
- Basic random network generators
- Simple FEM solver
- Sphinx documentation framework
- GitHub Actions CI/CD
- pyproject.toml for pip installation

### Tests
- Total: 180 passing
