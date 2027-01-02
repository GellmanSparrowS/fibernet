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

The default direct implementation accepts 2500 edges/nodes, initial straight circular sections, isotropic material and the declared slenderness/conditioning domain. Explicitly subdivide curved members with an appropriate geometry model before use. This method is linear beam homogenization, not finite-strain, fracture, contact, or statistical RVE convergence.


### Large linear periodic cells

Install `fibernet[solid-iterative]` and pass `solver="amg-cg"` to the same
mechanical homogenization function. The optional path admits up to 120,000 nodes
and 1,000,000 circular straight beams in a single, fully winding connected cell.
It uses packed numerical member storage and batched assembly on large cells,
reuses the original beam compatibility operator, and checks equilibrium
and all six strain-energy directions with a separate equilibrated dual
construction. Unresolved weak directions, extreme material/length contrast,
and non-convergence reject rather than return a tensor.

The iterative result has no direct factor condition estimate or associated
roundoff indicator; these fields are None, with numerical primal/dual energy
and iteration diagnostics instead. These are not rigorous error intervals
or pointwise displacement certificates. Thermal and time-dependent models
continue to use the direct path.

`python examples/large_periodic_frame_homogenization.py --side 18` runs a
synthetic heterogeneous skew-cell example with about 30,000 fibers.
Use `--side 48 --diagonal-fraction 1` for 995,328 fibers (requires substantial
RAM and computation time). Resource limits are not a convergence or memory
guarantee.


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

The mechanical result's `fluctuation_node_ids` identifies rows in
`translation_fluctuation_m` and `rotation_fluctuation_rad` (nodes × 3 × 6).
These are derivatives per unit engineering macrostrain, not total displacement.
Add affine cell motion and use the original edge image shifts. Winding
components use a fixed translation gauge; rank-one components also fix a rotation.

In thermal mode, `constrained_translation_fluctuation_m_per_K` and
`constrained_rotation_fluctuation_rad_per_K` use the same rows and gauge at
zero imposed macrostrain. The corresponding `stress_free_...` fields give
the relaxed response when full stiffness rank is resolved; otherwise they are
None. The free fields are computed relative to the centered thermal expansion
to preserve small heterogeneous responses. Nonwinding components are omitted
from these fields, but their internal mismatch energy remains accounted for.

## Quasistatic harmonic viscoelasticity

Use the same periodic graph, shifts, welded circular beam geometry and an
explicit, common real Poisson ratio. The frequency-domain owner applies
the complex Young-modulus factor to axial, bending and torsional
stiffness alike; it does not model separately relaxing shear/bulk
moduli or inertial waves.

```python
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from fibernet.sim.homogenization import homogenize_periodic_viscoelastic_frame

law = LinearViscoelasticMaterial(2e6, ((8e6, 0.1),))  # Pa, s
harmonic = homogenize_periodic_viscoelastic_frame(
    graph, cell, image_shift, length_unit="m",
    viscoelastic_material=law, angular_frequency_rad_per_s=2.0,
    poissons_ratio=0.3,
)
C_storage = harmonic.storage_stiffness_Pa
C_loss = harmonic.loss_stiffness_Pa
```

Alternatively pass a complete stable edge-ID material map in
`viscoelastic_material`. The six engineering-Voigt directions and units
are unchanged. For strain phasor e, stress is C*e; cycle dissipation
density is π eᴴ C_loss e (exp(+iωt) convention).
The complex tensor is symmetric, not Hermitian. Nonwinding components
have zero effective response, and their material values do not affect
the winding contrast gate. A uniform law scales the full static tensor.
Storage must be 1e3–1e13 Pa, loss 0–1e13 Pa (a nonzero loss must be at
least 1e-12 times storage); winding modulus scale contrast ≤1e6.
Zero frequency is admitted only with positive resolved storage.
Unresolved stiffness directions, nonfinite/ill-conditioned response,
and failed force, moment or energy consistency checks reject rather
than regularize. Reported indicators are numerical diagnostics, not
rigorous error certificates. This is a linear small-strain harmonic
model, not a time-integration, nonlinear or thermally coupled solver.

## Step-strain relaxation

For time histories, use the bounded `homogenize_periodic_relaxation_frame`:
it evaluates effective stiffness after an infinitesimal engineering strain
step. Its output is a relaxation tensor at each supplied time, not a
general load-history integrator.

```python
from fibernet.sim.homogenization import homogenize_periodic_relaxation_frame

relaxation = homogenize_periodic_relaxation_frame(
    graph, cell, image_shift, length_unit="m",
    viscoelastic_material=law, times_s=[0.0, 0.1, 1.0, 10.0],
    poissons_ratio=0.3,
)
C_t = relaxation.relaxation_stiffness_Pa  # time × 6 × 6
```

Use the same material mapping and common real Poisson ratio as the
harmonic solver. The time-domain reference admits an elastic law or
multiple Maxwell branches with positive equilibrium spring; parallel
dashpots are not supported. The branch count enters the dense-state
budget as six coordinates per branch on winding members. The instantaneous and
equilibrium stiffness tensors are returned separately. At t=0 the
sample is exactly the returned instantaneous tensor. Nonwinding
components contribute zero. Times are strictly increasing (no duplicates),
1–128 samples in 0–1e12 s. The source graph has at most 256 nodes and
256 edges; compatibility and active winding branch state matrices are
bounded to 1536 rows and columns (about 19 MB per full float64 matrix,
several such matrices during eigensolve/QR). For example, 108 edges
with two branches each use 1296 states, and with three branches exceed
this bounded reference. Nonwinding states do not enter the cap. Modulus endpoints are 1e3–1e13 Pa, relaxed fraction
≥1e-4, nonzero branch fraction ≥1e-8, branch time 1e-9–1e9 s, winding
modulus contrast ≤1e6. Unresolved projection, state conditioning or
energy consistency reject. An active local branch can be invisible in the
effective tensor (for example a free pendant attached to an elastic winding
backbone); the reference rejects a decrement at its resolution indicator
rather than clamping a weak or unresolved branch to zero. These are bounded
numerical checks, not certified error intervals. Internal relaxation modes are not exposed
as fitted material parameters.

## Step-stress creep

Use `homogenize_periodic_creep_frame` for an infinitesimal, constant
macroscopic stress step, not the inverse of the time-sampled relaxation
tensor. Supply a six-component world stress in Pa (physical shear stress,
engineering shear strain). The result reports strain at each sample and
instantaneous, equilibrium and sampled compliance (Pa⁻¹).

```python
from fibernet.sim.homogenization import homogenize_periodic_creep_frame

creep = homogenize_periodic_creep_frame(
    graph, cell, image_shift, length_unit="m",
    viscoelastic_material=law, times_s=[0.0, 0.1, 1.0, 10.0],
    stress_Pa=[1.0, 0.0, 0.0, 0.0, 0.0],
)
strain = creep.strain
```

The same material, units, source graph and active state limits apply.
The response is linear; the caller chooses a sufficiently small stress.
For a rank-deficient cell, only the returned `admissible_stress_projector`
defines the resolved stress domain. An incompatible stress (relative
membership residual greater than 1e-10) rejects instead of being projected.
Nonzero applied stress must survive conversion to normal binary64 values,
and the overall strain and positive quadratic response must remain normal and finite.
The strain is the orthogonal minimum-norm representative; null compliance
directions do not mean infinitely stiff physical modes. Uncertain stress
rank or inconsistent endpoint support rejects. Equilibrium, reciprocity,
passive retardation and energy consistency are checked numerically, not
certified. The result does not describe general loading histories, inertia,
large strains, damage or contact.

### Prescribed small-strain histories

`homogenize_periodic_frame_history` integrates passive Maxwell spectra under
prescribed engineering-Voigt strains and times in seconds. Supply one
`LinearViscoelasticMaterial` or a complete stable edge-ID mapping.
`PeriodicFrameHistoryCase` and `homogenize_periodic_frame_history_cases` reuse
one elastic reference for 2–4 independent histories with unchanged per-edge
instantaneous spring moduli. Outputs include stress (Pa), stored energy,
physical dissipation and work (J), equilibrium and final ID-aligned fluctuations.
Small-strain welded full-winding circular cells, optional `solid-iterative`,
no inertia, finite rotation or contact. The local ramp is analytic; refine
the time grid for global path accuracy. Owned graph limits: 282,000 edges,
48,000 nodes, plus branch-state and edge-step budgets.

### Geometrically exact section histories

The same history entry point accepts the explicit compatible nonlinear
choice:

```python
result = homogenize_periodic_frame_history(
    graph, cell, image_shift, length_unit="m",
    times_s=times, macro_strain_history=strains,
    viscoelastic_material=materials,
    kinematics="geometrically_exact", beam_model="timoshenko",
    subdivisions=4,
)
```

For either linear or geometrically exact kinematics, pass `reduced_times_s` as
one vector or a complete mapping from stable physical edge IDs to vectors when using a prescribed spatial reduced-time field.
Each vector is in seconds, starts at zero, and increases at the physical
history endpoints. For example, with user-computed temperature shift
histories `clock_by_edge`:

```python
result = homogenize_periodic_frame_history(
    graph, cell, image_shift, length_unit="m",
    times_s=times, macro_strain_history=strains,
    viscoelastic_material=materials,
    kinematics="geometrically_exact", beam_model="timoshenko",
    subdivisions=2, reduced_times_s=clock_by_edge,
)
```

The material ramp uses the local reduced-time interval, with generalized
strain linear in reduced time within each interval. Macro work and result
times retain the physical endpoint grid. The caller supplies any temperature
field, shift-factor model, and integration of its clock; no temperature law
or heat/electrical feedback is inferred. At most 4096 distinct clock vectors
and 4096 material-clock families are accepted; equal vectors are shared
exactly, not approximated. `reduced_time_family_count` is `None` when the
option is omitted. Checkpoint identity binds clock assignments and values;
changes require a new checkpoint (geometrically exact only). Independent
linear PeriodicFrameHistoryCase objects may each carry reduced_times_s;
they share the instantaneous elastic reference, not clock or branch states.
Use time and spatial refinement to verify
the local and macroscopic observables.

The section Maxwell law remains passive; the nodal rotations and strain
kinematics are nonlinear. Stress is conjugate to the prescribed symmetric
displacement gradient, not Cauchy stress. Refine both spatial subdivisions
and time steps for the observable of interest. An explicit subdivision
count (1–8), the compatible PyTorch/solid-iterative providers and circular
welded full-winding graph are required. Optional `checkpoint_dir` resumes
checked endpoints. Checkpoints are local recovery records, not authenticated
archives; prefix balance and latest physical endpoint are checked without
re-running the entire constitutive history. The multi-case helper remains
small-strain only. A resolved nonpositive tangent is rejected. Smaller
compatible tangents receive a numerical full-spectrum check; eligible
rod interiors can be eliminated by a bounded conditional stored-tangent
Schur/shifted-Cholesky certificate with explicit factor residual bounds.
This is conditional on standard binary64 matrix arithmetic and is not
a certificate of the exact continuum tangent. Other large cells are screened for
negative curvature only and report unresolved stability per increment. An equilibrium result with unresolved stability is not a
certificate of a stable quasi-static branch.

The harmonic API retains its direct small-cell route. Larger connected
full-winding circular cells (≤48,000 edges, ≤8,000 nodes) select bounded
GMRES with the optional `solid-iterative` provider. The complex inverse
norm estimate is not a certified error bound; every linear solve and
physical tensor direction is checked. The default and smaller direct
partial-winding path remain unchanged.
