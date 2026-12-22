# Free-lateral hyperelastic Tet4 benchmark

With FiberNet and optional NGSolve/Netgen installed, run from a source checkout:

```sh
python examples/hyperelastic_tet4_free_lateral.py
```

A homogeneous 3 mm prism has axial end displacement and no imposed lateral
strain. Symmetry planes restrain only the corresponding translations. The
example compares a scalar zero-lateral-traction solution against 6 and 48
tetrahedra, both in tension and compression. End reaction divided by original
area is nominal axial stress; energy is per original volume. The scalar
condensed tangent differentiates this free-lateral response, not a clamped
or multiaxial material test.

The high bulk-to-shear ratio comparison is **scalar only**: it does not run
a near-incompressible Tet4 solve or test volumetric locking. Gent's
constitutive lock is distinct from the numerical refusal of a coarse load
ramp. The synthetic tests contrast a converged refined ramp with a case whose
imposed lateral dimensions preclude an admissible Gent state.

The scalar calculation is an axial-bar benchmark, not a bending, buckling,
contact, or stability model.
