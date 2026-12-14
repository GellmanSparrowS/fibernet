# Axial energy proof

This optional developer project proves one result in exact real arithmetic: removing axial modes with nonnegative stiffness cannot increase the quadratic elastic energy **at the same trial displacement**. Use it as a reference for a fixed-geometry, small-strain axial network at unchanged retained stiffness, not as a solver. It does not predict rupture, contact, or how individual displacements change. A fixed-force equilibrium can have greater strain energy after removal. This theorem does not certify a floating-point sum.

For a straight bar of length `L > 0`, cross-section `A`, and Young’s modulus `E`, the Lean inputs are `EA/L` and the projected relative displacement `Δu`. FiberNet’s reference axial row returns `Δu/L` and uses the section metric `A L`, so multiplying their squared strain term by `E` gives the same quadratic form. Strain energy is half that form. The Python test checks the existing planar frame’s **axial contribution only**, not its bending terms.

With the official Lean toolchain manager installed, run from this directory:

```sh
lake exe cache get Mathlib/Data/Real/Basic.lean Mathlib/Algebra/BigOperators/Group/List.lean
lake build
```

The compiler prints the proof’s axiom dependencies. The project has no effect on installing or running FiberNet. Its numerical checks run from the repository root with `python -m pytest tests/test_axial_energy_formal_reference.py`.
