# FiberNet 4.91.0

Evaluate fixed-charge electrostatic loads on straight edges of a 3D `StructureGraph`. Use `PrescribedChargeSheet` for a finite charged rectangle, or `GroundedPlanarCollector` for an ideal grounded plane, optionally beneath a dielectric.

```bash
python -m pip install "fibernet==4.91.0"
python -m fibernet.examples.fixed_charge_beam
```

The example reuses the existing beam solver without changing its API. It compares static load snapshots, not deposition, charge transfer or adhesive contact.

[API and units](architecture/fixed-charge-electrostatic-loads.md)
