# Periodic thermoelastic representative-volume checks

Run from a source checkout with FiberNet installed:

```sh
python examples/thermoelastic_periodic_rve.py
# Longer comparison:
python examples/thermoelastic_periodic_rve.py --sizes 1 2 3 4 5 --realizations 8
```

The exact-repeat check preserves the same lifted rods and material labels as
the cell grows; strain–temperature energy per reference volume should not
change. The separate ensemble uses identical rod geometry and controlled
family-by-family material inventory, but compares ranked independent samples
with spatially correlated samples. The first is not strictly IID after rank
conditioning. The correlated field uses a wrapped Gaussian of width one tile
in each spatial axis before ranking. Excess agreement is for distinct periodic
+x neighbors within the same edge family, relative to a uniform fixed-count
placement without replacement.

The two arms have exactly the same material counts per family at each size.
The high-modulus fraction of total beam material volume is 50.000000% at n=2
and 50.198584% at n=3. Cross-size mean shifts can therefore include integer
rounding of the phase inventory as well as finite-size effects.

The worst relative directional energy difference is computed against a
positive-definite reference and is invariant under strain or temperature unit
scaling. Mechanical data uses the six engineering strain components;
coupled data also includes a prescribed uniform temperature change in K.
The example reports leave-one-out scatter separately from shifts in average
response between sizes. It does not choose an RVE size for other materials,
geometries, boundary conditions or target tolerances.

If the reference has an unresolved or zero-energy direction, the relative
joint metric stops. Compare energies on common energetic support and use an
absolute leakage check for zero-energy directions rather than adding a
small artificial denominator. For an exactly zero selected reference energy,
report an absolute energy difference against a physical scale, not a ratio.
The thermal response is thermoelastic expansion, not heat transport.
This is an ideal welded centerline beam model; accidental geometric crossings
are not fused solid junctions or contact constraints.
