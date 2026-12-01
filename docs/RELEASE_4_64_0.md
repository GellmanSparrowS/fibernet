# FiberNet 4.64.0

The [fiber–sphere solver](FIBER_ADHESION.md#different-coatings-on-one-network)
reports the signed gap to fibers with positive adhesion work. Checked contact
quadrature now handles mixed coatings and falls back to reference evaluation
outside its guarded domain. Reference quadrature remains the default.

```sh
python -m fibernet.examples.fiber_strand_web --output strand-radial --coating radial-matched --contact-integration checked_gauss
```

Use `spiral-matched` or `uniform-low` with the same solver settings to
compare coating placement at equal nominal work in the synthetic orb web.
