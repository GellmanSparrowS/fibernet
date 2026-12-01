# FiberNet 4.63.0

The [fiber–sphere solver](FIBER_ADHESION.md#breakable-strands) supports
rupture at declared strand sites. Each half remains in contact detection
after separation, and strand and junction rupture are recorded separately.

```sh
python -m fibernet.examples.fiber_strand_web --output strand-web --coating uniform-high --contact-integration checked_gauss
```

This is a synthetic benchmark. Reference contact quadrature remains the default.
