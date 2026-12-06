# FiberNet 4.79.0

The existing Tet4 terminal DC APIs now accept `solver="banded"`. The explicit option reuses one factorization for up to eight current patterns on a connected mesh with fixed conductivity and electrode pads. Conjugate gradients remain the default. The banded route rejects meshes that exceed its storage limit rather than silently selecting another solver.

See [Tet4 terminal DC](TET4_DC_JOULE.md) for model assumptions and usage.
