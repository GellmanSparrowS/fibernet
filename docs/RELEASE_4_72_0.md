# FiberNet 4.72.0

- [Beam fracture](FRACTURE_METHODS.md) reuses reference operators within a run. In a one-thread Linux test on a 604-member 3D fixture, the first six epochs took a median 1.57 s instead of 5.04 s with byte-identical result payloads. Resuming a checkpoint rebuilds the cache.
- [Tet4 surface traction](TET4_TRACTION.md) maps up to 60,000 nodes, 200,000 cells and 32,000 selected exterior triangles. The elasticity solver limits are unchanged.
- [Fused round-fiber example](TET4_OPEN_STOKES.md) accepts `--surface-force-n` to compare pore flow and optional solid DC after the same deformation. The translating-grip default is unchanged.
