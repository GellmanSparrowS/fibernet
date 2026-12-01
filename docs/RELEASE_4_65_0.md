# FiberNet 4.65.0

- [Fiber–sphere adhesion](FIBER_ADHESION.md): use `--record-cohesive-force` to
  save the signed net cohesive force in the orb-web trajectory. It excludes
  repulsive and viscous forces; the default output is unchanged.
- [Fused round-fiber scaffold](TET4_OPEN_STOKES.md#fused-round-fiber-scaffold):
  use `--grip-force-n -0.06` for matched small-strain compression while
  keeping the pore pressure drive unchanged. The model does not include
  buckling or new contacts.
