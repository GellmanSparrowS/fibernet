# FiberNet 4.90.0

## Larger 3D solid vibration models

`fibernet.sim.tet4_modal.solve_modal_tet4` now accepts `solver="amg-cg"`
with the existing `solid-iterative` extra. The banded default and result
format are unchanged.

```bash
python -m pip install "fibernet[solid-iterative]==4.90.0"
```

Pass the same restrained Tet4 solid and density table to the
[modal solver](TET4_MODAL.md), adding `solver="amg-cg"`. The option accepts
one face-connected solid with up to 8,000 nodes and 30,000 tetrahedra.
It was verified on a 28,512-tetrahedron scaffold with 24 modes. It can
use less peak memory, but may take longer than a direct solve.

## Source benchmark

The [terminal-readout benchmark](../benchmarks/tet4_mechanoelectric_readout.py)
compares full-face and localized electrode pairs for two different loads on
the same 3D scaffold. It uses the existing mechanics and DC APIs.
