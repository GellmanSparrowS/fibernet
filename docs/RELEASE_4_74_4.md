# FiberNet 4.74.4

Run the four-terminal voltage example without cloning the repository:

```sh
python -m pip install "fibernet==4.74.4"
python -m fibernet.examples.tet4_four_terminal_mechanoelectric
```

The default case uses 1,056 tetrahedra on a fused synthetic network. It measures the change in sense voltage under a prescribed grip displacement. For a finer mesh, install `fibernet[solid-iterative]` and use `--refinement 2`.

The [four-terminal guide](TET4_DC_JOULE.md#read-a-four-terminal-voltage-under-load) shows how to match displacement rows to mesh node IDs and convert units.
