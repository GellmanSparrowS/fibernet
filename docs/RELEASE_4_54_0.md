# FiberNet 4.54.0

- **Regional conductivity.** With `--dc --materials soft-left`, set `--conductivity 1=500 --conductivity 2=1000` in S/m. The unloaded and loaded solves use the same table.
- **View electrical contributions.** Export with `--dc --attribute-dc --fields result.zip`. Open `deformed-solid.vtu` with `--coordinates deformed` to see the loaded shape and each cell's signed contribution in watts.

[Run the example](TET4_OPEN_STOKES.md#fused-round-fiber-scaffold) · [Open the viewer](TET4_BROWSER_VIEWER.md)
