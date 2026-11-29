# Inspect a Tet4 result in a browser

Use the optional browser viewer to check the exterior and a cut through an existing FiberNet Tet4 calculation. Click a face to trace it back to the original tetrahedron and material tag. The viewer reads a file; it does not run the solver or change your results.

```sh
python -m pip install "fibernet[browser-viz]==4.35.0"
python -m fibernet.viz.tet4_browser result/deformation.vtu --section-z-mm 0.087
```

Use CPython 3.12. From a matching source checkout, use `python -m pip install ".[browser-viz]"` instead. The optional wheel set targets Windows x64, Linux x64, and macOS on Intel and Apple Silicon.

Open `http://127.0.0.1:8765` in a WebGL-capable browser. The app listens only on that loopback address and does not require hosting, an account, or a graphics card on the Python side. If the port is already in use, choose `--port 8766`.

- **Exterior** shows the boundary of the volume mesh. **Material section** cuts all tetrahedra at the given z-height in the **undeformed** reference configuration, then displays the section displaced by the solved vector field. At scale 1 the displaced section need not lie on a plane. Use `--scale 0` to see the reference geometry; `--scale 10` exaggerates the motion for display.
- Colors identify material **tags**, not an interpolated material value, and remain consistent between the two views. The pick panel shows the original tetrahedron ID as exact decimal text and its displayed location in millimetres. Near a shared edge, pick inside a triangle to avoid ambiguous selection. Section heights that pass through a mesh vertex are rejected to avoid ambiguous coincident faces; move the cut slightly.
- Switch from **Material** to **x displacement** for a signed field in micrometres. Exterior and section share the same symmetric range. The pick panel gives the interpolated physical displacement vector; changing the display multiplier does not rescale these values. A zero x displacement is shown as a constant. Material tags and element IDs are still available when picking in either color mode.
- Use a trusted local, linear-tetrahedron FiberNet VTU with cell fields `cell_id` and `material_id` and nodal `displacement_m`. This viewer preserves nonnegative 64-bit source cell IDs and accepts up to eight nonnegative 32-bit material tags, a 64 MiB input file and 250,000 volume tetrahedra. These are viewer input limits, not guarantees of interactive performance on all devices or memory limits for decoding a compressed file.

For a trusted round-pore field ZIP, extract `deformed-solid.vtu` and pass
`--coordinates deformed` (available in the current source checkout). The file
already stores the deformed geometry. This option restores reference coordinates
for the section, so `--scale 1` shows the solved shape without applying the
displacement twice. Leave the default for files stored on reference coordinates.

When the file contains `geometry_power_change_W`, choose **Signed power
contribution** or pick a cell to read its value in watts. The exterior and
section share one scale. These are contributions to the change in terminal
power at fixed voltage, not changes in local Joule heating.
