# Round fibers with fused junctions: a three-dimensional load-to-resistance example

Build three longitudinal fibers with four transverse crosslinks and one oblique
crosslink in Gmsh/OCCT. Fuse these into one connected solid, then partition the
solid at its midpoint into two conformal material volumes. The three round disks
on each end form the fixed and displaced grips. The synthetic specimen is not a
fit to experimental data.

The example uses the same stable-ID Tet4 bundle as the existing tagged-grip
workflow. It solves small-strain elasticity at 1.5 µm grip displacement and
recomputes DC under ±1.5 µm in transformed geometries. The two Young moduli
are fixed at 1 and 2 GPa (ν=0.3). Compare uniform (1,1), contrast (1,0.4), and
flipped contrast (0.4,1) S/m for the same structural solution. No intrinsic
piezoresistivity or feedback is included.

## Run from an installed FiberNet package

Use Python 3.12 and install the existing iterative mechanics extra plus the
standalone optional mesher. On Linux the Gmsh wheel also needs a system libGLU
runtime (for example, the Ubuntu package `libglu1-mesa`). The output folder must
not already exist.

```sh
python -m pip install "fibernet[solid-iterative]==4.35.0" "gmsh==4.13.1" "meshio==5.3.5"
python -m fibernet.examples.tet4_round_multipath --output round-demo --tier reference --write-vtu
```

To inspect this result in a browser, install the optional viewer and open a
reference cut at 0.2605 mm:

```sh
python -m pip install "fibernet[browser-viz]==4.35.0"
python -m fibernet.viz.tet4_browser round-demo/deformation.vtu --section-z-mm 0.2605 --scale 20
```

Open `http://127.0.0.1:8765`. A display scale of 20 exaggerates deformation
without changing the simulation. The `round-mechanoelectric.json` output records
actual forces, resistances, and the mesh-volume and resistance-derivative checks.

## Read the comparison

The independent straight-rod control already predicts **1.75×** for the
resistance contrast, and **4/3** for the change in force-normalized resistance
sensitivity if the conductivities are exchanged at fixed moduli. Similar
ratios on the fused network do not establish a new crosslink mechanism. Use
the finer tier for discretization comparisons, and do not interpret a solid
volume estimate as a resistance error bound. On this synthetic geometry,
linear meshes give approximately 4,725, 21,123 and 52,826 cells for the quick,
reference and finer tiers in the exercised Linux setup; exact element counts
need not be stable across platforms.

### Prescribe how conductivity changes with the grip stroke

```sh
python -m fibernet.examples.tet4_round_multipath --output material-path \
  --log-conductivity-rate 7=-0.0013 --log-conductivity-rate 19=0.00043
```

Both rates describe the change of log conductivity per unit of grip-stroke
fraction, with 1 at the full 1.5 µm stroke. Supply both rates in
[-0.1, 0.1]. The contrast case starts from 1 and 0.4 S/m and reports the
shape-only, material-only and joint resistance changes. Use rates calibrated
for your own material; the numbers above are illustrative, not a local
piezoresistive law.

### Read two sense paths in the fused network

Use FiberNet 4.78.0 in place of the install pin above, then generate
`round-demo`. Use one cap pair as the drive and leave the other four caps as separate equipotential sense
pads, each with zero net current. Read each pair's pull-minus-hold voltage.
This reuses the saved displacement when exchanging the fixed conductivities
of the two material regions.

```python
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from fibernet.io.tet4_meshio import read_tet4_vtu_bundle
from fibernet.sim.tet4_dc import solve_terminal_dc_tet4_cases

root = Path("round-demo")
mesh = read_tet4_vtu_bundle(root / "tagged-solid.zip")
grips = json.loads((root / "grips.json").read_text())
with np.load(root / "nodal-fields.npz", allow_pickle=False) as f:
    np.testing.assert_array_equal(mesh.node_ids, f["node_ids"])
    loaded = replace(mesh, points=mesh.points + 1000 * f["displacement_m"])

# The three disk centers in the example's y–z plane, in mm.
centers = np.array([[.23, .26], [.80, .26], [.23, .80]])
sides = []
for key, x in (("pull_ids", 3.), ("hold_ids", 0.)):
    ids = np.array(grips[key], dtype=np.uint64)
    cap = np.isin(mesh.node_ids, ids)
    assert cap.sum() == len(ids)
    np.testing.assert_allclose(mesh.points[cap, 0], x, atol=1e-8, rtol=0)
    distance = np.linalg.norm(mesh.points[cap, None, 1:] - centers, axis=2)
    assert np.all((distance <= .1100001).sum(axis=1) == 1)
    group = distance.argmin(axis=1)
    sides.append(tuple(tuple(map(int, mesh.node_ids[cap][group == j])) for j in range(3)))
pads = tuple(side for pair in zip(*sides) for side in pair)

current = 10e-6
patterns = ((current, -current, 0, 0, 0, 0),
            (0, 0, current, -current, 0, 0),
            (0, 0, 0, 0, current, -current))

def sense_voltages(b, sigma):
    result = solve_terminal_dc_tet4_cases(
        b, conductivity_S_per_m_by_material=sigma, electrode_node_ids=pads,
        current_cases_A=patterns,
    )
    v = np.stack([r.terminal_voltage_V for r in result])
    pair_voltage = v[:, ::2] - v[:, 1::2]
    np.testing.assert_allclose(pair_voltage, pair_voltage.T, rtol=1e-8)
    return pair_voltage[0, 1:]  # Drive A, read B and C.

for name, sigma in (("original", {7: 1., 19: .4}), ("swapped", {7: .4, 19: 1.})):
    change = sense_voltages(loaded, sigma) - sense_voltages(mesh, sigma)
    print(name, np.round(1e6 * change, 2), "µV")
```

With the reference mesh, the load-induced changes go from roughly
`[147, 149]` to `[236, 128]` µV. Each change uses its own unloaded
baseline. Both readings include the floating sense pads; this result is for
this geometry and pad placement, with no strain-dependent conductivity.
