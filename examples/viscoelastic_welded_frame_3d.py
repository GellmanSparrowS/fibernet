"""Compare two relaxation-time layouts in a quasi-static 3-D welded frame.

Run from a source checkout: python examples/viscoelastic_welded_frame_3d.py
The example holds Poisson ratio fixed and uses small harmonic displacements.
It does not model inertia or resonance.
"""

from contextlib import redirect_stdout
import json
from math import fsum, pi
import sys

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

def run_example():
    """Return cycle losses for equal-volume layouts at two angular frequencies."""
    from fibernet import LinearViscoelasticMaterial, pattern_3d
    from fibernet.ml.beam_frame_fem import BeamFrameFEM

    modulus, nu = 1e9, 0.3
    graph = pattern_3d(unit="bcc", box=(0.004,) * 3, grid=(3,) * 3, radius=1e-4)
    frame = BeamFrameFEM(E=modulus, nu=nu)
    inputs = frame.graph_to_fem_input(graph, dim=3, pct=16.25 / 91)
    edges, pos, radii = (inputs[key] for key in ("edge_index", "node_pos", "radii"))
    vectors = pos[edges[1]] - pos[edges[0]]
    active = np.abs(vectors) > 1e-12
    axial = active.sum(axis=1) == 1
    groups = {label: np.flatnonzero(axial & active[:, axis])
              for axis, label in enumerate(("x_axis", "y_axis"))}
    volumes = pi * np.asarray(radii)**2 * np.linalg.norm(vectors, axis=1)
    volume = {name: fsum(volumes[rows]) for name, rows in groups.items()}
    np.testing.assert_allclose(volume["x_axis"], volume["y_axis"], rtol=1e-12, atol=0)

    length = float(np.ptp(pos[:, 0]))
    n_dof = 6 * len(pos)
    # Use a common length scale to express rotational unknowns as lengths.
    scale = diags(np.tile([1.0] * 3 + [1.0 / length] * 3, len(pos)), format="csr")

    def stiffness(rows):
        # Reuse the same physical stiffness as the linear 3-D frame solver.
        real = frame._assemble_3d_physical_stiffness(edges, pos, radii, None, rows, n_dof)
        return (scale @ real @ scale).tocsr()

    reference = stiffness(range(len(vectors)))
    left = np.flatnonzero(pos[:, 0] == pos[:, 0].min())
    right = np.flatnonzero(pos[:, 0] == pos[:, 0].max())
    held = (6 * np.r_[left, right][:, None] + np.arange(6)).ravel()
    free = np.setdiff1d(np.arange(n_dof), held)
    drive = np.zeros(n_dof)
    amplitude = 0.001 * length
    drive[6 * right] = amplitude
    drive[6 * right + 1] = 0.55 * amplitude

    long = LinearViscoelasticMaterial.standard_linear_solid(modulus, 2 * modulus, 0.20)
    short = LinearViscoelasticMaterial.standard_linear_solid(modulus, 2 * modulus, 0.035)
    cases = []
    for label, rows in groups.items():
        selected = stiffness(rows)
        other = reference - selected
        for omega in (5.0, 1.0 / 0.035):
            # At fixed Poisson ratio, E and G share the same complex scale.
            a = long.complex_modulus(omega) / modulus
            b = short.complex_modulus(omega) / modulus
            matrix = a * selected + b * other
            motion = drive.astype(complex)
            motion[free] = spsolve(matrix[free][:, free], -(matrix[free][:, held] @ motion[held]))
            reaction = matrix @ motion
            # Peak displacement phasors: the net work per cycle is the loss.
            loss = float(pi * np.vdot(drive, reaction).imag)
            expected = float(pi * (a.imag * np.vdot(motion, selected @ motion).real
                                   + b.imag * np.vdot(motion, other @ motion).real))
            residual = float(np.max(abs(reaction[free])) / np.max(abs(reaction[held])))
            if loss <= 0 or residual >= 1e-10:
                raise RuntimeError("The harmonic frame failed its loss or equilibrium check")
            np.testing.assert_allclose(loss, expected, rtol=1e-9, atol=0)
            cases.append({"layout": label, "angular_frequency_rad_s": omega,
                          "frequency_hz": omega / (2 * pi), "cycle_loss_J": loss})

    return {"nodes": len(pos), "edges": len(vectors), "selected_volume_m3": volume,
            "selected_count": {name: len(rows) for name, rows in groups.items()}, "cases": cases}


if __name__ == "__main__":
    # Optional provider banners are diagnostics, not part of the JSON report.
    with redirect_stdout(sys.stderr):
        report = run_example()
    print(json.dumps(report, indent=2, allow_nan=False))
