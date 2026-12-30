# Historical braced-cubic motif retained for numerical replay; not standard BCC/Octet.
"""Compare two relaxation-time layouts in a quasi-static 3-D welded frame.

Run from a source checkout: python examples/viscoelastic_welded_frame_3d.py
The example holds Poisson ratio fixed and uses small harmonic displacements.
It does not model inertia or resonance. Add --electrical-readout to
compare geometric DC resistance against the prescribed grip phase,
using Re(response * exp(i * omega * t)). Conductivity is unchanged.
"""

import argparse
from contextlib import redirect_stdout
import json
from math import fsum, pi, sqrt
import sys

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

def _transverse_readout(graph, edges, pos, radii):
    """Build one fixed-area terminal reference for the mechanical phasors."""
    from fibernet.sim.deformed_transport import prepare_deformed_transport_3d
    from fibernet.sim.linear_transport import solve_linear_transport

    ids = tuple(graph.nodes)
    edge_ids = tuple(graph.edges)
    rows = {node: i for i, node in enumerate(ids)}
    graph_edges = np.array([(rows[graph.edges[e].node_i], rows[graph.edges[e].node_j])
                            for e in edge_ids])
    if (not np.array_equal(pos, [graph.nodes[n].position for n in ids])
            or not np.array_equal(edges.T, graph_edges)):
        raise RuntimeError("Beam and electrical reference rows differ")

    chords = pos[edges[1]] - pos[edges[0]]
    length_sq = np.einsum("ij,ij->i", chords, chords)
    reference = dict(zip(edge_ids, pi * np.asarray(radii)**2 / np.sqrt(length_sq)))
    y = pos[:, 1]
    volts = {
        **dict.fromkeys((ids[i] for i in np.flatnonzero(y == y.min())), 0.0),
        **dict.fromkeys((ids[i] for i in np.flatnonzero(y == y.max())), 1.0),
    }
    base = solve_linear_transport(graph, reference, volts, length_unit="m")
    edge_rows = {int(e): i for i, e in enumerate(base.edge_ids)}
    watts = np.array([base.current_A[edge_rows[e]]**2 / reference[e] for e in edge_ids])
    power = fsum(watts)
    np.testing.assert_allclose(power, base.dissipated_power_W, rtol=1e-10, atol=0.)
    normalized = watts / power

    def read(translation):
        difference = translation[edges[1]] - translation[edges[0]]
        direction = np.einsum("ij,ij->i", chords, difference) / length_sq
        log_slope = normalized @ direction
        # Check each component against actual finite-geometry DC at two amplitudes.
        for target, shape in ((log_slope.real, translation.real),
                              (log_slope.imag, translation.imag)):
            for fraction in (1.0, 0.5):
                resistance = []
                for sign in (-1., 1.):
                    mesh, g, info = prepare_deformed_transport_3d(
                        graph, translations_m_by_id=dict(zip(ids, sign * fraction * shape)),
                        reference_conductance_S=reference, length_unit="m",
                    )
                    f = solve_linear_transport(mesh, g, volts, length_unit="m", model_metadata=info)
                    current = fsum(i for n, i in zip(f.node_ids, f.node_injection_A)
                                   if volts.get(int(n)) == 1.0)
                    if current <= 0.0 or not np.isclose(current, f.dissipated_power_W, rtol=1e-10, atol=0.):
                        raise RuntimeError("Terminal current and Joule power do not close")
                    resistance.append(1. / current)
                finite = 0.5 * np.log(resistance[1] / resistance[0]) / fraction
                np.testing.assert_allclose(finite, target, rtol=1e-4, atol=5e-10)
        return {"in_phase_log_R_ppm": 1e6 * float(log_slope.real),
                "quadrature_log_R_ppm": 1e6 * float(log_slope.imag)}

    return read


def run_example(*, electrical_readout=False):
    """Return cycle losses for equal-volume layouts at two angular frequencies."""
    from fibernet import LinearViscoelasticMaterial, pattern_3d
    from fibernet.ml.beam_frame_fem import BeamFrameFEM

    modulus, nu = 1e9, 0.3
    graph = pattern_3d(unit="bcc", legacy_geometry=True, box=(0.004,) * 3, grid=(3,) * 3, radius=1e-4)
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
    frequencies = (5.0, 1.0 / 0.035)
    layouts = list(groups.items())
    read = None
    report = {"nodes": len(pos), "edges": len(vectors), "selected_volume_m3": volume,
              "selected_count": {name: len(rows) for name, rows in groups.items()}}
    if electrical_readout:
        # For E*/E0 = (1 + 3 i omega tau) / (1 + i omega tau), the
        # two phases coincide when 3 omega**2 tau_long tau_short = 1.
        phase_match = 1.0 / sqrt(3.0 * 0.20 * 0.035)
        ratio = long.complex_modulus(phase_match) / short.complex_modulus(phase_match)
        if not (ratio.real > 0 and abs(ratio.imag) < 1e-12):
            raise RuntimeError("The calculated frequency does not match material phases")
        frequencies = (0.8 * phase_match, phase_match, 1.25 * phase_match)
        layouts.append(("uniform", None))
        report["phase_match_rad_s"] = phase_match
        read = _transverse_readout(graph, edges, pos, radii)
    cases = []
    for label, rows in layouts:
        selected = reference if rows is None else stiffness(rows)
        other = reference - selected
        for omega in frequencies:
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
            case = {"layout": label, "angular_frequency_rad_s": omega,
                    "frequency_hz": omega / (2 * pi), "cycle_loss_J": loss}
            if read is not None:
                # Only the translational rows enter the graph's chord model.
                case["y_terminals"] = read(motion.reshape(-1, 6)[:, :3])
            cases.append(case)

    if read is not None:
        for label, _ in layouts:
            q = [item["y_terminals"]["quadrature_log_R_ppm"]
                 for item in cases if item["layout"] == label]
            if abs(q[1]) > 1e-8 or (label == "uniform" and max(map(abs, q)) > 1e-8):
                raise RuntimeError("Expected no quadrature response at matched material phases")
            if label != "uniform" and not q[0] * q[2] < 0:
                raise RuntimeError("Expected opposite quadrature signs around the phase match")
    return {**report, "cases": cases}


if __name__ == "__main__":
    # Optional provider banners are diagnostics, not part of the JSON report.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--electrical-readout", action="store_true")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        report = run_example(electrical_readout=args.electrical_readout)
    print(json.dumps(report, indent=2, allow_nan=False))
