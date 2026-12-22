# SPDX-License-Identifier: MIT
"""Finite-size checks for a synthetic periodic welded thermoelastic frame.

Run the exact repeat oracle, then compare two material placements on the
same geometry. This is a response-specific size check, not an RVE certificate.
"""
from __future__ import annotations

import argparse
from itertools import product
import json

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import homogenize_periodic_frame


def fixture():
    """Synthetic orthogonal cell (mm), with oriented integer edge images."""
    rng = np.random.default_rng(2401)
    box = np.array([1., 1.2, .85])
    xyz = rng.uniform(.12, .88, (12, 3)) * box
    edges = [(i, (i + 1) % len(xyz)) for i in range(len(xyz))]
    edges += [(0, 5), (2, 7), (5, 10), (9, 1), (10, 3)]
    shifts = rng.integers(-1, 2, size=(len(edges), 3))
    chord = np.array([xyz[j] - xyz[i] for i, j in edges]) + shifts * box
    radii = np.minimum(rng.uniform(.035, .075, len(edges)), .09 * np.linalg.norm(chord, axis=1))
    labels = np.array([0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1])
    return box, xyz, edges, shifts, radii, labels


def cell(n, labels):
    """Build a caller-owned supercell, keeping lifted chords and stable IDs."""
    lengths, xyz, edges, images, radii, _ = fixture()
    cells = list(product(range(n), repeat=3))
    order = {c: k for k, c in enumerate(cells)}
    uid = 2**54
    def node(c, i):
        return uid + 31 * order[tuple(c)] + i

    if labels.shape != (len(cells), len(edges)) or not np.isin(labels, [0, 1]).all():
        raise ValueError("one binary material label per source cell and edge family is required")
    phases = (Material(youngs_modulus=60e6, poissons_ratio=.3),
              Material(youngs_modulus=240e6, poissons_ratio=.3))
    cte = (45e-6, 8e-6)
    nodes, rods, shift, material, alpha = [], [], {}, {}, {}
    for k, c in enumerate(cells):
        pos = np.asarray(c)
        nodes.extend(dict(id=node(c, i), position=(x + pos * lengths).tolist())
                     for i, x in enumerate(xyz))
        for e, (i, j) in enumerate(edges):
            destination = pos + images[e]
            carry, wrap = np.divmod(destination, n)
            d_ref = xyz[j] - xyz[i] + images[e] * lengths
            d_cell = (xyz[j] + wrap * lengths) - (xyz[i] + pos * lengths) + carry * (n * lengths)
            np.testing.assert_allclose(d_cell, d_ref, atol=1e-14, rtol=1e-12)
            key = uid + 1_000_000 + 37 * k + e
            rods.append(dict(id=key, node_i=node(c, i), node_j=node(wrap, j), radius=float(radii[e])))
            shift[key] = tuple(map(int, carry))
            material[key] = phases[labels[k, e]]
            alpha[key] = cte[labels[k, e]]
    graph = StructureGraph.from_dict(dict(dimension=3, nodes=nodes, edges=rods))
    if len(graph.edges) != len(rods):
        raise RuntimeError("supercell did not retain every edge")
    return graph, np.diag(n * lengths), shift, material, alpha


def thermal_hessian(response):
    """Hessian of reference-volume energy in engineering strain and kelvin."""
    C = response.mechanical.stiffness
    s = response.constrained_stress_Pa_per_K
    Q = response.constrained_energy_density_J_per_m3_per_K2
    return np.block([[C, s[:, None]], [s[None, :], np.array([[2 * Q]])]])


def solve(n, labels):
    graph, lattice, shift, material, alpha = cell(n, labels)
    response = homogenize_periodic_frame(
        graph, lattice, shift, length_unit="mm", material_override=material,
        thermal_expansion_per_K_by_edge_id=alpha,
    )
    volume = np.linalg.det(lattice) * 1e-9
    np.testing.assert_allclose(response.mechanical.cell_measure_SI, volume, rtol=1e-12, atol=0)
    return response


def relative_energy(A, reference):
    """Worst relative directional energy difference against a resolved SPD reference."""
    A, reference = np.asarray(A), np.asarray(reference)
    if A.shape != reference.shape or A.ndim != 2 or A.shape[0] != A.shape[1] or not len(A):
        raise ValueError("directional energy requires two square matrices of the same shape")
    if (not np.isfinite(A).all() or not np.isfinite(reference).all()
            or np.any(np.diag(reference) <= 0)):
        raise ValueError("relative energy requires a resolved positive-definite reference")
    scale = 1 / np.sqrt(np.diag(reference))
    B = scale[:, None] * reference * scale[None, :]
    D = scale[:, None] * (A - reference) * scale[None, :]
    if not np.allclose(B, B.T, rtol=1e-10, atol=1e-13) or not np.allclose(D, D.T, rtol=1e-10, atol=1e-13):
        raise ValueError("energy Hessians must be symmetric")
    lam = np.linalg.eigvalsh(B)
    if lam[0] <= 1e-10 * lam[-1]:
        raise ValueError("rank-deficient energy reference: use common support and an absolute null-mode check")
    return float(np.max(np.abs(eigh((D + D.T) / 2, (B + B.T) / 2, eigvals_only=True))))


def excess_neighbor_agreement(field):
    """Agreement above the fixed-count null for periodic +x same-family pairs."""
    m = np.prod(field.shape[:3])
    if field.shape[0] < 2:
        raise ValueError("neighbor agreement requires distinct +x tiles")
    k = field.sum(axis=(0, 1, 2))
    null = (k * (k - 1) + (m - k) * (m - k - 1)) / (m * (m - 1))
    observed = np.mean(field == np.roll(field, -1, axis=0))
    return float(observed - np.mean(null))


def material_field(n, seed, correlated, copy_labels):
    noise = np.random.default_rng(seed).normal(size=(n, n, n, len(copy_labels)))
    if correlated:
        noise = gaussian_filter(noise, sigma=(1., 1., 1., 0.), mode="wrap")
    order = np.argsort(noise.reshape(-1, len(copy_labels)), axis=0, kind="stable")
    labels = np.zeros(order.shape, int)
    for j, phase in enumerate(copy_labels):
        labels[order[:n**3 // 2 + (int(phase) if n % 2 else 0), j], j] = 1
    field = labels.reshape(noise.shape)
    return labels, excess_neighbor_agreement(field)


def compare(sizes=(1, 2, 3), realizations=4):
    if not sizes or tuple(sorted(set(sizes))) != tuple(sizes) or any(n < 1 or n > 5 for n in sizes):
        raise ValueError("provide unique ascending sizes from 1 through 5")
    if not 2 <= realizations <= 12:
        raise ValueError("use 2 through 12 realizations per material placement")
    box, xyz, edges, images, radii, labels = fixture()
    member_volume = radii**2 * np.linalg.norm(
        np.array([xyz[j] - xyz[i] for i, j in edges]) + images * box, axis=1)
    base = solve(1, labels[None, :])
    base_H = thermal_hessian(base)
    result = dict(copy=[], ensembles=[])
    previous = {}
    for n in sizes:
        replica = base if n == 1 else solve(n, np.tile(labels, (n**3, 1)))
        error = relative_energy(thermal_hessian(replica), base_H)
        if error > 2e-8:
            raise RuntimeError("periodic copy changed the volume-normalized energy")
        result["copy"].append(dict(n=n, beams=len(edges)*n**3, energy_error=error))
        if n == 1:
            continue  # No spatial placement variability inside a one-cell repeat.
        for kind in ("independent_ranked", "correlated_ranked"):
            tensors, correlations, free = [], [], []
            high_volume_fraction = None
            for rep in range(realizations):
                field, corr = material_field(n, 125913 + 233*n + rep, kind == "correlated_ranked", labels)
                high_volume_fraction = float(field.sum(axis=0) @ member_volume
                                             / (n**3 * member_volume.sum()))
                response = solve(n, field)
                mismatch = response.stress_free_internal_energy_density_J_per_m3_per_K2
                if mismatch is None:
                    raise ValueError("stress-free thermal response is unresolved")
                tensors.append(thermal_hessian(response))
                free.append(mismatch)
                correlations.append(corr)
            H = np.array(tensors)
            mean = H.mean(axis=0)
            row = dict(n=n, beams=len(edges)*n**3, field=kind, samples=realizations,
                       high_modulus_fiber_volume_fraction=high_volume_fraction,
                       excess_neighbor_agreement=float(np.mean(correlations)),
                       mean_Cxx_Pa=float(mean[0, 0]),
                       mean_constrained_thermal_strain_energy_J_per_m3_per_K2=float(mean[-1, -1] / 2),
                       mean_free_mismatch_J_per_m3_per_K2=float(np.mean(free)))
            for name, matrices in (("mechanical", H[:, :6, :6]), ("coupled", H)):
                err = [relative_energy(A, np.delete(matrices, i, axis=0).mean(axis=0))
                       for i, A in enumerate(matrices)]
                row[name+"_heldout_RMS"] = float(np.sqrt(np.mean(np.square(err))))
            if kind in previous:
                row["mechanical_mean_shift"] = relative_energy(previous[kind][:6, :6], mean[:6, :6])
                row["coupled_mean_shift"] = relative_energy(previous[kind], mean)
            previous[kind] = mean
            result["ensembles"].append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--realizations", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(compare(tuple(args.sizes), args.realizations), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
