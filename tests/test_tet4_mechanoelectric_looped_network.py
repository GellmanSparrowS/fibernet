# SPDX-License-Identifier: MIT
from collections import Counter, defaultdict, deque
from dataclasses import replace
from itertools import combinations

import numpy as np

from examples import tet4_mechanoelectric_looped_network as demo


def test_looped_solid_has_one_manifold_and_three_terminal_paths():
    points, cells = demo._lattice()
    assert (len(points), len(cells)) == (387, 1056)
    faces = defaultdict(list)
    for owner, cell in enumerate(cells):
        for face in combinations(sorted(cell), 3):
            faces[face].append(owner)
    neighbors = defaultdict(set)
    rim = Counter()
    for face, owners in faces.items():
        assert len(owners) in (1, 2)
        if len(owners) == 2:
            a, b = owners
            neighbors[a].add(b)
            neighbors[b].add(a)
        else:
            rim.update(combinations(face, 2))
    assert set(rim.values()) == {2}
    pending, seen = deque([0]), {0}
    while pending:
        new = neighbors[pending.popleft()] - seen
        seen.update(new)
        pending.extend(new)
    assert len(seen) == len(cells)
    # Each pair is an uninterrupted rail across all 13 axial planes.
    for y, z in ((.5, .5), (1.5, .5), (.5, 1.5)):
        np.testing.assert_array_equal(points[(points[:, 1] == y) & (points[:, 2] == z), 0],
                                      np.arange(13) * .25)


def test_refined_scaffold_preserves_voxel_geometry_and_corner_order():
    # Each parent voxel contains six tetrahedra, one per axis-order chain.
    offsets = np.array([
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]],
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [1, 1, 1]],
        [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 1, 1]],
        [[0, 0, 0], [0, 1, 0], [0, 1, 1], [1, 1, 1]],
        [[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1]],
        [[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]],
    ])
    for refinement, node_count in ((1, 387), (3, 6419), (5, 26499)):
        points, cells = demo._lattice(refinement=refinement)
        assert points.shape == (node_count, 3)
        assert cells.shape == (1056 * refinement**3, 4)
        step = .25 / refinement
        lattice_points = np.rint(points / step).astype(np.int64)
        np.testing.assert_array_equal(points, lattice_points * step)
        np.testing.assert_array_equal(np.unique(lattice_points, axis=0), lattice_points)
        blocks = lattice_points[cells].reshape(-1, 6, 4, 3)
        origins = blocks[:, 0, 0]
        np.testing.assert_array_equal(np.unique(origins, axis=0), origins)
        np.testing.assert_array_equal(blocks, origins[:, None, None] + offsets)
        # Refined voxels must still cover exactly 176 quarter-mm parent voxels.
        parent, counts = np.unique(origins // refinement, axis=0, return_counts=True)
        assert parent.shape == (176, 3)
        np.testing.assert_array_equal(counts, np.full(176, refinement**3))


def test_stiffness_changes_force_not_unstrained_electrical_geometry():
    cases = demo.run()
    low, high, half = (cases[key] for key in demo.MODES)
    assert 0.8 < low.load_reaction_N < 0.9
    assert low.load_reaction_N < half.load_reaction_N < high.load_reaction_N
    np.testing.assert_allclose(high.load_reaction_N, 2 * low.load_reaction_N, rtol=1e-8)
    np.testing.assert_allclose(high.resistance_slope_per_strain,
                               low.resistance_slope_per_strain, rtol=1e-8)
    np.testing.assert_allclose(half.rest_resistance_ohm, low.rest_resistance_ohm,
                               rtol=1e-10)
    for record in cases.values():
        assert 3500 < record.rest_resistance_ohm < 3800
        assert 1.45 < record.resistance_slope_per_strain < 1.65


def test_poisson_ratio_changes_geometry_only_resistance_at_fixed_stroke():
    base = demo._bundle(*demo._lattice(), "uniform")
    reference_ohm, _ = demo._scan(base, 0.)
    slopes = []
    for nu in (0., .4):
        variant = replace(base, materials={
            mid: {**material, "poisson_ratio": nu}
            for mid, material in base.materials.items()
        })
        minus_ohm, minus_force = demo._scan(variant, -demo.STRAIN)
        plus_ohm, plus_force = demo._scan(variant, demo.STRAIN)
        assert minus_ohm < reference_ohm < plus_ohm
        assert minus_force < 0. < plus_force
        slopes.append((plus_ohm - minus_ohm) / (2 * demo.STRAIN * reference_ohm))

    # Same fixture, modulus, grips, conductivity and stroke; only nu changes.
    assert slopes[1] - slopes[0] > .5


def test_centered_readout_converges_at_halved_strain_increment():
    points, cells = demo._lattice()
    bundle = demo._bundle(points, cells, "uniform")
    rest, _ = demo._scan(bundle, 0.)
    h = demo.STRAIN
    small_plus, _ = demo._scan(bundle, h / 2)
    small_minus, _ = demo._scan(bundle, -h / 2)
    large_plus, _ = demo._scan(bundle, h)
    large_minus, _ = demo._scan(bundle, -h)
    np.testing.assert_allclose((small_plus - small_minus) / (h * rest),
                               (large_plus - large_minus) / (2 * h * rest),
                               rtol=2e-6)


def test_same_rigid_grip_at_matched_signed_resultant():
    cases = demo.run_matched_force()
    soft, stiff, half = (cases[key] for key in demo.MODES)
    for result in cases.values():
        np.testing.assert_allclose([result.compressive_reaction_N, result.tensile_reaction_N],
                                   [-demo.MATCHED_FORCE_N, demo.MATCHED_FORCE_N], rtol=1e-9)
        np.testing.assert_allclose(result.rest_resistance_ohm, soft.rest_resistance_ohm, rtol=1e-10)
    np.testing.assert_allclose(stiff.axial_strain, 0.5 * soft.axial_strain, rtol=1e-9)
    np.testing.assert_allclose(stiff.resistance_slope_per_N,
                               0.5 * soft.resistance_slope_per_N, rtol=2e-6)
    assert 0.72 < half.resistance_slope_per_N / soft.resistance_slope_per_N < 0.78


def test_geometric_breakdown_matches_two_signed_resolves():
    measured = demo.run_matched_force()
    split = demo.run_geometry_breakdown()
    for mode, item in split.items():
        assert item.stretch_along_current_per_N > item.transverse_contraction_per_N > 0.
        np.testing.assert_allclose(item.resistance_slope_per_N,
                                   measured[mode].resistance_slope_per_N, rtol=2e-6)


def test_finite_resistance_attribution_cli_reports_both_comparisons(monkeypatch, capsys):
    import json
    import sys
    from fibernet.examples import tet4_mechanoelectric_looped_network as cli

    monkeypatch.setattr(sys, "argv", ["fused-network", "--resistance-attribution"])
    cli.main()
    out = json.loads(capsys.readouterr().out)
    assert (out["nodes"], out["tetrahedra"]) == (387, 1056)
    assert out["stroke_m"] == 3e-6
    assert out["tensile_reaction_N"] > 0.
    got = out["attribution"]
    null = out["uniform_conductivity_control"]
    np.testing.assert_allclose(
        [got[k] for k in ("reference_ohm", "shape_only_ohm", "material_only_ohm", "combined_ohm")],
        [4406.11448556, 4412.48953600, 6090.80506718, 6098.07345719], rtol=2e-8,
    )
    assert abs(got["interaction_log_ratio"]) > 1e-6
    np.testing.assert_allclose(got["combined_log_ratio"],
                               got["shape_log_ratio"] + got["material_log_ratio"]
                               + got["interaction_log_ratio"], atol=1e-13)
    np.testing.assert_allclose(
        [null["material_only_ohm"], null["combined_ohm"]],
        [.5 * got["reference_ohm"], .5 * got["shape_only_ohm"]], rtol=2e-9,
    )
    assert null["multiplier"] == 2.
    assert abs(null["interaction_log_ratio"]) < 2e-9
