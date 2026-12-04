import builtins
import math
from dataclasses import replace
from itertools import product
import runpy
from pathlib import Path

import numpy as np
import pytest

from fibernet.sim import tet4_pore as pore
from fibernet.sim.tet4_pore import (solve_matched_pore_geometry, solve_matched_pore_geometry_cases,
                                    solve_x_periodic_stokes)

_load = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'examples'
                          / 'tet4_periodic_pore.py'))
bundle = _load['bundle']
settings = dict(viscosity_Pa_s=.001, pressure_gradient_Pa_per_m=500.)


def test_budget_and_stable_ids_are_rejected_before_flow_assembly():
    b = bundle()
    with pytest.raises(ValueError, match='planned work'):
        solve_x_periodic_stokes(b, workspace_limit_bytes=128*1024**2, **settings)
    with pytest.raises(ValueError, match='stable node and cell IDs'):
        solve_matched_pore_geometry(b, replace(b, node_ids=b.node_ids+1), **settings)
    with pytest.raises(ValueError, match='reverses a cell'):
        x = b.points.copy()
        x[:, 0] *= -1.
        solve_matched_pore_geometry(b, replace(b, points=x), **settings)


def test_missing_optional_dependency_can_be_reported(monkeypatch):
    real = builtins.__import__

    def without_provider(name, *args, **kwargs):
        if name == 'skfem' or name.startswith('skfem.'):
            raise ImportError("provider withheld for this test")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_provider)
    with pytest.raises(ImportError, match='pore-flow extra'):
        solve_x_periodic_stokes(bundle(), **settings)


def test_real_provider_signed_flow_and_covariance():
    pytest.importorskip('skfem')
    b = bundle()
    zero_obstacle = solve_x_periodic_stokes(bundle(False), **settings)
    pair, shrink = solve_matched_pore_geometry_cases(
        b, (replace(b, points=b.points*1.025), replace(b, points=b.points*.99)), **settings,
    )
    assert shrink.baseline is pair.baseline
    np.testing.assert_allclose(shrink.relative_bulk_flow_change, .99**4-1, rtol=1e-9)
    np.testing.assert_allclose(shrink.relative_cap_flow_change, .99**4-1, rtol=1e-9)
    assert 0. < pair.baseline.axial_flow_m3_s < zero_obstacle.axial_flow_m3_s
    # Independent square-duct Poiseuille series (not a saved FE output).
    span_m = 1.4e-3
    odd = sum(math.tanh(k * math.pi / 2) / k**5 for k in range(1, 101, 2))
    exact = (500. * span_m**4 / (12 * .001)) * (1. - 192 * odd / math.pi**5)
    np.testing.assert_allclose(zero_obstacle.axial_flow_m3_s, exact, rtol=3e-3)
    np.testing.assert_allclose(zero_obstacle.cap_flow_m3_s, exact, rtol=3e-3)

    np.testing.assert_allclose(pair.relative_bulk_flow_change, 1.025**4-1, rtol=1e-9)
    np.testing.assert_allclose(pair.relative_cap_flow_change, 1.025**4-1, rtol=1e-9)
    # Fixed drop (0.8 Pa) requires a smaller driving gradient on the longer mesh.
    scaled = replace(b, points=b.points*1.025)
    length_m = np.ptp(scaled.points[:, 0]) * 1e-3
    fixed_drop = solve_x_periodic_stokes(
        scaled, viscosity_Pa_s=.001, pressure_gradient_Pa_per_m=.8/length_m,
    )
    np.testing.assert_allclose(fixed_drop.axial_flow_m3_s/pair.baseline.axial_flow_m3_s,
                               1.025**3, rtol=1e-9)
    np.testing.assert_allclose(np.divide(fixed_drop.cap_flow_m3_s, pair.baseline.cap_flow_m3_s),
                               1.025**3, rtol=1e-9)
    np.testing.assert_allclose(fixed_drop.power_W/pair.baseline.power_W, 1.025**3, rtol=1e-9)
    a = solve_x_periodic_stokes(
        replace(b, points=b.points*.001,length_unit='m'),
        viscosity_Pa_s=.002,
        pressure_gradient_Pa_per_m=-500.,
    )
    np.testing.assert_allclose(a.axial_flow_m3_s, -pair.baseline.axial_flow_m3_s/2, rtol=1e-9)
    np.testing.assert_allclose(a.power_W, pair.baseline.power_W/2, rtol=1e-9)


def test_cap_bijection_is_not_only_a_vertex_count():
    pytest.importorskip("skfem")
    b = bundle()
    x = b.points.copy()
    far = x[:, 0] == x[:, 0].max()
    x[far, 2] += 1e-3
    with pytest.raises(ValueError, match="periodic cap vertices do not pair"):
        solve_x_periodic_stokes(replace(b, points=x), **settings)


def test_conforming_interface_transfers_exactly_and_leaves_box_fixed():
    from examples.tet4_periodic_pore import _scaffold_voxels, _voxel_bundle
    from examples.tet4_solid_to_pore_flow import _boundary_faces, _extend_interface

    solid = _voxel_bundle(_scaffold_voxels(), elastic_modulus=2.e9)
    fluid = bundle()
    d = np.column_stack([solid.points[:, 0] * .002, solid.points[:, 1] * -.001,
                         solid.points[:, 2] * -.001])
    u = _extend_interface(solid, fluid, d)
    surface_ids = np.unique(_boundary_faces(solid.tetrahedra))
    locator = {tuple(row): j for j, row in enumerate(fluid.points)}
    where = [locator[tuple(solid.points[j])] for j in surface_ids]
    np.testing.assert_array_equal(u[where], d[surface_ids])
    outer = np.any((fluid.points == fluid.points.min(axis=0)) |
                   (fluid.points == fluid.points.max(axis=0)), axis=1)
    np.testing.assert_array_equal(u[outer], 0.)
    assert np.count_nonzero(np.linalg.norm(u, axis=1) > 0.) > len(surface_ids)
    with pytest.raises(ValueError, match="no matching pore point"):
        _extend_interface(replace(solid, points=solid.points + .013), fluid, d)


def test_small_loading_changes_flow_with_consistent_cap_readout():
    pytest.importorskip("skfem")
    from examples.tet4_solid_to_pore_flow import demo

    d = demo()
    assert d["solid_tetrahedra"] == 84 and d["pore_tetrahedra"] == 2268
    assert .70 < d["grip_reaction_N"] < .75
    assert 0 < d["loaded_flow_m3_s"] < d["baseline_flow_m3_s"]
    assert -.00070 < d["relative_bulk_flow_change"] < -.00050
    np.testing.assert_allclose(d["relative_end_flow_change"], [-.00063, -.00063], rtol=.08)
    assert .99 < d["minimum_cell_volume_ratio"] < 1 < d["maximum_cell_volume_ratio"] < 1.01


def test_elastic_modulus_comparison_uses_matched_signed_grip_reactions(monkeypatch):
    pytest.importorskip("skfem")
    from examples.tet4_solid_to_pore_flow import compare_materials

    from fibernet.sim import tet4_pore
    raw = bundle()
    original = tet4_pore._solve_x_periodic_stokes
    calls = []

    def counted(candidate, **kw):
        calls.append(np.array_equal(candidate.points, raw.points))
        return original(candidate, **kw)

    monkeypatch.setattr(tet4_pore, "_solve_x_periodic_stokes", counted)
    report = compare_materials()
    assert calls == [True, False, False, False, False]
    soft, stiff = report["materials"]
    assert soft["young_modulus_Pa"] == 1e9 and stiff["young_modulus_Pa"] == 2e9
    for result in (soft, stiff):
        np.testing.assert_allclose([x["reaction_N"] for x in result["cases"]], [-.15, .15],
                                   rtol=2e-10, atol=0.)
    np.testing.assert_allclose([x["stroke_m"] for x in stiff["cases"]],
                               np.array([x["stroke_m"] for x in soft["cases"]]) / 2, rtol=2e-10)
    assert soft["relative_bulk_slope_per_N"] < 0
    np.testing.assert_allclose(stiff["relative_bulk_slope_per_N"],
                               .5 * soft["relative_bulk_slope_per_N"], rtol=1e-5)



def test_matched_cases_prevalidate_all_geometries_before_solving(monkeypatch):
    from fibernet.sim import tet4_pore

    def forbidden(*args, **kwargs):
        pytest.fail("matched validation must precede any numeric reference solve")

    monkeypatch.setattr(tet4_pore, "_solve_x_periodic_stokes", forbidden)
    b = bundle()
    first = replace(b, points=b.points*1.01)
    malformed = (
        (replace(b, node_ids=b.node_ids+1), "stable node and cell IDs"),
        (replace(b, points=b.points*1.5), "volume-ratio"),
    )
    for second, message in malformed:
        with pytest.raises(ValueError, match=message):
            solve_matched_pore_geometry_cases(b, [first, second], **settings)
    for cases in ([], [first]*9, iter([first])):
        with pytest.raises(ValueError, match="ordered list or tuple"):
            solve_matched_pore_geometry_cases(b, cases, **settings)


@pytest.mark.parametrize("reject", ("factorization", "physical_validation"))
def test_symmetric_mode_recovers_with_original_lu_settings(monkeypatch, reject):
    pytest.importorskip("skfem")
    from fibernet.sim import tet4_pore

    real_splu = tet4_pore.splu
    mesh = bundle(False)
    expected = solve_x_periodic_stokes(mesh, **settings)
    calls = []

    class ZeroFlowFactor:
        def solve(self, rhs):
            return np.zeros_like(rhs)

    def force_rejection(matrix, **options):
        fast = options.get("options", {}).get("SymmetricMode", False)
        calls.append(fast)
        assert options["permc_spec"] == "MMD_AT_PLUS_A"
        assert "diag_pivot_thresh" not in options
        if fast and reject == "factorization":
            raise RuntimeError("synthetic fast factorization rejection")
        if fast:
            return ZeroFlowFactor()
        return real_splu(matrix, **options)

    def force_direct(*args):
        raise ValueError("synthetic block rejection")

    monkeypatch.setattr(tet4_pore, "_solve_stokes_block", force_direct)
    monkeypatch.setattr(tet4_pore, "splu", force_rejection)
    fallback = solve_x_periodic_stokes(mesh, **settings)
    assert calls == [True, False]
    np.testing.assert_allclose(fallback.axial_flow_m3_s, expected.axial_flow_m3_s, rtol=1e-9)
    np.testing.assert_allclose(fallback.cap_flow_m3_s, expected.cap_flow_m3_s, rtol=1e-9)
    np.testing.assert_allclose(fallback.power_W, expected.power_W, rtol=1e-9)


@pytest.mark.parametrize("reject", (None, "iteration", "physical_validation"))
def test_stokes_block_solution_preserves_physics_and_falls_back(monkeypatch, reject):
    pytest.importorskip("skfem")
    from fibernet.sim import tet4_pore

    b = bundle()
    solve_block, factor = tet4_pore._solve_stokes_block, tet4_pore.splu
    calls = []

    def try_block(matrix, rhs, count):
        calls.append(("block", matrix.shape[0]))
        if reject == "iteration":
            raise ValueError("synthetic iteration limit")
        if reject == "physical_validation":
            return np.zeros_like(rhs)
        return solve_block(matrix, rhs, count)

    def count_factor(matrix, **kw):
        calls.append(("LU", matrix.shape[0]))
        return factor(matrix, **kw)

    monkeypatch.setattr(tet4_pore, "_solve_stokes_block", try_block)
    monkeypatch.setattr(tet4_pore, "splu", count_factor)
    actual = solve_x_periodic_stokes(b, **settings)
    assert [x[0] for x in calls] == ["block", "LU"]
    if reject is None:
        assert 3 * calls[1][1] < calls[0][1]  # Factor one velocity component, not the saddle matrix.
    else:
        assert calls[0][1] == calls[1][1]  # Full saddle matrix used as fallback.
    assert actual.original_relative_residual < 2e-8
    assert actual.continuity_relative_error < 2e-8
    assert abs(actual.power_relative_error) < 2e-8

    def direct_only(*args):
        raise ValueError("measure the identical assembled problem with direct LU")

    monkeypatch.setattr(tet4_pore, "_solve_stokes_block", direct_only)
    expected = solve_x_periodic_stokes(b, **settings)
    for field in ("axial_flow_m3_s", "cap_flow_m3_s", "power_W"):
        np.testing.assert_allclose(getattr(actual, field), getattr(expected, field), rtol=1e-9)


def test_stokes_block_handles_input_with_first_node_on_high_cap(monkeypatch):
    pytest.importorskip("skfem")
    from fibernet.sim import tet4_pore

    original = bundle()
    expected = solve_x_periodic_stokes(original, **settings)
    order = np.arange(len(original.points))
    high = int(np.argmax(original.points[:, 0]))
    order[0], order[high] = high, 0
    inverse = np.argsort(order)
    permuted = replace(original, points=original.points[order],
                       node_ids=original.node_ids[order],
                       tetrahedra=inverse[original.tetrahedra])
    factor = tet4_pore.splu
    sizes = []

    def count_factor(matrix, **kw):
        sizes.append(matrix.shape[0])
        return factor(matrix, **kw)

    monkeypatch.setattr(tet4_pore, "splu", count_factor)
    actual = solve_x_periodic_stokes(permuted, **settings)
    # The scalar velocity factor stays usable under reordering.
    assert len(sizes) == 1 and sizes[0] < 3000
    np.testing.assert_allclose(actual.axial_flow_m3_s, expected.axial_flow_m3_s, rtol=1e-9)
    np.testing.assert_allclose(actual.power_W, expected.power_W, rtol=1e-9)

def test_matched_pore_flow_ignores_reused_layout_for_reordered_mesh(monkeypatch):
    pytest.importorskip("skfem")
    from fibernet.sim import tet4_pore
    b = bundle()
    native = replace(b, points=b.points*1.025)
    order = np.arange(len(b.points))[::-1]
    changed = replace(native, points=native.points[order], node_ids=native.node_ids[order],
                      tetrahedra=np.argsort(order)[native.tetrahedra])
    original = tet4_pore._solve_stokes_block
    route = []
    def observe(*args, **kwargs):
        route.append(("reference" if "capture" in kwargs else
                      "reuse" if "velocity_factor" in kwargs else "cold"))
        return original(*args, **kwargs)
    monkeypatch.setattr(tet4_pore, "_solve_stokes_block", observe)
    pair, reordered = solve_matched_pore_geometry_cases(b, (native, changed), **settings)
    assert route == ["reference", "reuse", "cold"]
    for state in (pair, reordered):
        np.testing.assert_allclose(state.relative_bulk_flow_change, 1.025**4-1, rtol=1e-9)
        np.testing.assert_allclose(state.relative_cap_flow_change, 1.025**4-1, rtol=1e-9)


def test_warm_pore_failure_recovers_with_cold_block_and_respects_budget(monkeypatch):
    pytest.importorskip("skfem")
    from fibernet.sim import tet4_pore
    b = bundle()
    cases = tuple(replace(b, points=b.points*k) for k in (1.01, .99))
    original = tet4_pore._solve_stokes_block
    route = []
    def warm_bad(*args, **kwargs):
        if "initial" in kwargs:
            route.append("reuse")
            return np.zeros_like(args[1])  # fails the same independent physics gate
        route.append("reference" if "capture" in kwargs else "cold")
        return original(*args, **kwargs)
    monkeypatch.setattr(tet4_pore, "_solve_stokes_block", warm_bad)
    recovered = solve_matched_pore_geometry_cases(b, cases, **settings)
    assert route == ["reference", "reuse", "cold", "reuse", "cold"]
    route.clear()
    tight = tet4_pore._stokes_admission(b, 512*1024**2)[2]
    direct = solve_matched_pore_geometry_cases(b, cases, workspace_limit_bytes=tight, **settings)
    assert route == ["cold", "cold", "cold"]
    for a, d in zip(recovered, direct):
        assert d.baseline.planned_workspace_bytes == tight
        assert a.baseline.planned_workspace_bytes <= 512*1024**2
        np.testing.assert_array_equal(a.relative_bulk_flow_change, d.relative_bulk_flow_change)
        np.testing.assert_array_equal(a.relative_cap_flow_change, d.relative_cap_flow_change)


def test_large_normalized_shape_change_uses_cold_stokes_solve(monkeypatch):
    pytest.importorskip("skfem")
    from fibernet.sim import tet4_pore
    b = bundle()
    # Both caps keep the same physical triangulation and positive volumes.
    same = replace(b, points=b.points*1.025)
    wide = replace(b, points=b.points * [1., 1.04, 1.])
    expected = solve_x_periodic_stokes(wide, **settings)
    original = tet4_pore._solve_stokes_block
    route = []
    def observe(*args, **kwargs):
        route.append(("reference" if "capture" in kwargs else
                      "reuse" if "velocity_factor" in kwargs else "cold"))
        return original(*args, **kwargs)
    monkeypatch.setattr(tet4_pore, "_solve_stokes_block", observe)
    _, adjusted = solve_matched_pore_geometry_cases(b, (same, wide), **settings)
    assert route == ["reference", "reuse", "cold"]
    np.testing.assert_array_equal(adjusted.deformed.axial_flow_m3_s, expected.axial_flow_m3_s)
    np.testing.assert_array_equal(adjusted.deformed.cap_flow_m3_s, expected.cap_flow_m3_s)
    np.testing.assert_array_equal(adjusted.deformed.power_W, expected.power_W)


def test_large_reference_factor_is_not_retained(monkeypatch):
    pytest.importorskip("skfem")
    from fibernet.sim import tet4_pore
    monkeypatch.setattr(tet4_pore, "_REFERENCE_FACTOR_NNZ", 1)
    original = tet4_pore._solve_stokes_block
    route = []
    def observe(*args, **kwargs):
        route.append(("reference" if "capture" in kwargs else
                      "reuse" if "velocity_factor" in kwargs else "cold"))
        return original(*args, **kwargs)
    monkeypatch.setattr(tet4_pore, "_solve_stokes_block", observe)
    b = bundle()
    pair = solve_matched_pore_geometry_cases(b, (b, b), **settings)
    assert route == ["reference", "cold", "cold"]
    assert all(r.relative_bulk_flow_change == 0. for r in pair)


def test_fixed_drop_validates_exclusive_driver_before_assembling(monkeypatch):
    import fibernet.sim.tet4_pore as solver

    b = bundle()
    def fail(*_, **__):
        pytest.fail("invalid pressure driver reached flow assembly")

    monkeypatch.setattr(solver, "solve_x_periodic_stokes", fail)
    monkeypatch.setattr(solver, "_solve_x_periodic_stokes", fail)
    for kw in ({}, {"pressure_drop_Pa": 0.8, "pressure_gradient_Pa_per_m": 500.}):
        with pytest.raises(ValueError, match="exactly one"):
            solve_matched_pore_geometry(b, b, viscosity_Pa_s=.001, **kw)
    for drop in (0., 1e308):
        with pytest.raises(ValueError, match="outside pilot range"):
            solve_matched_pore_geometry(b, b, viscosity_Pa_s=.001, pressure_drop_Pa=drop)
    scaled = replace(b, points=b.points*.98)
    # First state passes; the narrower second state would exceed the bound.
    near_bound = np.ptp(b.points[:, 0])*1e-3*.99e12
    with pytest.raises(ValueError, match="outside pilot range"):
        solve_matched_pore_geometry_cases(b, (b, scaled), viscosity_Pa_s=.001,
                                          pressure_drop_Pa=near_bound)


@pytest.mark.parametrize("drop", [.8, -.8])
def test_matched_fixed_drop_signed_scale_and_independent_gradient(drop):
    pytest.importorskip("skfem")
    b = bundle()
    stretch, shrink = 1.005, .998
    expanded = replace(b, points=b.points*stretch)
    contracted = replace(b, points=b.points*(.001*shrink), length_unit="m")
    a, c = solve_matched_pore_geometry_cases(
        b, (expanded, contracted), viscosity_Pa_s=.001, pressure_drop_Pa=drop)
    assert c.baseline is a.baseline
    assert a.baseline.axial_flow_m3_s*drop > 0.
    for pair, mesh, factor, unit in ((a, expanded, stretch, .001), (c, contracted, shrink, 1.)):
        direct = solve_x_periodic_stokes(
            mesh, viscosity_Pa_s=.001, pressure_gradient_Pa_per_m=drop/(np.ptp(mesh.points[:, 0])*unit))
        np.testing.assert_allclose(pair.deformed.axial_flow_m3_s, direct.axial_flow_m3_s, rtol=1e-9)
        np.testing.assert_allclose(pair.deformed.cap_flow_m3_s, direct.cap_flow_m3_s, rtol=1e-9)
        np.testing.assert_allclose(pair.deformed.power_W, direct.power_W, rtol=1e-9)
        np.testing.assert_allclose(pair.relative_bulk_flow_change, factor**3-1, rtol=1e-7)
        np.testing.assert_allclose(pair.relative_cap_flow_change, factor**3-1, rtol=1e-7)


@pytest.mark.parametrize("area", [-1., 0., True, np.nan, np.inf, "1e-6"])
def test_darcy_requires_explicit_positive_area_before_solve(monkeypatch, area):
    def fail(*args, **kwargs):
        pytest.fail("invalid bulk area reached the Stokes solve")
    monkeypatch.setattr(pore, "solve_x_periodic_stokes", fail)
    with pytest.raises(ValueError, match="bulk cross-sectional area"):
        pore.solve_x_periodic_darcy(None, bulk_cross_section_m2=area,
                                    viscosity_Pa_s=.001, pressure_gradient_Pa_per_m=500.)


def test_real_darcy_square_duct_and_flow_reversal():
    pytest.importorskip("skfem")
    d = 1.4e-3
    area = d*d
    g, mu = 500., .001
    mesh = bundle(False)
    pos, neg = (
        pore.solve_x_periodic_darcy(mesh, bulk_cross_section_m2=area, viscosity_Pa_s=v,
                                    pressure_gradient_Pa_per_m=q)
        for v, q in ((mu, g), (2*mu, -g))
    )
    odd = sum(math.tanh(j*math.pi/2)/j**5 for j in range(1, 151, 2))
    exact = d*d/12*(1-192*odd/math.pi**5)
    for result in (pos, neg):
        np.testing.assert_allclose([result.axial_permeability_m2,
                                    *result.cap_axial_permeability_m2], exact, rtol=3e-3)
    np.testing.assert_allclose(neg.axial_superficial_velocity_m_s,
                               -pos.axial_superficial_velocity_m_s/2, rtol=1e-9)
    np.testing.assert_allclose(neg.axial_permeability_m2, pos.axial_permeability_m2, rtol=1e-9)


def test_repeated_period_distinguishes_pressure_gradient_from_total_drop():
    pytest.importorskip("skfem")
    # Repeat the same obstructed cell without changing voxel size or cross section.
    voxels = set(product(range(5), repeat=3)) - {(2, 2, 2)}
    short = _load["_voxel_bundle"](voxels)
    twin = _load["_voxel_bundle"](voxels | {(x + 5, y, z) for x, y, z in voxels})
    length, doubled_length = (np.ptp(mesh.points[:, 0]) * 1e-3
                              for mesh in (short, twin))
    area = np.prod(np.ptp(short.points[:, 1:], axis=0)) * 1e-6
    gradient = 500.
    short_drop = gradient * length

    def solve(mesh, drive):
        return pore.solve_x_periodic_darcy(mesh, bulk_cross_section_m2=area,
                                           viscosity_Pa_s=.001, pressure_gradient_Pa_per_m=drive)

    reference = solve(short, gradient)
    same_gradient = solve(twin, gradient)
    reversed_same_drop = solve(twin, -short_drop / doubled_length)

    for result, flow_ratio, power_ratio in ((same_gradient, 1., 2.),
                                             (reversed_same_drop, -.5, .5)):
        np.testing.assert_allclose(
            [result.stokes.axial_flow_m3_s, *result.stokes.cap_flow_m3_s],
            flow_ratio * np.array([reference.stokes.axial_flow_m3_s, *reference.stokes.cap_flow_m3_s]),
            rtol=1e-8, atol=0.,
        )
        np.testing.assert_allclose(
            [result.axial_permeability_m2, *result.cap_axial_permeability_m2],
            [reference.axial_permeability_m2, *reference.cap_axial_permeability_m2],
            rtol=1e-8, atol=0.,
        )
        assert result.stokes.power_W == pytest.approx(power_ratio * reference.stokes.power_W,
                                                      rel=1e-8, abs=0.)


def test_three_path_scaffold_has_axial_scale_covariance_at_fixed_drop():
    pytest.importorskip("skfem")
    g, mu, area = 500., .001, 1.4e-3**2
    b = bundle()
    scale = 1.025
    a = pore.solve_x_periodic_darcy(b, bulk_cross_section_m2=area, viscosity_Pa_s=mu,
                                   pressure_gradient_Pa_per_m=-g)
    x = pore.solve_x_periodic_darcy(replace(b, points=b.points*scale),
                                   bulk_cross_section_m2=area*scale**2, viscosity_Pa_s=mu,
                                   pressure_gradient_Pa_per_m=-g/scale)
    assert a.stokes.cap_volume_relative_error > 1e-4  # Not two identical readouts.
    np.testing.assert_allclose(x.axial_permeability_m2/a.axial_permeability_m2, scale**2, rtol=1e-9)
    np.testing.assert_allclose(np.divide(x.cap_axial_permeability_m2, a.cap_axial_permeability_m2),
                               scale**2, rtol=1e-9)
    np.testing.assert_allclose(x.stokes.axial_flow_m3_s/a.stokes.axial_flow_m3_s, scale**3, rtol=1e-9)


def test_darcy_rejects_subnormal_superficial_velocity_before_reporting_permeability():
    pytest.importorskip("skfem")
    # Within the native solver's allowed driver/viscosity range. Normalizing
    # by this finite area yields a rounded subnormal speed and an inaccurate K.
    with pytest.raises(ValueError, match="normal binary64 range"):
        pore.solve_x_periodic_darcy(bundle(False), bulk_cross_section_m2=2.0482195444447624e296,
                                    viscosity_Pa_s=1e5, pressure_gradient_Pa_per_m=1e-9)
