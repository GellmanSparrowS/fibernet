# SPDX-License-Identifier: MIT
from dataclasses import replace

import numpy as np
import pytest

from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim import tet4_dc
from fibernet.sim.tet4_dc import solve_terminal_dc_tet4, solve_terminal_dc_tet4_cases
from examples.tet4_four_terminal_mechanoelectric import model
from test_tet4_four_terminal_mechanoelectric import collapsed


def tetra(points=None, cells=((0, 1, 2, 3),)):
    if points is None:
        points = ((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
    return Tet4Bundle(
        np.asarray(points), np.asarray(cells),
        np.arange(len(points), dtype=np.uint64) + np.uint64(2**63),
        np.arange(len(cells), dtype=np.uint64), np.full(len(cells), 1, dtype=np.uint64),
        {1: dict(young_modulus_pa=1e9, poisson_ratio=.3)}, "mm",
    )


def call(mesh, currents=(1e-5, -1e-5, 0.)):
    a, b, c, d = map(int, mesh.node_ids[:4])
    return solve_terminal_dc_tet4(
        mesh, conductivity_S_per_m_by_material={1: 1.},
        electrode_node_ids=((b,), (a,), (c, d)), currents_A=currents,
    )


@pytest.mark.parametrize("current", [1e-5, -1e-5, 0.])
def test_analytic_right_tetra(current):
    result = call(tetra(), (current, -current, 0.))
    np.testing.assert_allclose(result.terminal_voltage_V, [6000*current, 0., 0.], atol=1e-13)
    assert not result.terminal_voltage_V.flags.writeable
    assert result.max_current_residual_A <= abs(current)*1e-8
    assert result.total_joule_power_W == pytest.approx(6000*current**2, rel=1e-10, abs=0.)


def test_mixed_net_currents_and_stable_ids():
    m = tetra()
    a, b, c, d = map(int, m.node_ids)
    result = solve_terminal_dc_tet4(
        m, conductivity_S_per_m_by_material={1: 1.},
        electrode_node_ids=((b,), (c,), (d,), (a,)),
        currents_A=(1e-5, 1e-11, 0., -(1e-5 + 1e-11)),
    )
    np.testing.assert_allclose(result.terminal_voltage_V, [.06, 6e-8, 0., 0.], rtol=1e-9, atol=1e-15)


def test_reject_duplicate_and_nonmanifold_before_contraction():
    m = tetra()
    duplicate = tetra(m.points, ((0, 1, 2, 3), (1, 0, 2, 3)))
    nonmanifold = tetra(np.vstack((m.points, [[0., 0., -1.], [.2, .2, 2.]])),
                        ((0, 1, 2, 3), (0, 1, 2, 4), (0, 1, 2, 5)))
    with pytest.raises(ValueError, match="duplicate"):
        call(duplicate)
    with pytest.raises(ValueError, match=r"non.?manifold"):
        call(nonmanifold)


def test_reject_unbalanced_and_disconnected():
    with pytest.raises(ValueError, match="sum to zero"):
        call(tetra(), (1e-5, -1e-5 + 1e-16, 0.))
    m = tetra()
    disconnected = tetra(np.vstack((m.points, m.points + 2.)), ((0, 1, 2, 3), (4, 5, 6, 7)))
    with pytest.raises(ValueError, match="one connected solid"):
        call(disconnected)


def test_three_dimensional_four_terminal_loaded_against_independent_assembly():
    before, after, masks, _ = model(1)
    for m in (before, after):
        pads = [tuple(map(int, m.node_ids[mask])) for mask in masks]
        for mesh in (m, replace(m, points=m.points[::-1],
                                tetrahedra=len(m.points)-1-m.tetrahedra, node_ids=m.node_ids[::-1])):
            got = solve_terminal_dc_tet4(
                mesh, conductivity_S_per_m_by_material={7: 1., 19: .7},
                electrode_node_ids=pads, currents_A=(1e-5, -1e-5, 0., 0.),
            )
            r, power = collapsed(m, masks)
            v = got.terminal_voltage_V[2] - got.terminal_voltage_V[3]
            np.testing.assert_allclose([v, got.total_joule_power_W], [r*1e-5, power], rtol=1e-9)


def test_current_cases_reuse_one_matrix_and_keep_order(monkeypatch):
    mesh, _, masks, _ = model(1)
    pads = [tuple(map(int, mesh.node_ids[mask])) for mask in masks]
    args = dict(conductivity_S_per_m_by_material={7: 1., 19: .7}, electrode_node_ids=pads)
    cases = [
        (1e-5, -1e-5, 0., 0.),
        (0., 0., 0., 0.),
        (0., 0., 1e-5, -1e-5),
        (-1e-5, 1e-5, 0., 0.),
        (1e-5, 2e-5, -1e-5, -2e-5),
    ]
    expected = tuple(solve_terminal_dc_tet4(mesh, currents_A=c, **args) for c in cases)
    build = tet4_dc._dc_conductance
    solve = tet4_dc._iterative_dc
    builds, reduced = [], []

    def observe_build(*a):
        builds.append(1)
        return build(*a)

    def observe_solve(matrix, rhs):
        reduced.append(matrix)
        return solve(matrix, rhs)

    monkeypatch.setattr(tet4_dc, "_dc_conductance", observe_build)
    monkeypatch.setattr(tet4_dc, "_iterative_dc", observe_solve)
    actual = solve_terminal_dc_tet4_cases(mesh, current_cases_A=cases, **args)
    assert isinstance(actual, tuple) and len(actual) == len(cases)
    assert len(builds) == 1 and len(reduced) == 4
    assert all(m is reduced[0] for m in reduced)
    for got, want in zip(actual, expected):
        np.testing.assert_array_equal(got.terminal_voltage_V, want.terminal_voltage_V)
        assert not got.terminal_voltage_V.flags.writeable
        assert (got.total_joule_power_W, got.max_current_residual_A, got.iterations) == (
            want.total_joule_power_W, want.max_current_residual_A, want.iterations,
        )
    assert actual[0].terminal_voltage_V[-1] == 0
    assert not np.shares_memory(actual[0].terminal_voltage_V, actual[2].terminal_voltage_V)


@pytest.mark.parametrize("cases, message", [
    ([], "one to eight"),
    ([(0., 0., 0.)] * 9, "one to eight"),
    ([(0., 0., 0.), (0., 0.)], "one current per electrode group"),
    ([(0., 0., 0.), (1e-5, -1e-5 + 1e-16, 0.)], "sum to zero"),
    ([(0., 0., 0.), (1e-13, -1e-13, 0.)], "current magnitude"),
    ([(0., 0., 0.), (float("nan"), 0., 0.)], "current in A"),
])
def test_reject_invalid_current_batch_before_assembly(monkeypatch, cases, message):
    mesh = tetra()
    a, b, c, d = map(int, mesh.node_ids)

    def should_not_assemble(*args):
        pytest.fail("assembled DC matrix for an invalid batch")

    monkeypatch.setattr(tet4_dc, "_dc_conductance", should_not_assemble)
    with pytest.raises(ValueError, match=message):
        solve_terminal_dc_tet4_cases(
            mesh, conductivity_S_per_m_by_material={1: 1.},
            electrode_node_ids=((b,), (a,), (c, d)), current_cases_A=cases,
        )


def test_current_cases_reject_disconnected_solid_even_if_all_currents_zero():
    mesh = tetra()
    mesh = tetra(np.vstack((mesh.points, mesh.points + 2.)),
                 ((0, 1, 2, 3), (4, 5, 6, 7)))
    a, b = map(int, mesh.node_ids[:2])
    with pytest.raises(ValueError, match="one connected solid"):
        solve_terminal_dc_tet4_cases(
            mesh, conductivity_S_per_m_by_material={1: 1.},
            electrode_node_ids=((a,), (b,)), current_cases_A=[(0., 0.)],
        )


def test_terminal_banded_reuses_one_factor_with_checked_currents(monkeypatch):
    _, mesh, masks, _ = model(1)
    pads = [tuple(map(int, mesh.node_ids[mask])) for mask in masks]
    # Admission tracks stable IDs and must not depend on raw mesh row order.
    mesh = replace(mesh, points=mesh.points[::-1], node_ids=mesh.node_ids[::-1],
                   tetrahedra=len(mesh.points)-1-mesh.tetrahedra)
    args = dict(conductivity_S_per_m_by_material={7: 1., 19: .7},
                electrode_node_ids=pads)
    cases = ((1e-5, -1e-5, 0., 0.), (0., 0., 0., 0.),
             (0., 0., 1e-5, -1e-5), (-1e-5, 1e-5, 0., 0.),
             (1e-5, 2e-5, -1e-5, -2e-5))
    baseline = solve_terminal_dc_tet4_cases(mesh, current_cases_A=cases, **args)
    factor = tet4_dc.core._factor_band
    plans = []

    def watch(a, floor, plan):
        plans.append(plan)
        return factor(a, floor, plan)

    def unexpected_cg(*args):
        pytest.fail("explicit banded solve fell back to CG")

    monkeypatch.setattr(tet4_dc.core, "_factor_band", watch)
    monkeypatch.setattr(tet4_dc, "_iterative_dc", unexpected_cg)
    got = solve_terminal_dc_tet4_cases(mesh, current_cases_A=cases, solver="banded", **args)
    assert len(plans) == 1
    single = solve_terminal_dc_tet4(mesh, currents_A=cases[0], solver="banded", **args)
    np.testing.assert_array_equal(got[0].terminal_voltage_V, single.terminal_voltage_V)
    for currents, a, b in zip(cases, got, baseline):
        np.testing.assert_allclose(a.terminal_voltage_V, b.terminal_voltage_V, rtol=1e-8, atol=1e-13)
        assert a.total_joule_power_W == pytest.approx(b.total_joule_power_W, rel=1e-8)
        assert a.max_current_residual_A <= 1e-8*max(abs(i) for i in currents)
        assert a.iterations == 0 and not a.terminal_voltage_V.flags.writeable
    only_zero = solve_terminal_dc_tet4_cases(mesh, current_cases_A=cases[1:2],
                                            solver="banded", **args)
    assert len(plans) == 2
    np.testing.assert_array_equal(only_zero[0].terminal_voltage_V, np.zeros(4))


def test_terminal_banded_guard_precedes_packing(monkeypatch):
    m = tetra()
    a, b, c, d = map(int, m.node_ids)
    args = dict(conductivity_S_per_m_by_material={1: 1.},
                electrode_node_ids=((b,), (a,), (c,d)), currents_A=(1e-5,-1e-5,0.))

    baseline = solve_terminal_dc_tet4(m, **args).terminal_voltage_V

    def unexpected_factor(*_):
        pytest.fail("budget was not checked before factor initialization")

    monkeypatch.setattr(tet4_dc.core, "_MAX_FACTOR_ENTRIES", 1)
    monkeypatch.setattr(tet4_dc.core, "_factor_band", unexpected_factor)
    with pytest.raises(ValueError, match="factor-entry budget"):
        solve_terminal_dc_tet4(m, solver="banded", **args)
    with pytest.raises(ValueError, match="solver must be"):
        solve_terminal_dc_tet4(m, solver="auto", **args)
    np.testing.assert_array_equal(solve_terminal_dc_tet4(m, **args).terminal_voltage_V, baseline)


def test_terminal_band_rejects_indefinite_factor():
    from scipy.sparse import csr_matrix
    m = csr_matrix([[1.,2.],[2.,1.]])
    with pytest.raises(ValueError, match="shifted band floor rejected"):
        tet4_dc._terminal_band_factor(m, np.array([[0.,0.,0.],[1.,0.,0.]]), np.arange(2))


def test_terminal_banded_can_order_a_rotated_slender_mesh(monkeypatch):
    from scipy.spatial.transform import Rotation

    mesh, _, masks, _ = model(1)
    pads = [tuple(map(int, mesh.node_ids[mask])) for mask in masks]
    points = Rotation.from_euler("z", 45, degrees=True).apply(mesh.points)
    turned = replace(mesh, points=points)
    args = dict(conductivity_S_per_m_by_material={7: 1., 19: .4},
                electrode_node_ids=pads, currents_A=(1e-5,-1e-5,0.,0.))
    cg = solve_terminal_dc_tet4(turned, **args)
    # The principal direction fits this budget even when the specimen's axis
    # is not aligned with the coordinate system.
    monkeypatch.setattr(tet4_dc.core, "_MAX_FACTOR_ENTRIES", 28000)
    band = solve_terminal_dc_tet4(turned, solver="banded", **args)
    np.testing.assert_allclose(band.terminal_voltage_V, cg.terminal_voltage_V, rtol=1e-8)
    assert band.total_joule_power_W == pytest.approx(cg.total_joule_power_W, rel=1e-8)
