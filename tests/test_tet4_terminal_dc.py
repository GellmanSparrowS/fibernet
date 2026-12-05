# SPDX-License-Identifier: MIT
from dataclasses import replace

import numpy as np
import pytest

from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4_dc import solve_terminal_dc_tet4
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
