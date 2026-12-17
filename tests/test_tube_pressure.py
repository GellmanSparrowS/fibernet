"""Synthetic geometry and load handoff for an explicitly closed liner."""

import numpy as np
import pytest

from fibernet.sim.tube_pressure import closed_tube_pressure


def _rings(stations=(0., .003, .008, .013), radii=(.0014,) * 4, sides=8):
    theta = 2. * np.pi * np.arange(sides) / sides
    stations = np.asarray(stations)
    radii = np.asarray(radii)
    xyz = np.stack((np.broadcast_to(stations[:, None], (len(stations), sides)),
                    radii[:, None] * np.cos(theta), radii[:, None] * np.sin(theta)), axis=-1)
    return xyz.reshape(-1, 3), np.arange(xyz.size // 3).reshape(xyz.shape[:2])


def test_regular_cylinder_volume_and_end_cap_push():
    x, rows = _rings()
    area = 4. * np.sin(np.pi / 4.) * .0014**2
    pressure = 170.
    load = closed_tube_pressure(x, rows, pressure)
    assert load.volume_m3 == pytest.approx(area * .013, rel=1e-13)
    assert not load.forces_N.flags.writeable
    assert load.force_increment_N is None
    np.testing.assert_allclose(load.forces_N[rows[0]].sum(axis=0), [-pressure*area, 0., 0.], atol=1e-18)
    np.testing.assert_allclose(load.forces_N[rows[-1]].sum(axis=0), [pressure*area, 0., 0.], atol=1e-18)
    np.testing.assert_allclose(load.forces_N.sum(axis=0), 0., atol=1e-18)
    np.testing.assert_allclose(np.cross(x, load.forces_N).sum(axis=0), 0., atol=1e-20)
    np.testing.assert_array_equal(closed_tube_pressure(x, rows, -pressure).forces_N, -load.forces_N)


def test_polygonal_frusta_use_actual_station_radii():
    z = np.array([0., .003, .008, .013])
    r = np.array([.0011, .0014, .0012, .0009])
    x, rows = _rings(z, r)
    polygon_factor = 4. * np.sin(np.pi / 4.)
    expected = polygon_factor / 3. * np.dot(np.diff(z), r[:-1]**2 + r[:-1]*r[1:] + r[1:]**2)
    assert closed_tube_pressure(x, rows, 0.).volume_m3 == pytest.approx(expected, rel=1e-13)


def test_virtual_work_and_increment_on_twisted_tube():
    x, rows = _rings(radii=(.0011, .0014, .0012, .0009))
    for i, a in enumerate((.02, .09, .16, .22)):
        y, z = x[rows[i], 1:].T.copy()
        x[rows[i], 1] = np.cos(a) * y - np.sin(a) * z
        x[rows[i], 2] = np.sin(a) * y + np.cos(a) * z
    d = np.random.default_rng(6).normal(size=x.shape) * .001
    e = np.random.default_rng(7).normal(size=x.shape) * .001
    p, h = 170., 2e-5
    a = closed_tube_pressure(x, rows, p, direction_m=d)
    b = closed_tube_pressure(x, rows, p, direction_m=e)
    low = closed_tube_pressure(x - h*d, rows, p)
    high = closed_tube_pressure(x + h*d, rows, p)
    assert not a.force_increment_N.flags.writeable
    assert np.vdot(a.forces_N, d) == pytest.approx(p * (high.volume_m3-low.volume_m3)/(2*h), rel=1e-7)
    np.testing.assert_allclose(a.force_increment_N, (high.forces_N-low.forces_N)/(2*h), atol=3e-12, rtol=1e-7)
    assert np.vdot(e, a.force_increment_N) == pytest.approx(np.vdot(d, b.force_increment_N), rel=1e-12)
    translation = np.broadcast_to([.001, .003, .002], x.shape)
    np.testing.assert_array_equal(closed_tube_pressure(x, rows, p, direction_m=translation).force_increment_N, 0.)


def test_rotation_and_row_permutation_ignore_unloaded_rows():
    x, rows = _rings()
    x = np.vstack((x, [3., 7., 2.]))
    p = 170.
    load = closed_tube_pressure(x, rows, p)
    rng = np.random.default_rng(42)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0.:
        q[:, 0] *= -1.
    order = rng.permutation(len(x))
    inverse = np.argsort(order)
    result = closed_tube_pressure((x @ q + [.1, -.2, .3])[order], inverse[rows], p)
    assert result.volume_m3 == pytest.approx(load.volume_m3, rel=1e-12)
    np.testing.assert_allclose(result.forces_N, (load.forces_N @ q)[order], atol=1e-17, rtol=1e-12)
    np.testing.assert_array_equal(result.forces_N[inverse[-1]], 0.)


def test_uniform_geometric_scaling_preserves_the_si_load_contract():
    x, rows = _rings()
    direction = np.random.default_rng(8).normal(size=x.shape) * 1e-4
    a = closed_tube_pressure(x, rows, 160., direction_m=direction)
    k = .1
    b = closed_tube_pressure(k*x, rows, 160., direction_m=k*direction)
    assert b.volume_m3 == pytest.approx(k**3 * a.volume_m3, rel=1e-13)
    np.testing.assert_allclose(b.forces_N, k*k*a.forces_N, atol=1e-20, rtol=1e-13)
    np.testing.assert_allclose(b.force_increment_N, k*k*a.force_increment_N, atol=1e-20, rtol=1e-13)
    z = closed_tube_pressure(x, rows, 0., direction_m=direction)
    np.testing.assert_array_equal(z.forces_N, 0.)
    np.testing.assert_array_equal(z.force_increment_N, 0.)


@pytest.mark.parametrize("problem", ["reverse", "repeat", "float_rows", "graph_ids", "axis", "pressure", "direction"])
def test_refuses_bad_input(problem):
    x, rows = _rings()
    p, d = 170., None
    if problem == "reverse":
        rows = rows[:, ::-1]
    elif problem == "repeat":
        rows = rows.copy()
        rows[0, 1] = rows[0, 0]
    elif problem == "float_rows":
        rows = rows.astype(float)
    elif problem == "graph_ids":
        rows = rows + 2**54
    elif problem == "axis":
        x[rows[-1], 0] = x[rows[0], 0]
    elif problem == "pressure":
        p = True
    else:
        d = np.zeros((len(x), 2))
    with pytest.raises(ValueError):
        closed_tube_pressure(x, rows, p, direction_m=d)


def test_pressure_load_passes_to_existing_beam_solver_without_new_state():
    from fibernet.sim.fem import BeamFrameFEM

    x, rows = _rings()
    e = np.array([np.r_[rows.ravel(), rows[:-1].ravel()],
                  np.r_[np.roll(rows, -1, axis=1).ravel(), rows[1:].ravel()]])
    r = np.full(e.shape[1], .00012)
    fixed = {int(i): (0., 0., 0.) for i in np.r_[rows[0], rows[-1]]}
    solver = BeamFrameFEM(E=210e6, nu=.31)
    f = closed_tube_pressure(x, rows, 170.).forces_N
    def solve(load):
        return solver.solve_3d(e, x, r, forces=load, prescribed_disp=fixed, damping=0.)
    a = solve(f)
    b = solve(2. * f)
    u = a["u"][:, :3]
    assert np.vdot(f, u) > 0.
    np.testing.assert_allclose(b["u"], 2. * a["u"], rtol=1e-10, atol=1e-16)
    np.testing.assert_allclose(np.vdot(f, u), 2. * a["beam_energy"]["strain_energy"], rtol=1e-9)
    assert np.sum(u[rows[1:-1], 1:] * x[rows[1:-1], 1:]) > 0.
